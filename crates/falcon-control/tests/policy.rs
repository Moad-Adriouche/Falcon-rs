// Policy core tests. Everything here runs against the mock adapter
// and injected time and entropy: no OS calls, no display, no live
// account data. A green run proves the rules, not any platform.

use falcon_control::*;

const ENTROPY: &[u8] = b"0123456789abcdef0123456789abcdef";

fn click(x: i32, y: i32) -> Action {
    Action::Click {
        target: Target::Point(Point::new(x, y)),
        button: MouseButton::Left,
    }
}

fn focus(app: &str) -> FocusContext {
    FocusContext {
        app_id: Some(app.to_string()),
        ..FocusContext::default()
    }
}

fn allowlisted() -> PolicyConfig {
    PolicyConfig::with_allowlist(["org.kde.dolphin", "firefox"])
}

fn consent() -> StartConsent {
    StartConsent {
        user_action: true,
        platform_dialog_granted: true,
        vault_secret_revealed: false,
    }
}

fn session(budgets: SessionBudgets) -> Session {
    Session::start("session-1", "account-a", budgets, consent(), 0).unwrap()
}

// --- action schema ---------------------------------------------------

#[test]
fn parses_every_action_kind() {
    let cases = [
        (r#"{"action":"move","target":{"x":1,"y":2}}"#, "move"),
        (r#"{"action":"click","target":{"x":1,"y":2}}"#, "click"),
        (
            r#"{"action":"click","target":{"element_id":"btn-ok"},"button":"right"}"#,
            "click",
        ),
        (
            r#"{"action":"double_click","target":{"x":1,"y":2}}"#,
            "double_click",
        ),
        (
            r#"{"action":"scroll","target":{"x":1,"y":2},"dx":0,"dy":-3}"#,
            "scroll",
        ),
        (r#"{"action":"type","text":"hello"}"#, "type"),
        (r#"{"action":"key","keys":["ctrl","c"]}"#, "key"),
        (r#"{"action":"wait","millis":500}"#, "wait"),
        (r#"{"action":"done"}"#, "done"),
        (r#"{"action":"done","summary":"saved the file"}"#, "done"),
        (
            r#"{"action":"ask_user","question":"which file?"}"#,
            "ask_user",
        ),
    ];
    for (json, kind) in cases {
        assert_eq!(parse_action(json).unwrap().kind(), kind, "{json}");
    }
}

#[test]
fn parse_refuses_unknown_actions_and_fields() {
    assert!(parse_action(r#"{"action":"drag","target":{"x":1,"y":2}}"#).is_err());
    assert!(parse_action(r#"{"action":"run_shell","command":"ls"}"#).is_err());
    // A hallucinated extra field must not ride along.
    assert!(parse_action(r#"{"action":"click","target":{"x":1,"y":2},"force":true}"#).is_err());
    assert!(parse_action(r#"{"target":{"x":1,"y":2}}"#).is_err());
    assert!(parse_action("not json").is_err());
    assert!(parse_action(r#"[1,2]"#).is_err());
}

#[test]
fn validation_bounds_each_action() {
    assert!(click(-1, 0).validate().is_err());
    assert!(click(0, MAX_COORDINATE + 1).validate().is_err());
    let scroll_zero = Action::Scroll {
        target: Target::Point(Point::new(0, 0)),
        dx: 0,
        dy: 0,
    };
    assert!(scroll_zero.validate().is_err());
    let scroll_huge = Action::Scroll {
        target: Target::Point(Point::new(0, 0)),
        dx: 0,
        dy: MAX_SCROLL_NOTCHES + 1,
    };
    assert!(scroll_huge.validate().is_err());
    assert!(
        Action::Type {
            text: String::new()
        }
        .validate()
        .is_err()
    );
    assert!(
        Action::Type {
            text: "x".repeat(MAX_TYPE_CHARS + 1)
        }
        .validate()
        .is_err()
    );
    assert!(
        Action::Type {
            text: "bad\u{1b}[31m".to_string()
        }
        .validate()
        .is_err()
    );
    assert!(
        Action::Type {
            text: "line one\nline two".to_string()
        }
        .validate()
        .is_ok()
    );
    assert!(
        Action::Wait {
            millis: MAX_WAIT_MS + 1
        }
        .validate()
        .is_err()
    );
    assert!(
        Action::AskUser {
            question: String::new()
        }
        .validate()
        .is_err()
    );
    let bad_element = Action::Click {
        target: Target::Element {
            element_id: "two words".to_string(),
        },
        button: MouseButton::Left,
    };
    assert!(bad_element.validate().is_err());
}

#[test]
fn chord_allowlist_is_short_and_normalized() {
    let chord = |keys: &[&str]| keys.iter().map(|k| k.to_string()).collect::<Vec<_>>();
    assert_eq!(
        validate_chord(&chord(&["C", "Control"])).unwrap(),
        vec!["ctrl", "c"]
    );
    assert!(validate_chord(&chord(&["enter"])).is_ok());
    assert!(validate_chord(&chord(&["shift", "tab"])).is_ok());
    // Paste, super combos, the delete chord, terminal shortcuts,
    // and arbitrary letters are all refused.
    for keys in [
        vec!["ctrl", "v"],
        vec!["super", "d"],
        vec!["ctrl", "alt", "delete"],
        vec!["ctrl", "alt", "t"],
        vec!["alt", "f4"],
        vec!["a"],
        vec!["ctrl", "shift", "c"],
        vec![],
    ] {
        assert!(validate_chord(&chord(&keys)).is_err(), "{keys:?}");
    }
    assert!(chord_submits(&chord(&["return"])));
    assert!(!chord_submits(&chord(&["tab"])));
}

#[test]
fn action_hash_changes_with_any_detail() {
    assert_eq!(click(1, 2).hash(), click(1, 2).hash());
    assert_ne!(click(1, 2).hash(), click(1, 3).hash());
    let typed = |text: &str| Action::Type {
        text: text.to_string(),
    };
    assert_ne!(typed("hello").hash(), typed("hellp").hash());
    assert_eq!(click(1, 2).hash().len(), 64);
}

#[test]
fn approval_text_shows_typed_text_but_redacted_does_not() {
    let action = Action::Type {
        text: "correct horse".to_string(),
    };
    assert!(action.describe_for_approval().contains("correct horse"));
    assert!(!action.redacted().contains("correct"));
    assert_eq!(action.redacted(), "type 13 characters");
}

// --- tiers, allowlist, denylist --------------------------------------

#[test]
fn low_risk_needs_approval_by_default_and_auto_is_opt_in() {
    let policy = allowlisted();
    assert_eq!(
        evaluate(&click(10, 10), &focus("firefox"), &policy),
        Decision::NeedsApproval {
            tier: RiskTier::Low
        }
    );
    let mut auto = allowlisted();
    auto.auto_low_risk = true;
    assert_eq!(
        evaluate(&click(10, 10), &focus("firefox"), &auto),
        Decision::Allowed {
            tier: RiskTier::Low
        }
    );
    // Auto never covers high risk.
    let typing = Action::Type {
        text: "hi".to_string(),
    };
    assert_eq!(
        evaluate(&typing, &focus("firefox"), &auto),
        Decision::NeedsApproval {
            tier: RiskTier::High
        }
    );
}

#[test]
fn high_risk_kinds_are_always_manual() {
    let mut policy = allowlisted();
    policy.auto_low_risk = true;
    let high = [
        Action::DoubleClick {
            target: Target::Point(Point::new(1, 1)),
            button: MouseButton::Left,
        },
        Action::Click {
            target: Target::Point(Point::new(1, 1)),
            button: MouseButton::Right,
        },
        Action::Type {
            text: "x".to_string(),
        },
        Action::Key {
            keys: vec!["enter".to_string()],
        },
    ];
    for action in high {
        assert_eq!(
            evaluate(&action, &focus("firefox"), &policy),
            Decision::NeedsApproval {
                tier: RiskTier::High
            },
            "{}",
            action.kind()
        );
    }
}

#[test]
fn no_input_actions_are_allowed_without_focus() {
    let policy = PolicyConfig::default();
    for action in [
        Action::Wait { millis: 100 },
        Action::Done { summary: None },
        Action::AskUser {
            question: "which one?".to_string(),
        },
    ] {
        assert_eq!(
            evaluate(&action, &FocusContext::default(), &policy),
            Decision::Allowed {
                tier: RiskTier::None
            }
        );
    }
}

#[test]
fn unlisted_and_unknown_apps_are_refused_by_default() {
    let policy = allowlisted();
    match evaluate(&click(1, 1), &focus("some-editor"), &policy) {
        Decision::Refused {
            reason: Refusal::NotAllowlisted(app),
        } => assert_eq!(app, "some-editor"),
        other => panic!("expected refusal, got {other:?}"),
    }
    match evaluate(&click(1, 1), &FocusContext::default(), &policy) {
        Decision::Refused {
            reason: Refusal::UnknownFocus,
        } => {}
        other => panic!("expected unknown-focus refusal, got {other:?}"),
    }
}

#[test]
fn unlisted_apps_become_high_risk_only_when_opted_in() {
    let mut policy = allowlisted();
    policy.allow_unlisted_with_manual = true;
    policy.auto_low_risk = true;
    assert_eq!(
        evaluate(&click(1, 1), &focus("some-editor"), &policy),
        Decision::NeedsApproval {
            tier: RiskTier::High
        }
    );
    assert_eq!(
        evaluate(&click(1, 1), &FocusContext::default(), &policy),
        Decision::NeedsApproval {
            tier: RiskTier::High
        }
    );
}

#[test]
fn allowlist_matching_ignores_case_and_desktop_suffix() {
    let policy = allowlisted();
    assert_eq!(
        evaluate(&click(1, 1), &focus("org.kde.Dolphin.desktop"), &policy),
        Decision::NeedsApproval {
            tier: RiskTier::Low
        }
    );
}

#[test]
fn hard_denylist_beats_allowlist_and_opt_ins() {
    let mut policy = PolicyConfig::with_allowlist(["bitwarden", "firefox"]);
    policy.allow_unlisted_with_manual = true;
    policy.auto_low_risk = true;
    for app in [
        "bitwarden",
        "org.keepassxc.KeePassXC",
        "1password",
        "polkit-gnome-authentication-agent",
        "org.gnome.seahorse",
    ] {
        match evaluate(&click(1, 1), &focus(app), &policy) {
            Decision::Refused {
                reason: Refusal::HardDenylist(_),
            } => {}
            other => panic!("{app} should be denylisted, got {other:?}"),
        }
    }
    // Title heuristics catch auth dialogs with unhelpful app ids.
    let mut dialog = focus("org.example.helper");
    dialog.window_title = Some("Authentication Required".to_string());
    assert!(matches!(
        evaluate(&click(1, 1), &dialog, &policy),
        Decision::Refused {
            reason: Refusal::HardDenylist(_)
        }
    ));
    // An app that merely contains the letters is not denylisted.
    assert_eq!(
        evaluate(&click(1, 1), &focus("orbitwardens"), &{
            let mut p = PolicyConfig::with_allowlist(["orbitwardens"]);
            p.auto_low_risk = true;
            p
        }),
        Decision::Allowed {
            tier: RiskTier::Low
        }
    );
}

#[test]
fn falcon_window_and_revealed_vault_refuse_input_and_capture() {
    let policy = allowlisted();
    let mut own = focus("firefox");
    own.is_falcon_window = true;
    assert!(matches!(
        evaluate(&click(1, 1), &own, &policy),
        Decision::Refused {
            reason: Refusal::FalconWindow
        }
    ));
    let mut revealed = focus("firefox");
    revealed.vault_secret_revealed = true;
    assert!(matches!(
        evaluate(&click(1, 1), &revealed, &policy),
        Decision::Refused {
            reason: Refusal::VaultSecretRevealed
        }
    ));
    assert!(matches!(
        evaluate_capture(&revealed),
        Decision::Refused {
            reason: Refusal::VaultSecretRevealed
        }
    ));
    assert_eq!(
        evaluate_capture(&focus("firefox")),
        Decision::Allowed {
            tier: RiskTier::Observe
        }
    );
}

#[test]
fn password_fields_refuse_typing_but_allow_leaving() {
    let policy = allowlisted();
    let mut field = focus("firefox");
    field.element_is_password = true;
    field.element_role = Some("password text".to_string());
    let typing = Action::Type {
        text: "hunter2".to_string(),
    };
    assert!(matches!(
        evaluate(&typing, &field, &policy),
        Decision::Refused {
            reason: Refusal::PasswordField
        }
    ));
    let submit = Action::Key {
        keys: vec!["enter".to_string()],
    };
    assert!(matches!(
        evaluate(&submit, &field, &policy),
        Decision::Refused {
            reason: Refusal::PasswordField
        }
    ));
    for leave in ["escape", "tab"] {
        let key = Action::Key {
            keys: vec![leave.to_string()],
        };
        assert_eq!(
            evaluate(&key, &field, &policy),
            Decision::NeedsApproval {
                tier: RiskTier::High
            }
        );
    }
    // Clicking to focus is not typing; it stays a normal click.
    assert_eq!(
        evaluate(&click(1, 1), &field, &policy),
        Decision::NeedsApproval {
            tier: RiskTier::Low
        }
    );
}

// --- approval tokens --------------------------------------------------

#[test]
fn token_round_trip_and_single_use() {
    let mut store = ApprovalStore::new();
    let action = click(5, 5);
    let token = store
        .issue(&action, "account-a", "session-1", 1_000, ENTROPY)
        .unwrap();
    assert!(token.starts_with("fca_"));
    store
        .consume(&token, &action, "account-a", "session-1", 2_000)
        .unwrap();
    assert_eq!(
        store.consume(&token, &action, "account-a", "session-1", 2_000),
        Err(ControlError::ApprovalMissing)
    );
}

#[test]
fn token_is_bound_to_action_account_and_session() {
    let mut store = ApprovalStore::new();
    let action = click(5, 5);
    for (other_action, account, session_id, expected) in [
        (
            click(5, 6),
            "account-a",
            "session-1",
            ControlError::ApprovalWrongAction,
        ),
        (
            click(5, 5),
            "account-b",
            "session-1",
            ControlError::ApprovalWrongAccount,
        ),
        (
            click(5, 5),
            "account-a",
            "session-2",
            ControlError::ApprovalWrongSession,
        ),
    ] {
        let token = store
            .issue(&action, "account-a", "session-1", 0, ENTROPY)
            .unwrap();
        assert_eq!(
            store.consume(&token, &other_action, account, session_id, 10),
            Err(expected)
        );
        // A mismatch still spends the token: no probing.
        assert_eq!(
            store.consume(&token, &action, "account-a", "session-1", 10),
            Err(ControlError::ApprovalMissing)
        );
    }
}

#[test]
fn token_expires_and_ttl_cannot_be_stretched() {
    let mut store = ApprovalStore::new();
    let action = click(5, 5);
    let token = store
        .issue_with_ttl(&action, "account-a", "session-1", 0, 5_000, ENTROPY)
        .unwrap();
    assert_eq!(
        store.consume(&token, &action, "account-a", "session-1", 5_000),
        Err(ControlError::ApprovalExpired)
    );
    assert_eq!(
        store.issue_with_ttl(&action, "a", "s", 0, APPROVAL_TTL_MS + 1, ENTROPY),
        Err(ControlError::InvalidApprovalTtl)
    );
    assert_eq!(
        store.issue_with_ttl(&action, "a", "s", 0, 0, ENTROPY),
        Err(ControlError::InvalidApprovalTtl)
    );
}

#[test]
fn token_issue_needs_entropy_and_caps_pending() {
    let mut store = ApprovalStore::new();
    let action = click(5, 5);
    assert_eq!(
        store.issue(&action, "a", "s", 0, b"short"),
        Err(ControlError::WeakEntropy)
    );
    let mut tokens = Vec::new();
    for _ in 0..MAX_PENDING_APPROVALS {
        tokens.push(store.issue(&action, "a", "s", 0, ENTROPY).unwrap());
    }
    // Same entropy, same action: the counter keeps tokens distinct.
    let unique: std::collections::HashSet<&String> = tokens.iter().collect();
    assert_eq!(unique.len(), MAX_PENDING_APPROVALS);
    assert_eq!(
        store.issue(&action, "a", "s", 0, ENTROPY),
        Err(ControlError::TooManyApprovals)
    );
    // After expiry the store prunes and issues again.
    assert!(
        store
            .issue(&action, "a", "s", APPROVAL_TTL_MS + 1, ENTROPY)
            .is_ok()
    );
}

#[test]
fn revoke_session_and_account_drop_tokens() {
    let mut store = ApprovalStore::new();
    let action = click(5, 5);
    let t1 = store
        .issue(&action, "account-a", "session-1", 0, ENTROPY)
        .unwrap();
    let t2 = store
        .issue(&action, "account-a", "session-2", 0, ENTROPY)
        .unwrap();
    let t3 = store
        .issue(&action, "account-b", "session-3", 0, ENTROPY)
        .unwrap();
    store.revoke_session("session-1");
    assert_eq!(
        store.consume(&t1, &action, "account-a", "session-1", 10),
        Err(ControlError::ApprovalMissing)
    );
    store.revoke_account("account-a");
    assert_eq!(
        store.consume(&t2, &action, "account-a", "session-2", 10),
        Err(ControlError::ApprovalMissing)
    );
    store
        .consume(&t3, &action, "account-b", "session-3", 10)
        .unwrap();
}

// --- session budgets and kill switch ----------------------------------

#[test]
fn session_needs_user_action_dialog_and_hidden_vault() {
    let budgets = SessionBudgets::default();
    for bad in [
        StartConsent {
            user_action: false,
            ..consent()
        },
        StartConsent {
            platform_dialog_granted: false,
            ..consent()
        },
    ] {
        assert_eq!(
            Session::start("s", "a", budgets, bad, 0).unwrap_err(),
            ControlError::SessionNotConsented
        );
    }
    let revealed = StartConsent {
        vault_secret_revealed: true,
        ..consent()
    };
    assert_eq!(
        Session::start("s", "a", budgets, revealed, 0).unwrap_err(),
        ControlError::VaultSecretRevealed
    );
}

#[test]
fn budgets_tighten_but_never_loosen_past_ceilings() {
    assert!(SessionBudgets::default().validate().is_ok());
    let tight = SessionBudgets {
        max_steps: 5,
        max_frames: 10,
        idle_timeout_ms: 30_000,
        wall_clock_ms: 60_000,
    };
    assert!(tight.validate().is_ok());
    for bad in [
        SessionBudgets {
            max_steps: MAX_STEPS_CEILING + 1,
            ..SessionBudgets::default()
        },
        SessionBudgets {
            max_frames: 0,
            ..SessionBudgets::default()
        },
        SessionBudgets {
            idle_timeout_ms: IDLE_TIMEOUT_CEILING_MS + 1,
            ..SessionBudgets::default()
        },
        SessionBudgets {
            wall_clock_ms: WALL_CLOCK_CEILING_MS + 1,
            ..SessionBudgets::default()
        },
        SessionBudgets {
            idle_timeout_ms: 60_000,
            wall_clock_ms: 30_000,
            ..SessionBudgets::default()
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}

#[test]
fn step_and_frame_budgets_kill_the_session() {
    let budgets = SessionBudgets {
        max_steps: 2,
        max_frames: 1,
        ..SessionBudgets::default()
    };
    let mut s = session(budgets);
    s.reserve_frame(100).unwrap();
    assert_eq!(
        s.reserve_frame(200),
        Err(ControlError::BudgetExhausted("frames"))
    );
    assert_eq!(
        s.state(),
        SessionState::Killed {
            reason: KillReason::BudgetExhausted
        }
    );
    assert_eq!(s.reserve_step(300), Err(ControlError::SessionNotActive));

    let mut s = session(budgets);
    s.reserve_step(100).unwrap();
    s.reserve_step(200).unwrap();
    assert_eq!(s.steps_used(), 2);
    assert_eq!(
        s.reserve_step(300),
        Err(ControlError::BudgetExhausted("steps"))
    );
}

#[test]
fn idle_and_wall_clock_expiry_are_terminal() {
    let budgets = SessionBudgets {
        idle_timeout_ms: 10_000,
        wall_clock_ms: 60_000,
        ..SessionBudgets::default()
    };
    let mut s = session(budgets);
    s.reserve_step(5_000).unwrap();
    assert_eq!(s.check(14_999), SessionState::Active);
    assert_eq!(
        s.check(15_000),
        SessionState::Expired {
            reason: KillReason::IdleTimeout
        }
    );
    assert!(s.resume(16_000).is_err());

    // Activity keeps idle away but not the wall clock.
    let mut s = session(budgets);
    for t in (0..60_000).step_by(5_000) {
        s.reserve_frame(t).unwrap();
    }
    assert_eq!(
        s.check(60_000),
        SessionState::Expired {
            reason: KillReason::WallClockLimit
        }
    );
}

#[test]
fn pause_resume_and_kill_transitions() {
    let mut s = session(SessionBudgets::default());
    s.pause(KillReason::PhysicalInput);
    assert_eq!(
        s.state(),
        SessionState::Paused {
            reason: KillReason::PhysicalInput
        }
    );
    assert_eq!(s.reserve_step(100), Err(ControlError::SessionNotActive));
    s.resume(200).unwrap();
    s.reserve_step(300).unwrap();
    // Kill works from paused too, and is idempotent.
    s.pause(KillReason::PhysicalInput);
    s.kill(KillReason::UserStop);
    s.kill(KillReason::GlobalShortcut);
    assert_eq!(
        s.state(),
        SessionState::Killed {
            reason: KillReason::UserStop
        }
    );
    assert!(s.resume(400).is_err());

    let mut s = session(SessionBudgets::default());
    s.complete();
    s.kill(KillReason::UserStop);
    assert_eq!(s.state(), SessionState::Completed);
}

#[test]
fn two_unchanged_steps_pause_and_ask() {
    let mut s = session(SessionBudgets::default());
    assert_eq!(s.note_visible_change(false), LoopSignal::Continue);
    assert_eq!(s.note_visible_change(true), LoopSignal::Continue);
    assert_eq!(s.note_visible_change(false), LoopSignal::Continue);
    assert_eq!(s.note_visible_change(false), LoopSignal::AskUser);
    assert_eq!(
        s.state(),
        SessionState::Paused {
            reason: KillReason::NoVisibleChange
        }
    );
    // Resuming clears the streak.
    s.resume(1_000).unwrap();
    assert_eq!(s.note_visible_change(false), LoopSignal::Continue);
}

// --- coordinate mapping ------------------------------------------------

#[test]
fn screenshot_scales_to_stream_and_back() {
    let geo = StreamGeometry::new(1280, 720, 2560, 1440).unwrap();
    assert_eq!(
        geo.screenshot_to_stream(Point::new(0, 0)).unwrap(),
        Point::new(1, 1)
    );
    assert_eq!(
        geo.screenshot_to_stream(Point::new(640, 360)).unwrap(),
        Point::new(1281, 721)
    );
    assert_eq!(
        geo.stream_to_screenshot(Point::new(1281, 721)).unwrap(),
        Point::new(640, 360)
    );
    // Identity mapping is exact.
    let same = StreamGeometry::new(800, 600, 800, 600).unwrap();
    assert_eq!(
        same.screenshot_to_stream(Point::new(799, 599)).unwrap(),
        Point::new(799, 599)
    );
}

#[test]
fn out_of_frame_points_are_refused_not_clamped() {
    let geo = StreamGeometry::new(1280, 720, 2560, 1440).unwrap();
    assert!(geo.screenshot_to_stream(Point::new(1280, 0)).is_err());
    assert!(geo.screenshot_to_stream(Point::new(-1, 0)).is_err());
    assert!(geo.stream_to_screenshot(Point::new(0, 1440)).is_err());
    assert!(geo.display_to_screenshot(Point::new(9999, 0)).is_err());
}

#[test]
fn geometry_validation_catches_bad_inputs() {
    assert!(StreamGeometry::new(0, 720, 2560, 1440).is_err());
    // Aspect mismatch: the screenshot is not a downscale of this.
    assert!(StreamGeometry::new(1280, 720, 1920, 1200).is_err());
    let mut geo = StreamGeometry::new(1280, 720, 2560, 1440).unwrap();
    geo.scale = 0.0;
    assert!(geo.validate().is_err());
    geo.scale = f64::NAN;
    assert!(geo.validate().is_err());
}

#[test]
fn display_mapping_applies_scale_and_monitor_offset() {
    let mut geo = StreamGeometry::new(1280, 720, 3840, 2160).unwrap();
    geo.scale = 2.0;
    geo.offset_x = -1920;
    geo.offset_y = 0;
    assert_eq!(geo.logical_size(), (1920.0, 1080.0));
    // Centre of the screenshot lands near the centre of the
    // left-hand monitor.
    let display = geo.screenshot_to_display(Point::new(640, 360)).unwrap();
    assert!((display.x - (-960)).abs() <= 2, "{display:?}");
    assert!((display.y - 540).abs() <= 2, "{display:?}");
    let back = geo.display_to_screenshot(display).unwrap();
    assert!((back.x - 640).abs() <= 1 && (back.y - 360).abs() <= 1);
    // A point on the primary monitor is not on this stream.
    assert!(geo.display_to_screenshot(Point::new(100, 100)).is_err());
}

#[test]
fn rotation_round_trips_through_display_space() {
    for rotation in [
        Rotation::Clockwise90,
        Rotation::Clockwise180,
        Rotation::Clockwise270,
    ] {
        let mut geo = StreamGeometry::new(640, 360, 1280, 720).unwrap();
        geo.rotation = rotation;
        geo.offset_x = 100;
        geo.offset_y = 50;
        for point in [
            Point::new(0, 0),
            Point::new(639, 0),
            Point::new(0, 359),
            Point::new(320, 180),
        ] {
            let display = geo.screenshot_to_display(point).unwrap();
            let back = geo.display_to_screenshot(display).unwrap();
            assert!(
                (back.x - point.x).abs() <= 1 && (back.y - point.y).abs() <= 1,
                "{rotation:?} {point:?} -> {display:?} -> {back:?}"
            );
        }
    }
    // At 90 degrees the stream is portrait on the display.
    let mut geo = StreamGeometry::new(640, 360, 1280, 720).unwrap();
    geo.rotation = Rotation::Clockwise90;
    assert_eq!(geo.logical_size(), (720.0, 1280.0));
}

// --- history ------------------------------------------------------------

#[test]
fn history_records_never_store_typed_text_or_frames() {
    let action = Action::Type {
        text: "my secret sentence".to_string(),
    };
    let hash = "a".repeat(64);
    let record = HistoryRecord::from_action(
        RecordContext {
            account: "account-a",
            session_id: "session-1",
            at_unix_ms: 123_456,
            app_id: Some("firefox"),
        },
        &action,
        Some(RiskTier::High),
        Outcome::Executed,
        Some(&hash),
    )
    .unwrap();
    let json = serde_json::to_string(&record).unwrap();
    assert!(!json.contains("secret"), "{json}");
    assert!(json.contains("type 18 characters"), "{json}");
    assert!(json.contains(&hash));
    // A malformed frame hash is refused, not stored.
    assert_eq!(
        HistoryRecord::from_action(
            RecordContext {
                account: "a",
                session_id: "s",
                at_unix_ms: 0,
                app_id: None,
            },
            &action,
            None,
            Outcome::Refused,
            Some("not-a-hash"),
        ),
        Err(ControlError::InvalidFrameHash)
    );
}

#[test]
fn history_log_is_per_account_bounded_and_clearable() {
    let mut log = HistoryLog::with_cap(3);
    let action = click(1, 1);
    for (account, at) in [("a", 1), ("b", 2), ("a", 3), ("a", 4)] {
        log.push(
            HistoryRecord::from_action(
                RecordContext {
                    account,
                    session_id: "s",
                    at_unix_ms: at,
                    app_id: None,
                },
                &action,
                Some(RiskTier::Low),
                Outcome::Executed,
                None,
            )
            .unwrap(),
        );
    }
    assert_eq!(log.len(), 3);
    assert_eq!(log.for_account("a").count(), 2);
    assert_eq!(log.for_account("b").count(), 1);
    log.clear_account("a");
    assert_eq!(log.len(), 1);
    assert_eq!(log.for_account("b").count(), 1);
}

// --- mock adapter and the loop shape ------------------------------------

#[test]
fn mock_adapter_captures_executes_and_closes() {
    let mut adapter = MockAdapter::new(1280, 720);
    assert_eq!(adapter.name(), "mock");
    let frame = adapter.capture_frame().unwrap();
    assert_eq!((frame.width, frame.height), (1280, 720));
    assert_eq!(frame.frame_hash.len(), 64);
    let second = adapter.capture_frame().unwrap();
    assert_ne!(frame.frame_hash, second.frame_hash);

    let planned = PlannedAction {
        action: click(10, 10),
        display_point: Some(Point::new(20, 20)),
        tier: RiskTier::Low,
    };
    adapter.execute(&planned).unwrap();
    assert_eq!(adapter.executed.len(), 1);

    adapter.fail_next("portal went away");
    assert!(adapter.capture_frame().is_err());
    assert!(adapter.capture_frame().is_ok());

    adapter.close();
    adapter.close();
    assert!(adapter.closed);
    assert_eq!(adapter.release_count, 1);
    assert!(adapter.execute(&planned).is_err());
    assert!(adapter.capture_frame().is_err());
}

#[test]
fn full_step_shape_against_the_mock() {
    // One observe, propose, approve, act, verify step, wired the
    // way the GUI loop will wire it, against the mock only.
    let policy = allowlisted();
    let mut session = session(SessionBudgets::default());
    let mut approvals = ApprovalStore::new();
    let mut adapter = MockAdapter::new(1280, 720);
    let geo = StreamGeometry::new(1280, 720, 2560, 1440).unwrap();

    session.reserve_frame(1_000).unwrap();
    assert_eq!(
        evaluate_capture(&focus("firefox")),
        Decision::Allowed {
            tier: RiskTier::Observe
        }
    );
    let frame = adapter.capture_frame().unwrap();

    let action = parse_action(r#"{"action":"click","target":{"x":640,"y":360}}"#).unwrap();
    let decision = evaluate(&action, &focus("firefox"), &policy);
    assert_eq!(
        decision,
        Decision::NeedsApproval {
            tier: RiskTier::Low
        }
    );
    // No token, no execution.
    assert!(
        approvals
            .consume("fca_missing", &action, "account-a", "session-1", 1_100)
            .is_err()
    );
    let token = approvals
        .issue(&action, "account-a", "session-1", 1_100, ENTROPY)
        .unwrap();
    session.reserve_step(1_200).unwrap();
    approvals
        .consume(&token, &action, "account-a", "session-1", 1_200)
        .unwrap();
    let display_point = geo.screenshot_to_display(Point::new(640, 360)).unwrap();
    adapter
        .execute(&PlannedAction {
            action: action.clone(),
            display_point: Some(display_point),
            tier: RiskTier::Low,
        })
        .unwrap();
    assert_eq!(adapter.executed.len(), 1);
    assert_eq!(session.note_visible_change(true), LoopSignal::Continue);

    let mut log = HistoryLog::new();
    log.push(
        HistoryRecord::capture(
            RecordContext {
                account: "account-a",
                session_id: "session-1",
                at_unix_ms: 1_000,
                app_id: Some("firefox"),
            },
            &frame,
        )
        .unwrap(),
    );
    log.push(
        HistoryRecord::from_action(
            RecordContext {
                account: "account-a",
                session_id: "session-1",
                at_unix_ms: 1_200,
                app_id: Some("firefox"),
            },
            &action,
            decision.tier(),
            Outcome::Executed,
            Some(&frame.frame_hash),
        )
        .unwrap(),
    );
    assert_eq!(log.for_account("account-a").count(), 2);

    // Kill switch: revoke tokens, release input, close the adapter.
    let pending = approvals
        .issue(&action, "account-a", "session-1", 1_300, ENTROPY)
        .unwrap();
    session.kill(KillReason::UserStop);
    approvals.revoke_session("session-1");
    adapter.release_all();
    adapter.close();
    assert!(
        approvals
            .consume(&pending, &action, "account-a", "session-1", 1_400)
            .is_err()
    );
    assert_eq!(
        session.reserve_step(1_400),
        Err(ControlError::SessionNotActive)
    );
    assert!(adapter.closed);
}
