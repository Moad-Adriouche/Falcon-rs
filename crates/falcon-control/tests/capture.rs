// Capture-only session tests (v0.0.8 point S3, VM-safe half).
// Everything runs against the mock frame source with injected time
// and entropy: no OS capture, no portal, no display, no live data.
// A green run proves the session rules, not any platform. Real
// Wayland capture stays ThinkPad work for v0.1.0.

use falcon_control::capture::*;
use falcon_control::*;

const ENTROPY: &[u8] = b"0123456789abcdef0123456789abcdef";

fn consent() -> StartConsent {
    StartConsent {
        user_action: true,
        platform_dialog_granted: true,
        vault_secret_revealed: false,
    }
}

fn focus(app: &str) -> FocusContext {
    FocusContext {
        app_id: Some(app.to_string()),
        ..FocusContext::default()
    }
}

fn config() -> CaptureConfig {
    CaptureConfig {
        policy: PolicyConfig::with_allowlist(["firefox", "org.kde.dolphin"]),
        ..CaptureConfig::default()
    }
}

fn started(config: CaptureConfig) -> CaptureSession {
    let mut session = CaptureSession::new("capture-1", "account-a", config).unwrap();
    session
        .start(CaptureOrigin::UserExplicit, consent(), 0)
        .unwrap();
    session
}

fn click(x: i32, y: i32) -> Action {
    Action::Click {
        target: Target::Point(Point::new(x, y)),
        button: MouseButton::Left,
    }
}

// --- lifecycle: user-started only -------------------------------------

#[test]
fn only_an_explicit_user_action_can_start_a_session() {
    for origin in [
        CaptureOrigin::ModelRequest,
        CaptureOrigin::ApiRequest,
        CaptureOrigin::Scheduled,
    ] {
        let mut session = CaptureSession::new("s", "a", config()).unwrap();
        assert_eq!(
            session.start(origin, consent(), 0),
            Err(CaptureError::NotUserStarted),
            "{origin:?}"
        );
        assert_eq!(session.state(), CaptureSessionState::Idle);
    }
    // Consent still needs the user action, the platform dialog,
    // and a hidden vault secret; a refused start stays idle.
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
        let mut session = CaptureSession::new("s", "a", config()).unwrap();
        assert!(session.start(CaptureOrigin::UserExplicit, bad, 0).is_err());
        assert_eq!(session.state(), CaptureSessionState::Idle);
        session
            .start(CaptureOrigin::UserExplicit, consent(), 10)
            .unwrap();
        assert_eq!(session.state(), CaptureSessionState::Active);
    }
    let mut session = CaptureSession::new("s", "a", config()).unwrap();
    let revealed = StartConsent {
        vault_secret_revealed: true,
        ..consent()
    };
    assert_eq!(
        session.start(CaptureOrigin::UserExplicit, revealed, 0),
        Err(ControlError::VaultSecretRevealed.into())
    );
    // No second start, no capture before start.
    let mut session = started(config());
    assert!(
        session
            .start(CaptureOrigin::UserExplicit, consent(), 10)
            .is_err()
    );
    let mut idle = CaptureSession::new("s", "a", config()).unwrap();
    let mut source = MockFrameSource::new(1920, 1080);
    assert!(
        idle.capture(&mut source, &focus("firefox"), &[], 0)
            .is_err()
    );
    assert_eq!(source.requests, 0);
}

#[test]
fn pause_revokes_approvals_and_resume_needs_the_user() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    session
        .capture(&mut source, &focus("firefox"), &[], 100)
        .unwrap();
    let token = session
        .issue_approval(&click(10, 10), &focus("firefox"), 200, ENTROPY)
        .unwrap();

    session.pause(KillReason::PhysicalInput, 300).unwrap();
    assert_eq!(
        session.state(),
        CaptureSessionState::Paused {
            reason: KillReason::PhysicalInput
        }
    );
    assert_eq!(session.pending_approvals(), 0);
    assert!(session.latest_frame().is_none());
    assert!(
        session
            .capture(&mut source, &focus("firefox"), &[], 400)
            .is_err()
    );
    // A model cannot unpause its own session.
    assert_eq!(
        session.resume(false, 400),
        Err(CaptureError::NotUserStarted)
    );
    session.resume(true, 500).unwrap();
    // The pre-pause token is gone, and a fresh frame is required
    // before any new approval can bind.
    assert!(
        session
            .consume_approval(&token, &click(10, 10), 600)
            .is_err()
    );
    assert_eq!(
        session.issue_approval(&click(10, 10), &focus("firefox"), 600, ENTROPY),
        Err(CaptureError::NoFrame)
    );
    session
        .capture(&mut source, &focus("firefox"), &[], 700)
        .unwrap();
    assert_eq!(session.frames_captured(), 2);
}

#[test]
fn kill_is_terminal_idempotent_and_closes_the_source() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    session
        .capture(&mut source, &focus("firefox"), &[], 100)
        .unwrap();
    let token = session
        .issue_approval(&click(10, 10), &focus("firefox"), 200, ENTROPY)
        .unwrap();
    session.kill_with_source(&mut source, KillReason::UserStop, 300);
    session.kill(KillReason::GlobalShortcut, 400);
    assert_eq!(
        session.state(),
        CaptureSessionState::Killed {
            reason: KillReason::UserStop
        }
    );
    assert!(source.closed);
    assert_eq!(session.pending_approvals(), 0);
    assert!(
        session
            .capture(&mut source, &focus("firefox"), &[], 500)
            .is_err()
    );
    assert!(
        session
            .consume_approval(&token, &click(10, 10), 500)
            .is_err()
    );
    assert!(session.resume(true, 500).is_err());
    let kills = session.history().filter(|r| r.event == "killed").count();
    assert_eq!(kills, 1);

    // Stop before start still wins.
    let mut session = CaptureSession::new("s", "a", config()).unwrap();
    session.kill(KillReason::UserStop, 0);
    assert!(
        session
            .start(CaptureOrigin::UserExplicit, consent(), 10)
            .is_err()
    );
}

#[test]
fn idle_and_wall_clock_expiry_end_the_session() {
    let mut cfg = config();
    cfg.budgets = SessionBudgets {
        idle_timeout_ms: 10_000,
        wall_clock_ms: 60_000,
        ..SessionBudgets::default()
    };
    let mut session = started(cfg);
    let mut source = MockFrameSource::new(1920, 1080);
    session
        .capture(&mut source, &focus("firefox"), &[], 5_000)
        .unwrap();
    assert_eq!(session.check_expiry(14_999), CaptureSessionState::Active);
    assert_eq!(
        session.check_expiry(15_000),
        CaptureSessionState::Expired {
            reason: KillReason::IdleTimeout
        }
    );
    // Expiry is recorded once and capture stays refused.
    assert!(
        session
            .capture(&mut source, &focus("firefox"), &[], 16_000)
            .is_err()
    );
    assert_eq!(
        session.history().filter(|r| r.event == "expired").count(),
        1
    );

    // Activity holds off idle expiry, never the wall clock.
    let mut cfg = config();
    cfg.budgets = SessionBudgets {
        max_frames: 200,
        idle_timeout_ms: 10_000,
        wall_clock_ms: 60_000,
        ..SessionBudgets::default()
    };
    let mut session = started(cfg);
    for t in (0..60_000).step_by(5_000) {
        session
            .capture(&mut source, &focus("firefox"), &[], t)
            .unwrap();
    }
    assert_eq!(
        session.check_expiry(60_000),
        CaptureSessionState::Expired {
            reason: KillReason::WallClockLimit
        }
    );
}

#[test]
fn frame_budget_exhaustion_kills_the_session() {
    let mut cfg = config();
    cfg.budgets.max_frames = 2;
    let mut session = started(cfg);
    let mut source = MockFrameSource::new(800, 600);
    session
        .capture(&mut source, &focus("firefox"), &[], 0)
        .unwrap();
    session
        .capture(&mut source, &focus("firefox"), &[], 100)
        .unwrap();
    assert_eq!(
        session.capture(&mut source, &focus("firefox"), &[], 200),
        Err(ControlError::BudgetExhausted("frames").into())
    );
    assert_eq!(
        session.state(),
        CaptureSessionState::Killed {
            reason: KillReason::BudgetExhausted
        }
    );
    assert_eq!(source.requests, 2);
}

// --- frames, downscale, redaction -------------------------------------

#[test]
fn mock_frames_are_deterministic_and_downscaled() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(2560, 1440);
    let first = session
        .capture(&mut source, &focus("org.kde.Dolphin.desktop"), &[], 100)
        .unwrap();
    assert_eq!((first.stream_width, first.stream_height), (2560, 1440));
    assert_eq!(
        (first.screenshot_width, first.screenshot_height),
        (1280, 720)
    );
    assert_eq!(first.sequence, 1);
    assert_eq!(first.app_id.as_deref(), Some("org.kde.dolphin"));
    assert_eq!(first.frame_hash.len(), 64);
    let second = session
        .capture(&mut source, &focus("firefox"), &[], 200)
        .unwrap();
    assert_ne!(first.frame_hash, second.frame_hash);
    assert_eq!(second.sequence, 2);

    // Never upscale, keep aspect, honour a tighter tier edge.
    assert_eq!(downscale_dimensions(800, 600, 1280), (800, 600));
    assert_eq!(downscale_dimensions(1920, 1080, 1280), (1280, 720));
    assert_eq!(downscale_dimensions(1080, 1920, 1280), (720, 1280));
    assert_eq!(downscale_dimensions(2560, 1440, 640), (640, 360));
    let mut cfg = config();
    cfg.max_longest_edge = 640;
    let mut session = started(cfg);
    let frame = session
        .capture(&mut source, &focus("firefox"), &[], 0)
        .unwrap();
    assert_eq!(
        (frame.screenshot_width, frame.screenshot_height),
        (640, 360)
    );
}

#[test]
fn redaction_zones_convert_to_screenshot_space_and_block_targets() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(2560, 1440);
    // FALCON window occupying the top-left quarter of the stream.
    let zones = [RedactionZone::new(
        0,
        0,
        1280,
        720,
        RedactionReason::FalconWindow,
    )];
    let mut own = focus("firefox");
    own.is_falcon_window = true;
    let frame = session.capture(&mut source, &own, &zones, 100).unwrap();
    assert_eq!(frame.redaction_zones.len(), 1);
    let zone = frame.redaction_zones[0];
    assert_eq!((zone.x, zone.y), (0, 0));
    assert!((639..=641).contains(&zone.width), "{zone:?}");
    assert!((359..=361).contains(&zone.height), "{zone:?}");
    assert!(frame.is_redacted(Point::new(100, 100)));
    assert!(!frame.is_redacted(Point::new(1000, 600)));
    // Mapping reuses the S1 geometry outside the zone, and
    // refuses inside it.
    assert_eq!(
        frame.screenshot_to_stream(Point::new(640, 360)).unwrap(),
        Point::new(1281, 721)
    );
    assert_eq!(
        frame.screenshot_to_display(Point::new(100, 100)),
        Err(CaptureError::RedactedTarget)
    );
    // A future action aimed into the zone gets no approval.
    assert_eq!(
        session.issue_approval(&click(100, 100), &focus("firefox"), 200, ENTROPY),
        Err(CaptureError::RedactedTarget)
    );
}

#[test]
fn falcon_window_and_password_field_require_redaction_zones() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    let mut own = focus("firefox");
    own.is_falcon_window = true;
    assert!(matches!(
        session.capture(&mut source, &own, &[], 0),
        Err(CaptureError::MissingRedaction(_))
    ));
    let mut field = focus("firefox");
    field.element_is_password = true;
    assert!(matches!(
        session.capture(&mut source, &field, &[], 0),
        Err(CaptureError::MissingRedaction(_))
    ));
    // Refused captures never reach the source or spend budget.
    assert_eq!(source.requests, 0);
    assert_eq!(session.frames_captured(), 0);
    let zones = [RedactionZone::new(
        100,
        100,
        400,
        60,
        RedactionReason::PasswordField,
    )];
    session.capture(&mut source, &field, &zones, 100).unwrap();
    assert_eq!(source.requests, 1);
}

#[test]
fn malformed_frames_and_zones_kill_the_session() {
    // Zone outside the stream: redaction cannot be trusted.
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    let zones = [RedactionZone::new(
        1900,
        0,
        100,
        100,
        RedactionReason::UserMarked,
    )];
    assert!(
        session
            .capture(&mut source, &focus("firefox"), &zones, 0)
            .is_err()
    );
    assert_eq!(
        session.state(),
        CaptureSessionState::Killed {
            reason: KillReason::PlatformError
        }
    );

    // A bad frame hash from the source is a platform error too.
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    source.queue(SourceFrame {
        stream_width: 1920,
        stream_height: 1080,
        frame_hash: "not-a-hash".to_string(),
    });
    assert!(
        session
            .capture(&mut source, &focus("firefox"), &[], 0)
            .is_err()
    );
    assert_eq!(
        session.state(),
        CaptureSessionState::Killed {
            reason: KillReason::PlatformError
        }
    );

    // Source failure kills the session; the budget was spent.
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    source.fail_next("portal went away");
    assert!(
        session
            .capture(&mut source, &focus("firefox"), &[], 0)
            .is_err()
    );
    assert_eq!(
        session.state(),
        CaptureSessionState::Killed {
            reason: KillReason::PlatformError
        }
    );
}

// --- denylist and vault refusals ---------------------------------------

#[test]
fn denylisted_windows_are_never_captured() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    for app in ["bitwarden", "org.keepassxc.KeePassXC", "polkit-agent"] {
        assert!(
            matches!(
                session.capture(&mut source, &focus(app), &[], 0),
                Err(CaptureError::Refused(_))
            ),
            "{app}"
        );
    }
    // Title heuristics catch auth dialogs with unhelpful app ids.
    let mut dialog = focus("org.example.helper");
    dialog.window_title = Some("Authentication Required".to_string());
    assert!(session.capture(&mut source, &dialog, &[], 0).is_err());
    // Nothing reached the source, nothing spent the budget, and
    // the session is still usable for an allowed window.
    assert_eq!(source.requests, 0);
    assert_eq!(session.state(), CaptureSessionState::Active);
    session
        .capture(&mut source, &focus("firefox"), &[], 100)
        .unwrap();
    // History carries neither the window title nor the denylisted
    // app id.
    let json = serde_json::to_string(&session.history().collect::<Vec<_>>()).unwrap();
    assert!(!json.contains("Authentication Required"), "{json}");
    assert!(!json.contains("bitwarden"), "{json}");
    assert!(json.contains("capture_refused"), "{json}");
}

#[test]
fn revealed_vault_secret_refuses_capture() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    let mut revealed = focus("firefox");
    revealed.vault_secret_revealed = true;
    assert!(matches!(
        session.capture(&mut source, &revealed, &[], 0),
        Err(CaptureError::Refused(_))
    ));
    assert_eq!(source.requests, 0);
    assert_eq!(
        evaluate_capture(&revealed),
        Decision::Refused {
            reason: Refusal::VaultSecretRevealed
        }
    );
    assert!(matches!(
        evaluate_capture(&focus("bitwarden")),
        Decision::Refused {
            reason: Refusal::HardDenylist(_)
        }
    ));
}

// --- retention policy ---------------------------------------------------

#[test]
fn retention_defaults_to_no_storage_and_needs_opt_in() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    let frame = session
        .capture(&mut source, &focus("firefox"), &[], 0)
        .unwrap();
    assert_eq!(frame.retention, RetentionDecision::DiscardAfterUse);
    assert_eq!(session.retained_thumbnails(), 0);

    // Retention without the recorded opt-in is refused at config.
    let mut cfg = config();
    cfg.retention = RetentionPolicy::HashOnly;
    assert!(CaptureSession::new("s", "a", cfg.clone()).is_err());
    cfg.retention_user_opt_in = true;
    let mut session = started(cfg);
    let frame = session
        .capture(&mut source, &focus("firefox"), &[], 0)
        .unwrap();
    assert_eq!(frame.retention, RetentionDecision::KeepHashOnly);

    // Thumbnail caps are hard ceilings, and the cap falling back
    // is hash-only, never more storage than opted into.
    let mut cfg = config();
    cfg.retention_user_opt_in = true;
    cfg.retention = RetentionPolicy::EncryptedThumbnail {
        max_frames: MAX_RETAINED_THUMBNAILS + 1,
        max_age_ms: 60_000,
    };
    assert!(CaptureSession::new("s", "a", cfg.clone()).is_err());
    cfg.retention = RetentionPolicy::EncryptedThumbnail {
        max_frames: 2,
        max_age_ms: MAX_THUMBNAIL_AGE_MS + 1,
    };
    assert!(CaptureSession::new("s", "a", cfg.clone()).is_err());
    cfg.retention = RetentionPolicy::EncryptedThumbnail {
        max_frames: 2,
        max_age_ms: 60_000,
    };
    let mut session = started(cfg);
    let decisions: Vec<_> = (0..3)
        .map(|i| {
            session
                .capture(&mut source, &focus("firefox"), &[], i * 100)
                .unwrap()
                .retention
        })
        .collect();
    assert_eq!(
        decisions,
        vec![
            RetentionDecision::KeepEncryptedThumbnail,
            RetentionDecision::KeepEncryptedThumbnail,
            RetentionDecision::KeepHashOnly,
        ]
    );
    assert_eq!(session.retained_thumbnails(), 2);
}

#[test]
fn config_ceilings_are_refused_not_clamped() {
    let mut cfg = config();
    cfg.max_longest_edge = DEFAULT_MAX_LONGEST_EDGE + 1;
    assert!(CaptureSession::new("s", "a", cfg.clone()).is_err());
    cfg.max_longest_edge = MIN_LONGEST_EDGE - 1;
    assert!(CaptureSession::new("s", "a", cfg.clone()).is_err());
    cfg = config();
    cfg.budgets.wall_clock_ms = WALL_CLOCK_CEILING_MS + 1;
    assert!(CaptureSession::new("s", "a", cfg).is_err());
    assert!(CaptureSession::new("", "a", config()).is_err());
    assert!(CaptureSession::new("s", " ", config()).is_err());
}

// --- approval binding for a future action -------------------------------

#[test]
fn approval_binds_to_action_and_latest_frame() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    let frame = session
        .capture(&mut source, &focus("firefox"), &[], 100)
        .unwrap();
    let token = session
        .issue_approval(&click(10, 10), &focus("firefox"), 200, ENTROPY)
        .unwrap();
    let bound = session
        .consume_approval(&token, &click(10, 10), 300)
        .unwrap();
    assert_eq!(bound.action_kind, "click");
    assert_eq!(bound.frame_hash, frame.frame_hash);
    assert_eq!(bound.frame_sequence, 1);
    assert_eq!(bound.tier, RiskTier::Low);
    // Single use.
    assert!(
        session
            .consume_approval(&token, &click(10, 10), 300)
            .is_err()
    );

    // A different action spends the token without binding.
    let token = session
        .issue_approval(&click(10, 10), &focus("firefox"), 400, ENTROPY)
        .unwrap();
    assert_eq!(
        session.consume_approval(&token, &click(10, 11), 500),
        Err(ControlError::ApprovalWrongAction.into())
    );
    assert!(
        session
            .consume_approval(&token, &click(10, 10), 500)
            .is_err()
    );

    // A newer frame makes an outstanding approval stale: the user
    // approved against a screen that no longer exists.
    let token = session
        .issue_approval(&click(10, 10), &focus("firefox"), 600, ENTROPY)
        .unwrap();
    session
        .capture(&mut source, &focus("firefox"), &[], 700)
        .unwrap();
    assert_eq!(
        session.consume_approval(&token, &click(10, 10), 800),
        Err(CaptureError::StaleFrame)
    );

    // Tokens expire on the S1 approval lifetime.
    let token = session
        .issue_approval(&click(10, 10), &focus("firefox"), 1_000, ENTROPY)
        .unwrap();
    assert_eq!(
        session.consume_approval(&token, &click(10, 10), 1_000 + APPROVAL_TTL_MS),
        Err(ControlError::ApprovalExpired.into())
    );
    // Weak entropy is refused.
    assert_eq!(
        session.issue_approval(&click(10, 10), &focus("firefox"), 2_000, b"short"),
        Err(ControlError::WeakEntropy.into())
    );
}

#[test]
fn refused_actions_get_no_approval_token() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    session
        .capture(&mut source, &focus("firefox"), &[], 0)
        .unwrap();
    // Denylisted app, unlisted app, FALCON window, password field.
    assert!(
        session
            .issue_approval(&click(1, 1), &focus("bitwarden"), 100, ENTROPY)
            .is_err()
    );
    assert!(
        session
            .issue_approval(&click(1, 1), &focus("some-editor"), 100, ENTROPY)
            .is_err()
    );
    let mut own = focus("firefox");
    own.is_falcon_window = true;
    assert!(
        session
            .issue_approval(&click(1, 1), &own, 100, ENTROPY)
            .is_err()
    );
    let mut field = focus("firefox");
    field.element_is_password = true;
    let typing = Action::Type {
        text: "hunter2".to_string(),
    };
    assert!(
        session
            .issue_approval(&typing, &field, 100, ENTROPY)
            .is_err()
    );
    assert_eq!(session.pending_approvals(), 0);
}

// --- history shape -------------------------------------------------------

#[test]
fn history_has_no_image_bytes_titles_or_typed_text() {
    let mut session = started(config());
    let mut source = MockFrameSource::new(1920, 1080);
    let mut titled = focus("firefox");
    titled.window_title = Some("Bank account - secret page".to_string());
    let frame = session.capture(&mut source, &titled, &[], 100).unwrap();
    let typing = Action::Type {
        text: "my secret sentence".to_string(),
    };
    let token = session
        .issue_approval(&typing, &focus("firefox"), 200, ENTROPY)
        .unwrap();
    session.consume_approval(&token, &typing, 300).unwrap();
    session.kill(KillReason::UserStop, 400);

    let records: Vec<_> = session.history().cloned().collect();
    let json = serde_json::to_string(&records).unwrap();
    assert!(!json.contains("secret"), "{json}");
    assert!(!json.contains("Bank account"), "{json}");
    assert!(json.contains("type 18 characters"), "{json}");
    assert!(json.contains(&frame.frame_hash), "{json}");
    assert!(json.contains("discard_after_use"), "{json}");
    let events: Vec<&str> = records.iter().map(|r| r.event.as_str()).collect();
    assert_eq!(
        events,
        vec![
            "started",
            "capture",
            "approval_issued",
            "approval_consumed",
            "killed"
        ]
    );
    assert!(records.iter().all(|r| r.account == "account-a"));
    assert!(records.iter().all(|r| r.session_id == "capture-1"));
}

#[test]
fn coordinate_mapping_reuses_scale_and_offset() {
    let mut cfg = config();
    cfg.scale = 2.0;
    cfg.offset_x = -1920;
    let mut session = started(cfg);
    let mut source = MockFrameSource::new(3840, 2160);
    let frame = session
        .capture(&mut source, &focus("firefox"), &[], 0)
        .unwrap();
    assert_eq!(
        (frame.screenshot_width, frame.screenshot_height),
        (1280, 720)
    );
    let display = frame.screenshot_to_display(Point::new(640, 360)).unwrap();
    assert!((display.x - (-960)).abs() <= 2, "{display:?}");
    assert!((display.y - 540).abs() <= 2, "{display:?}");
    // Out-of-frame targets are refused, never clamped.
    assert!(frame.screenshot_to_stream(Point::new(1280, 0)).is_err());
    assert!(
        session
            .issue_approval(&click(5000, 10), &focus("firefox"), 100, ENTROPY)
            .is_err()
    );
}
