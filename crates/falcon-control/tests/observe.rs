// Vision observe and describe tests (v0.0.9 point S4, VM-safe
// half). Everything runs against the mock frame source and the
// mock vision describer with injected time: no OS capture, no
// portal, no AT-SPI tree, no model pair, no live data. A green
// run proves the observe rules, not any platform or backend.
// Real capture, real element trees, and a real pair stay
// ThinkPad work.

use falcon_control::capture::*;
use falcon_control::observe::*;
use falcon_control::*;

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

fn config() -> ObserveConfig {
    ObserveConfig {
        pair_suggestion: Some("mock-pair-small".to_string()),
        ..ObserveConfig::default()
    }
}

fn started() -> ObserveSession {
    let mut session = ObserveSession::new("observe-1", "account-a", config()).unwrap();
    session
        .start(CaptureOrigin::UserExplicit, consent(), 0)
        .unwrap();
    session
}

fn pair() -> VisionPairRef {
    VisionPairRef::new("mock-vlm", "mock-vlm-mmproj").unwrap()
}

fn make_source() -> MockFrameSource {
    // 1280x720 needs no downscale, so stream, screenshot, and
    // fixture element coordinates all agree.
    MockFrameSource::new(1280, 720)
}

fn timing() -> ObserveTimingInput {
    ObserveTimingInput { capture_ms: 30 }
}

fn observe_ok(
    session: &mut ObserveSession,
    source: &mut MockFrameSource,
    describer: &mut MockVisionDescriber,
    elements: &[AccessibilityElement],
    now_ms: u64,
) -> Observation {
    session
        .observe(
            source,
            describer,
            &focus("firefox"),
            &[],
            elements,
            Some("What is on the screen?"),
            timing(),
            now_ms,
        )
        .unwrap()
}

// --- refusal when no pair is installed --------------------------------

#[test]
fn no_pair_refuses_cleanly_before_any_capture() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::without_pair();
    let error = session
        .observe(
            &mut source,
            &mut describer,
            &focus("firefox"),
            &[],
            &mock_element_fixture(),
            Some("What is on the screen?"),
            timing(),
            100,
        )
        .unwrap_err();
    let ObserveError::NoVisionPair { detail } = &error else {
        panic!("expected NoVisionPair, got {error:?}");
    };
    // Plain reason, the tier suggestion, and the no-download
    // rule, with no text model pretending to see.
    assert!(
        detail.contains("No vision model pair is installed"),
        "{detail}"
    );
    assert!(detail.contains("mock-pair-small"), "{detail}");
    assert!(
        detail.contains("Nothing is downloaded automatically"),
        "{detail}"
    );
    // Nothing was captured, no frame budget spent, the describer
    // never ran, and the session survives for a later retry.
    assert_eq!(source.requests, 0);
    assert_eq!(describer.calls, 0);
    assert_eq!(session.frames_captured(), 0);
    assert_eq!(session.state(), CaptureSessionState::Active);
    let mut with_pair = MockVisionDescriber::with_pair(pair());
    let observation = observe_ok(
        &mut session,
        &mut source,
        &mut with_pair,
        &mock_element_fixture(),
        200,
    );
    assert_eq!(observation.pair, pair());
}

#[test]
fn invalid_pair_refuses_before_any_capture() {
    assert!(VisionPairRef::new("same", "same").is_err());
    assert!(VisionPairRef::new("", "mmproj").is_err());
    assert!(VisionPairRef::new("model", "  ").is_err());
    // A describer that bypasses the constructor is still checked.
    struct BadPair;
    impl VisionDescriber for BadPair {
        fn name(&self) -> &'static str {
            "bad-pair-stub"
        }
        fn pair(&self) -> Option<VisionPairRef> {
            Some(VisionPairRef {
                model_id: "same".to_string(),
                projector_id: "same".to_string(),
            })
        }
        fn describe(&mut self, _request: &DescribeRequest) -> Result<DescribeOutput, ControlError> {
            panic!("describe must not run for an invalid pair");
        }
    }
    let mut session = started();
    let mut source = make_source();
    let error = session
        .observe(
            &mut source,
            &mut BadPair,
            &focus("firefox"),
            &[],
            &[],
            None,
            timing(),
            100,
        )
        .unwrap_err();
    assert!(matches!(error, ObserveError::InvalidPair(_)), "{error:?}");
    assert_eq!(source.requests, 0);
}

// --- explicit user-started session only -------------------------------

#[test]
fn only_an_explicit_user_action_can_start_an_observe_session() {
    for origin in [
        CaptureOrigin::ModelRequest,
        CaptureOrigin::ApiRequest,
        CaptureOrigin::Scheduled,
    ] {
        let mut session = ObserveSession::new("s", "a", config()).unwrap();
        assert_eq!(
            session.start(origin, consent(), 0),
            Err(CaptureError::NotUserStarted.into()),
            "{origin:?}"
        );
        assert_eq!(session.state(), CaptureSessionState::Idle);
    }
    // Observe before start captures nothing, pair or no pair.
    let mut session = ObserveSession::new("s", "a", config()).unwrap();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    assert!(
        session
            .observe(
                &mut source,
                &mut describer,
                &focus("firefox"),
                &[],
                &[],
                None,
                timing(),
                0,
            )
            .is_err()
    );
    assert_eq!(source.requests, 0);
    assert_eq!(describer.calls, 0);
}

#[test]
fn denylisted_window_and_revealed_vault_refuse_before_describe() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    assert!(
        session
            .observe(
                &mut source,
                &mut describer,
                &focus("bitwarden"),
                &[],
                &mock_element_fixture(),
                None,
                timing(),
                100,
            )
            .is_err()
    );
    let revealed = FocusContext {
        vault_secret_revealed: true,
        ..focus("firefox")
    };
    assert!(
        session
            .observe(
                &mut source,
                &mut describer,
                &revealed,
                &[],
                &mock_element_fixture(),
                None,
                timing(),
                200,
            )
            .is_err()
    );
    assert_eq!(source.requests, 0);
    assert_eq!(describer.calls, 0);
    assert_eq!(session.state(), CaptureSessionState::Active);
}

// --- mock describe, timings, grounding --------------------------------

#[test]
fn mock_describe_is_labelled_and_timed() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    let observation = observe_ok(
        &mut session,
        &mut source,
        &mut describer,
        &mock_element_fixture(),
        100,
    );
    assert!(observation.description.contains("[mock vision]"));
    assert!(observation.description.contains("no model saw this frame"));
    assert_eq!(observation.describer_name, "mock");
    assert!(observation.describer_is_mock);
    assert!(observation.timings_are_mock);
    assert_eq!(observation.timings.capture_ms, 30);
    assert_eq!(observation.timings.vision_encode_ms, Some(12));
    assert_eq!(observation.timings.decode_ms, Some(40));
    assert_eq!(observation.timings.decode_tokens, Some(20));
    assert_eq!(observation.timings.total_ms, 82);
    assert_eq!(observation.timings.decode_tokens_per_second(), Some(500.0));
    assert_eq!(session.observations(), 1);
    assert_eq!(describer.calls, 1);
    // The fixture password field never reaches the model list.
    assert_eq!(observation.dropped_password_elements, 1);
    assert_eq!(observation.dropped_redacted_elements, 0);
    assert!(
        observation
            .elements
            .iter()
            .all(|element| element.role != ElementRole::PasswordField)
    );
    // Element grounding: first enabled non-window element, its
    // centre, labelled as an accessibility element.
    assert_eq!(observation.coordinate_mode, CoordinateMode::ElementIds);
    let target = observation.proposed_target.unwrap();
    assert_eq!(target.source, GroundingSource::ElementId);
    assert_eq!(target.element_id.as_deref(), Some("mock-save"));
    assert_eq!(target.point, Point::new(160, 120));
    assert_eq!(target.label(), "accessibility element");
    assert!(observation.target_refusal.is_none());
}

#[test]
fn vision_coordinates_are_labelled_fallback() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    let observation = observe_ok(&mut session, &mut source, &mut describer, &[], 100);
    assert_eq!(
        observation.coordinate_mode,
        CoordinateMode::VisionOnlyFallback
    );
    assert!(observation.coordinate_mode.label().contains("fallback"));
    let target = observation.proposed_target.unwrap();
    assert_eq!(target.source, GroundingSource::VisionCoordinatesFallback);
    assert_eq!(target.element_id, None);
    assert_eq!(target.point, Point::new(640, 360));
    assert!(target.label().contains("fallback, unverified"));
}

#[test]
fn hallucinated_and_redacted_targets_are_dropped_not_executed() {
    // Unknown element id: answer survives, target does not.
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    describer.propose_target(ProposedTarget::Element {
        element_id: "no-such-element".to_string(),
    });
    let observation = observe_ok(
        &mut session,
        &mut source,
        &mut describer,
        &mock_element_fixture(),
        100,
    );
    assert!(observation.proposed_target.is_none());
    assert!(
        observation
            .target_refusal
            .unwrap()
            .contains("no-such-element")
    );

    // Coordinates inside a redaction zone, and off-frame.
    for point in [Point::new(110, 110), Point::new(5000, 10)] {
        let mut session = started();
        let mut source = make_source();
        let mut describer = MockVisionDescriber::with_pair(pair());
        describer.propose_target(ProposedTarget::Coordinates { point });
        let zones = [RedactionZone::new(
            100,
            100,
            120,
            40,
            RedactionReason::UserMarked,
        )];
        let observation = session
            .observe(
                &mut source,
                &mut describer,
                &focus("firefox"),
                &zones,
                &mock_element_fixture(),
                None,
                timing(),
                100,
            )
            .unwrap();
        assert!(observation.proposed_target.is_none(), "{point:?}");
        assert!(observation.target_refusal.is_some(), "{point:?}");
        assert_eq!(session.state(), CaptureSessionState::Active);
    }
}

#[test]
fn decode_rate_is_none_without_a_measured_decode() {
    let timings = ObservationTimings {
        capture_ms: 10,
        vision_encode_ms: None,
        decode_ms: None,
        decode_tokens: None,
        total_ms: 10,
    };
    assert_eq!(timings.decode_tokens_per_second(), None);
    let zero = ObservationTimings {
        decode_ms: Some(0),
        decode_tokens: Some(5),
        ..timings
    };
    assert_eq!(zero.decode_tokens_per_second(), None);
}

// --- redaction and history ---------------------------------------------

#[test]
fn redacted_elements_are_dropped_with_their_labels() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    // Zone over the Save button; stream and screenshot agree.
    let zones = [RedactionZone::new(
        100,
        100,
        120,
        40,
        RedactionReason::UserMarked,
    )];
    let observation = session
        .observe(
            &mut source,
            &mut describer,
            &focus("firefox"),
            &zones,
            &mock_element_fixture(),
            Some("What is on the screen?"),
            timing(),
            100,
        )
        .unwrap();
    // The Save button and the window container touching the zone.
    assert_eq!(observation.dropped_redacted_elements, 2);
    assert!(
        observation
            .elements
            .iter()
            .all(|element| element.element_id != "mock-save"
                && element.element_id != "mock-window")
    );
    // Grounding moves to the next visible element.
    assert_eq!(
        observation.proposed_target.unwrap().element_id.as_deref(),
        Some("mock-search")
    );
    assert_eq!(observation.frame.redaction_zones.len(), 1);
    assert_eq!(
        observation.frame.retention,
        RetentionDecision::DiscardAfterUse
    );
}

#[test]
fn history_carries_no_image_bytes_labels_question_or_answer() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    let secret_question = "read the code hunter2-secret off the screen";
    session
        .observe(
            &mut source,
            &mut describer,
            &focus("firefox"),
            &[],
            &mock_element_fixture(),
            Some(secret_question),
            timing(),
            100,
        )
        .unwrap();
    let history = session.history();
    let json = serde_json::to_string(&history).unwrap();
    for leaked in [
        "hunter2-secret",
        "Save",
        "Search",
        "Password",
        "Mock window",
        "no model saw this frame",
        "data:image",
        "base64",
    ] {
        assert!(!json.contains(leaked), "history leaked {leaked}: {json}");
    }
    // What history does keep: the frame hash, counts, retention.
    let observe = history
        .iter()
        .find(|record| record.event == "observe")
        .unwrap();
    assert_eq!(observe.frame_hash.as_ref().unwrap().len(), 64);
    assert_eq!(observe.retention, Some(RetentionDecision::DiscardAfterUse));
    assert!(observe.detail.contains("mock describer (mock)"));
    assert!(observe.detail.contains("question 43 characters"));
    assert!(history.iter().any(|record| record.event == "capture"));
    assert!(history.iter().any(|record| record.event == "started"));
}

// --- element bounds validation -----------------------------------------

#[test]
fn element_bounds_are_validated_before_the_describer_runs() {
    let bad_lists: Vec<Vec<AccessibilityElement>> = vec![
        // Zero size.
        vec![AccessibilityElement::new(
            "a",
            ElementRole::Button,
            Some("A"),
            ElementBounds::new(10, 10, 0, 20),
        )],
        // Negative origin.
        vec![AccessibilityElement::new(
            "a",
            ElementRole::Button,
            Some("A"),
            ElementBounds::new(-5, 10, 20, 20),
        )],
        // Duplicate ids.
        vec![
            AccessibilityElement::new(
                "a",
                ElementRole::Button,
                Some("A"),
                ElementBounds::new(10, 10, 20, 20),
            ),
            AccessibilityElement::new(
                "a",
                ElementRole::Button,
                Some("B"),
                ElementBounds::new(50, 10, 20, 20),
            ),
        ],
        // Whitespace in the id.
        vec![AccessibilityElement::new(
            "a b",
            ElementRole::Button,
            Some("A"),
            ElementBounds::new(10, 10, 20, 20),
        )],
        // Control character in the label.
        vec![AccessibilityElement::new(
            "a",
            ElementRole::Button,
            Some("bad\u{7}label"),
            ElementBounds::new(10, 10, 20, 20),
        )],
    ];
    for elements in bad_lists {
        let mut session = started();
        let mut source = make_source();
        let mut describer = MockVisionDescriber::with_pair(pair());
        let error = session
            .observe(
                &mut source,
                &mut describer,
                &focus("firefox"),
                &[],
                &elements,
                None,
                timing(),
                100,
            )
            .unwrap_err();
        assert!(
            matches!(error, ObserveError::InvalidElement(_)),
            "{error:?}"
        );
        // Basic validation runs before capture: nothing spent.
        assert_eq!(source.requests, 0);
        assert_eq!(describer.calls, 0);
    }

    // Too many elements.
    let many: Vec<AccessibilityElement> = (0..=MAX_ELEMENTS)
        .map(|index| {
            AccessibilityElement::new(
                format!("el-{index}"),
                ElementRole::Label,
                None,
                ElementBounds::new(0, 0, 10, 10),
            )
        })
        .collect();
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    assert!(
        session
            .observe(
                &mut source,
                &mut describer,
                &focus("firefox"),
                &[],
                &many,
                None,
                timing(),
                100,
            )
            .is_err()
    );
    assert_eq!(source.requests, 0);
    assert_eq!(describer.calls, 0);
}

#[test]
fn element_outside_the_frame_refuses_after_capture_before_describe() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    let elements = vec![AccessibilityElement::new(
        "off-frame",
        ElementRole::Button,
        Some("Off"),
        ElementBounds::new(1200, 700, 200, 40),
    )];
    let error = session
        .observe(
            &mut source,
            &mut describer,
            &focus("firefox"),
            &[],
            &elements,
            None,
            timing(),
            100,
        )
        .unwrap_err();
    assert!(
        matches!(error, ObserveError::InvalidElement(_)),
        "{error:?}"
    );
    // The frame was captured (frame-fit needs it) but the
    // describer never saw the bad list, and the session survives.
    assert_eq!(source.requests, 1);
    assert_eq!(describer.calls, 0);
    assert_eq!(session.state(), CaptureSessionState::Active);
    assert_eq!(session.observations(), 0);
}

#[test]
fn grounded_target_constructors_enforce_the_frame() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    let zones = [RedactionZone::new(
        100,
        100,
        120,
        40,
        RedactionReason::FalconWindow,
    )];
    let falcon_focus = FocusContext {
        is_falcon_window: true,
        ..focus("falcon")
    };
    let observation = session
        .observe(
            &mut source,
            &mut describer,
            &falcon_focus,
            &zones,
            &mock_element_fixture(),
            None,
            timing(),
            100,
        )
        .unwrap();
    let frame = &observation.frame;
    assert!(GroundedTarget::from_vision_coordinates(Point::new(110, 110), frame).is_err());
    assert!(GroundedTarget::from_vision_coordinates(Point::new(1280, 10), frame).is_err());
    assert!(GroundedTarget::from_vision_coordinates(Point::new(-1, 10), frame).is_err());
    let ok = GroundedTarget::from_vision_coordinates(Point::new(640, 360), frame).unwrap();
    assert_eq!(ok.source, GroundingSource::VisionCoordinatesFallback);
}

#[test]
fn atspi_roles_map_and_unknown_stays_unknown() {
    assert_eq!(
        ElementRole::from_atspi_role("push button"),
        ElementRole::Button
    );
    assert_eq!(
        ElementRole::from_atspi_role("password text"),
        ElementRole::PasswordField
    );
    assert_eq!(ElementRole::from_atspi_role("frame"), ElementRole::Window);
    assert_eq!(ElementRole::from_atspi_role("page tab"), ElementRole::Tab);
    assert_eq!(
        ElementRole::from_atspi_role("some future role"),
        ElementRole::Unknown
    );
    // Fixture bounds all fit its stated 1280x720 frame.
    for element in mock_element_fixture() {
        assert!(element.bounds.x >= 0 && element.bounds.y >= 0);
        assert!(element.bounds.x + element.bounds.width as i32 <= 1280);
        assert!(element.bounds.y + element.bounds.height as i32 <= 720);
    }
}

// --- expiry, failure, question rules -----------------------------------

#[test]
fn expiry_is_reused_before_and_during_describe() {
    // Idle expiry: default idle timeout is two minutes.
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    assert!(
        session
            .observe(
                &mut source,
                &mut describer,
                &focus("firefox"),
                &[],
                &[],
                None,
                timing(),
                121_000,
            )
            .is_err()
    );
    assert_eq!(source.requests, 0);
    assert_eq!(describer.calls, 0);
    assert!(matches!(
        session.state(),
        CaptureSessionState::Expired { .. }
    ));

    // A describe that runs past the idle window discards its
    // answer and leaves the session expired.
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    describer.vision_encode_ms = 130_000;
    let error = session
        .observe(
            &mut source,
            &mut describer,
            &focus("firefox"),
            &[],
            &[],
            None,
            timing(),
            100,
        )
        .unwrap_err();
    assert_eq!(error, ObserveError::ExpiredDuringDescribe);
    assert!(matches!(
        session.state(),
        CaptureSessionState::Expired { .. }
    ));
    assert_eq!(session.observations(), 0);
}

#[test]
fn describer_failure_kills_the_session() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    describer.fail_next("mock backend exploded");
    let error = session
        .observe(
            &mut source,
            &mut describer,
            &focus("firefox"),
            &[],
            &mock_element_fixture(),
            None,
            timing(),
            100,
        )
        .unwrap_err();
    assert!(
        matches!(error, ObserveError::DescriberFailed(_)),
        "{error:?}"
    );
    assert_eq!(
        session.state(),
        CaptureSessionState::Killed {
            reason: KillReason::PlatformError
        }
    );
    assert_eq!(session.observations(), 0);
    assert!(session.latest_frame().is_none());
}

#[test]
fn malformed_describer_output_kills_the_session() {
    struct EmptyDescriber;
    impl VisionDescriber for EmptyDescriber {
        fn name(&self) -> &'static str {
            "empty-stub"
        }
        fn pair(&self) -> Option<VisionPairRef> {
            Some(pair())
        }
        fn describe(&mut self, _request: &DescribeRequest) -> Result<DescribeOutput, ControlError> {
            Ok(DescribeOutput {
                text: "   ".to_string(),
                proposed_target: None,
                vision_encode_ms: None,
                decode_ms: None,
                decode_tokens: None,
            })
        }
    }
    let mut session = started();
    let mut source = make_source();
    let error = session
        .observe(
            &mut source,
            &mut EmptyDescriber,
            &focus("firefox"),
            &[],
            &[],
            None,
            timing(),
            100,
        )
        .unwrap_err();
    assert!(
        matches!(error, ObserveError::InvalidDescription(_)),
        "{error:?}"
    );
    assert!(matches!(
        session.state(),
        CaptureSessionState::Killed { .. }
    ));
}

#[test]
fn question_rules_run_before_capture() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    let long = "x".repeat(MAX_QUESTION_CHARS + 1);
    let error = session
        .observe(
            &mut source,
            &mut describer,
            &focus("firefox"),
            &[],
            &[],
            Some(&long),
            timing(),
            100,
        )
        .unwrap_err();
    assert!(
        matches!(error, ObserveError::InvalidQuestion(_)),
        "{error:?}"
    );
    assert_eq!(source.requests, 0);
    assert_eq!(describer.calls, 0);
    // An empty question is a plain describe, not an error.
    let observation = session
        .observe(
            &mut source,
            &mut describer,
            &focus("firefox"),
            &[],
            &[],
            Some("   "),
            timing(),
            200,
        )
        .unwrap();
    assert_eq!(observation.question_chars, 0);
}

#[test]
fn pause_and_kill_delegate_to_the_capture_session() {
    let mut session = started();
    let mut source = make_source();
    let mut describer = MockVisionDescriber::with_pair(pair());
    observe_ok(&mut session, &mut source, &mut describer, &[], 100);
    session.pause(KillReason::PhysicalInput, 200).unwrap();
    assert!(
        session
            .observe(
                &mut source,
                &mut describer,
                &focus("firefox"),
                &[],
                &[],
                None,
                timing(),
                300,
            )
            .is_err()
    );
    assert_eq!(describer.calls, 1);
    // A model cannot unpause its own session.
    assert!(session.resume(false, 300).is_err());
    session.resume(true, 400).unwrap();
    observe_ok(&mut session, &mut source, &mut describer, &[], 500);
    session.kill_with_source(&mut source, KillReason::UserStop, 600);
    assert!(source.closed);
    assert_eq!(
        session.state(),
        CaptureSessionState::Killed {
            reason: KillReason::UserStop
        }
    );
}
