//! Vision observe and describe groundwork (v0.0.9 point S4,
//! VM-safe half).
//!
//! This module is the deterministic core between a captured frame
//! and a vision model pair. It wraps the S3 [`CaptureSession`], so
//! explicit user start, platform consent, expiry, pause, kill,
//! frame budgets, redaction zones, retention, and history without
//! image bytes are reused, not reimplemented. On top it adds the
//! describe step: a clean refusal when no vision pair is
//! installed, an AT-SPI-like element list the model may reference
//! by id, timing fields for capture, vision encode, and decode,
//! and honest labelling when a target comes from raw vision
//! coordinates instead of an accessibility element.
//!
//! It makes no OS calls and holds no pixels. A frame here is the
//! S3 metadata (dimensions, hash, redaction zones); the GUI layer
//! that owns the actual pixels hands them to the real backend
//! beside this request, never through this crate and never into
//! history. The real backend is the mtmd path in falcon-backends
//! (see docs/VISION_SPIKE.md); it is not built yet, so the only
//! describer in this crate is [`MockVisionDescriber`], labelled
//! mock in every output, timing, and history record it touches.
//! Nothing here is reachable from the API server, no model or
//! schedule can start a session, and no pair is ever downloaded:
//! a missing pair is a plain refusal with a suggestion, and
//! installing one stays an explicit user action elsewhere.
//!
//! Time is passed in by the caller, as everywhere in this crate.
//! Timestamps are milliseconds from the caller's clock, and the
//! capture duration is measured by the caller, which owns the
//! platform capture call.

use std::collections::{HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::capture::{
    CaptureConfig, CaptureError, CaptureFrameMeta, CaptureHistoryRecord, CaptureOrigin,
    CaptureSession, CaptureSessionState, FrameSource, RedactionZone,
};
use crate::{
    ControlError, FocusContext, KillReason, MAX_COORDINATE, MAX_ELEMENT_ID_CHARS,
    MAX_HISTORY_RECORDS, MAX_QUESTION_CHARS, Outcome, Point, RiskTier, StartConsent,
};

/// Most accessibility elements one frame may carry to the model.
/// A tree bigger than this is trimmed by the GUI to the focused
/// window first; refusing here keeps a runaway tree from becoming
/// an unbounded prompt.
pub const MAX_ELEMENTS: usize = 256;
/// Labels are truncated to this many characters before the model
/// or the chat surface sees them. A label is a name, not a value;
/// element values never enter this crate at all.
pub const MAX_ELEMENT_LABEL_CHARS: usize = 128;
/// Longest description one describe step may return.
pub const MAX_DESCRIPTION_CHARS: usize = 4000;
/// Ceiling for any single timing field. A backend reporting more
/// than ten minutes for one phase is reporting nonsense, and the
/// session would have expired long before it finished.
pub const MAX_TIMING_MS: u64 = 600_000;
/// Ceiling for decoded tokens in one describe step.
pub const MAX_DECODE_TOKENS: u32 = 100_000;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ObserveError {
    #[error(transparent)]
    Capture(#[from] CaptureError),
    #[error(transparent)]
    Control(#[from] ControlError),
    /// No vision pair is installed. The detail is written for the
    /// user: plain reason, the tier suggestion when the caller
    /// supplied one, and the no-download rule. A text model is
    /// never asked to pretend it can see.
    #[error("{detail}")]
    NoVisionPair { detail: String },
    #[error("invalid vision pair: {0}")]
    InvalidPair(String),
    #[error("invalid accessibility element: {0}")]
    InvalidElement(String),
    #[error("invalid observe question: {0}")]
    InvalidQuestion(&'static str),
    #[error("invalid description from the vision backend: {0}")]
    InvalidDescription(&'static str),
    #[error("invalid observe timing: {0}")]
    InvalidTiming(&'static str),
    #[error("the session expired while the frame was being described")]
    ExpiredDuringDescribe,
    #[error("vision backend failed: {0}")]
    DescriberFailed(String),
}

/// A language model plus its mmproj projector, named by registry
/// id. Both halves must be present and distinct: a projector is
/// never a loadable model on its own, and a model paired with
/// itself is a registry bug, refused here before any capture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionPairRef {
    pub model_id: String,
    pub projector_id: String,
}

impl VisionPairRef {
    pub fn new(
        model_id: impl Into<String>,
        projector_id: impl Into<String>,
    ) -> Result<Self, ObserveError> {
        let pair = Self {
            model_id: model_id.into(),
            projector_id: projector_id.into(),
        };
        pair.validate()?;
        Ok(pair)
    }

    pub fn validate(&self) -> Result<(), ObserveError> {
        for (what, id) in [
            ("model id", &self.model_id),
            ("projector id", &self.projector_id),
        ] {
            if id.trim().is_empty() || id.chars().count() > MAX_ELEMENT_ID_CHARS {
                return Err(ObserveError::InvalidPair(format!(
                    "{what} must be non-empty and at most {MAX_ELEMENT_ID_CHARS} characters"
                )));
            }
            if id.chars().any(|c| c.is_control()) {
                return Err(ObserveError::InvalidPair(format!(
                    "{what} must not contain control characters"
                )));
            }
        }
        if self.model_id == self.projector_id {
            return Err(ObserveError::InvalidPair(
                "a model cannot be its own projector".to_string(),
            ));
        }
        Ok(())
    }
}

/// Accessibility roles, named after the AT-SPI role vocabulary
/// the Linux tree reports. The set is closed on purpose: an
/// unrecognised platform role maps to `Unknown` instead of
/// leaking an arbitrary string into the prompt. Windows and
/// macOS trees map onto the same roles in their adapters, which
/// are ThinkPad and CI work, not claimed here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementRole {
    Window,
    Dialog,
    Button,
    CheckBox,
    RadioButton,
    ComboBox,
    TextField,
    PasswordField,
    ListItem,
    MenuItem,
    Link,
    Label,
    Image,
    Slider,
    Tab,
    Unknown,
}

impl ElementRole {
    pub fn as_str(self) -> &'static str {
        match self {
            ElementRole::Window => "window",
            ElementRole::Dialog => "dialog",
            ElementRole::Button => "button",
            ElementRole::CheckBox => "check_box",
            ElementRole::RadioButton => "radio_button",
            ElementRole::ComboBox => "combo_box",
            ElementRole::TextField => "text_field",
            ElementRole::PasswordField => "password_field",
            ElementRole::ListItem => "list_item",
            ElementRole::MenuItem => "menu_item",
            ElementRole::Link => "link",
            ElementRole::Label => "label",
            ElementRole::Image => "image",
            ElementRole::Slider => "slider",
            ElementRole::Tab => "tab",
            ElementRole::Unknown => "unknown",
        }
    }

    /// Map an AT-SPI role name as the platform reports it.
    /// Anything unlisted is `Unknown`, never a guess.
    pub fn from_atspi_role(role: &str) -> Self {
        match role.trim().to_lowercase().as_str() {
            "window" | "frame" => ElementRole::Window,
            "dialog" | "alert" => ElementRole::Dialog,
            "push button" | "button" | "toggle button" => ElementRole::Button,
            "check box" | "checkbox" => ElementRole::CheckBox,
            "radio button" => ElementRole::RadioButton,
            "combo box" => ElementRole::ComboBox,
            "text" | "entry" => ElementRole::TextField,
            "password text" => ElementRole::PasswordField,
            "list item" => ElementRole::ListItem,
            "menu item" => ElementRole::MenuItem,
            "link" => ElementRole::Link,
            "label" | "static" => ElementRole::Label,
            "image" | "icon" => ElementRole::Image,
            "slider" => ElementRole::Slider,
            "page tab" | "tab" => ElementRole::Tab,
            _ => ElementRole::Unknown,
        }
    }
}

/// Element bounds in screenshot pixels: the same downscaled space
/// the model saw, so an element id and a vision coordinate can be
/// compared against the same frame and the same redaction zones.
/// Converting display coordinates into this space is the GUI
/// adapter's job, through the S1 stream geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementBounds {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl ElementBounds {
    pub fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn centre(&self) -> Point {
        Point::new(
            self.x + (self.width / 2) as i32,
            self.y + (self.height / 2) as i32,
        )
    }

    fn right(&self) -> i64 {
        i64::from(self.x) + i64::from(self.width)
    }

    fn bottom(&self) -> i64 {
        i64::from(self.y) + i64::from(self.height)
    }

    fn validate_basic(&self) -> Result<(), ObserveError> {
        let bad = |what: &str| ObserveError::InvalidElement(what.to_string());
        if self.width == 0 || self.height == 0 {
            return Err(bad("element bounds must have non-zero size"));
        }
        if self.x < 0 || self.y < 0 {
            return Err(bad("element bounds must not start off-frame"));
        }
        if self.right() > i64::from(MAX_COORDINATE) || self.bottom() > i64::from(MAX_COORDINATE) {
            return Err(bad("element bounds are out of range"));
        }
        Ok(())
    }

    fn validate_within(&self, frame: &CaptureFrameMeta) -> Result<(), ObserveError> {
        self.validate_basic()?;
        if self.right() > i64::from(frame.screenshot_width)
            || self.bottom() > i64::from(frame.screenshot_height)
        {
            return Err(ObserveError::InvalidElement(format!(
                "element bounds lie outside the {}x{} frame",
                frame.screenshot_width, frame.screenshot_height
            )));
        }
        Ok(())
    }

    fn intersects_zone(&self, zone: &RedactionZone) -> bool {
        let zone_right = i64::from(zone.x) + i64::from(zone.width);
        let zone_bottom = i64::from(zone.y) + i64::from(zone.height);
        i64::from(self.x) < zone_right
            && i64::from(zone.x) < self.right()
            && i64::from(self.y) < zone_bottom
            && i64::from(zone.y) < self.bottom()
    }
}

/// One accessibility element the model may reference by id.
/// There is deliberately no value field: a text field's contents
/// are the user's, and only its label and bounds are grounding
/// information. Password fields are dropped before the model sees
/// the list, label included.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessibilityElement {
    pub element_id: String,
    pub role: ElementRole,
    pub label: Option<String>,
    pub bounds: ElementBounds,
    pub enabled: bool,
    pub focused: bool,
}

impl AccessibilityElement {
    pub fn new(
        element_id: impl Into<String>,
        role: ElementRole,
        label: Option<&str>,
        bounds: ElementBounds,
    ) -> Self {
        Self {
            element_id: element_id.into(),
            role,
            label: label.map(|text| text.to_string()),
            bounds,
            enabled: true,
            focused: false,
        }
    }

    fn validate_basic(&self) -> Result<(), ObserveError> {
        let bad = |what: &str| ObserveError::InvalidElement(what.to_string());
        let id_len = self.element_id.chars().count();
        if id_len == 0 || id_len > MAX_ELEMENT_ID_CHARS {
            return Err(bad("element id length is out of range"));
        }
        if self
            .element_id
            .chars()
            .any(|c| c.is_control() || c.is_whitespace())
        {
            return Err(bad("element id must not contain whitespace"));
        }
        if let Some(label) = &self.label {
            if label.chars().any(|c| c.is_control()) {
                return Err(bad("element label must not contain control characters"));
            }
        }
        self.bounds.validate_basic()
    }

    /// The copy that may reach the model: label trimmed and
    /// truncated, empty label dropped.
    fn sanitized(&self) -> Self {
        let label = self.label.as_ref().and_then(|text| {
            let trimmed: String = text.trim().chars().take(MAX_ELEMENT_LABEL_CHARS).collect();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        });
        Self {
            label,
            ..self.clone()
        }
    }
}

/// Deterministic mock element list for a 1280x720 frame, labelled
/// mock wherever it surfaces. It includes a password field so the
/// drop rule is exercised by every consumer of the fixture, not
/// only by tests that remember to add one. Real AT-SPI trees are
/// ThinkPad work; this fixture proves shape and validation only.
pub fn mock_element_fixture() -> Vec<AccessibilityElement> {
    vec![
        AccessibilityElement::new(
            "mock-window",
            ElementRole::Window,
            Some("Mock window"),
            ElementBounds::new(0, 0, 1280, 720),
        ),
        AccessibilityElement::new(
            "mock-save",
            ElementRole::Button,
            Some("Save"),
            ElementBounds::new(100, 100, 120, 40),
        ),
        AccessibilityElement::new(
            "mock-search",
            ElementRole::TextField,
            Some("Search"),
            ElementBounds::new(100, 200, 300, 36),
        ),
        AccessibilityElement::new(
            "mock-password",
            ElementRole::PasswordField,
            Some("Password"),
            ElementBounds::new(100, 300, 300, 36),
        ),
        AccessibilityElement::new(
            "mock-docs",
            ElementRole::Link,
            Some("Docs"),
            ElementBounds::new(100, 400, 80, 24),
        ),
    ]
}

/// Where a grounded target came from. Element ids are the
/// trustworthy path; raw vision coordinates are the fallback and
/// must be labelled as such wherever they are shown, because
/// nothing has verified them against the real interface yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroundingSource {
    ElementId,
    VisionCoordinatesFallback,
}

impl GroundingSource {
    pub fn label(self) -> &'static str {
        match self {
            GroundingSource::ElementId => "accessibility element",
            GroundingSource::VisionCoordinatesFallback => {
                "vision coordinates (fallback, unverified)"
            }
        }
    }
}

/// Whether the model had element ids to reference for this frame,
/// or only the picture. Shown beside the answer so a coordinate
/// answer is never dressed up as an element answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateMode {
    ElementIds,
    VisionOnlyFallback,
}

impl CoordinateMode {
    pub fn label(self) -> &'static str {
        match self {
            CoordinateMode::ElementIds => "accessibility elements available",
            CoordinateMode::VisionOnlyFallback => "vision only (coordinate fallback, unverified)",
        }
    }
}

/// A target the describe step proposed, before validation. The
/// model picks an element id when it can; coordinates are the
/// fallback and are labelled that way after validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProposedTarget {
    Element { element_id: String },
    Coordinates { point: Point },
}

/// A proposed target that survived validation against the exact
/// frame: element ids resolve to the element centre, coordinates
/// are inside the frame and outside every redaction zone. This
/// is grounding information for the approval card, never an
/// execution; injection is S5 ThinkPad work.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundedTarget {
    pub point: Point,
    pub source: GroundingSource,
    pub element_id: Option<String>,
}

impl GroundedTarget {
    pub fn from_element(element: &AccessibilityElement) -> Self {
        Self {
            point: element.bounds.centre(),
            source: GroundingSource::ElementId,
            element_id: Some(element.element_id.clone()),
        }
    }

    pub fn from_vision_coordinates(
        point: Point,
        frame: &CaptureFrameMeta,
    ) -> Result<Self, ObserveError> {
        if point.x < 0
            || point.y < 0
            || point.x >= frame.screenshot_width as i32
            || point.y >= frame.screenshot_height as i32
        {
            return Err(ObserveError::InvalidElement(format!(
                "vision coordinates ({}, {}) lie outside the {}x{} frame",
                point.x, point.y, frame.screenshot_width, frame.screenshot_height
            )));
        }
        if frame.is_redacted(point) {
            return Err(CaptureError::RedactedTarget.into());
        }
        Ok(Self {
            point,
            source: GroundingSource::VisionCoordinatesFallback,
            element_id: None,
        })
    }

    pub fn label(&self) -> &'static str {
        self.source.label()
    }
}

/// Per-step timing, shown honestly beside the answer. Capture is
/// measured by the caller; encode and decode are reported by the
/// backend, and stay `None` when the backend cannot separate
/// them instead of being invented. Mock timings are flagged on
/// the observation, never presented as measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ObservationTimings {
    pub capture_ms: u64,
    pub vision_encode_ms: Option<u64>,
    pub decode_ms: Option<u64>,
    pub decode_tokens: Option<u32>,
    pub total_ms: u64,
}

impl ObservationTimings {
    pub fn decode_tokens_per_second(&self) -> Option<f64> {
        match (self.decode_ms, self.decode_tokens) {
            (Some(ms), Some(tokens)) if ms > 0 => Some(f64::from(tokens) * 1000.0 / ms as f64),
            _ => None,
        }
    }

    fn validate(&self) -> Result<(), ObserveError> {
        let phases = [Some(self.capture_ms), self.vision_encode_ms, self.decode_ms];
        if phases.into_iter().flatten().any(|ms| ms > MAX_TIMING_MS) {
            return Err(ObserveError::InvalidTiming(
                "a timing phase is out of range",
            ));
        }
        if self
            .decode_tokens
            .is_some_and(|tokens| tokens > MAX_DECODE_TOKENS)
        {
            return Err(ObserveError::InvalidTiming(
                "decode token count is out of range",
            ));
        }
        Ok(())
    }
}

/// The caller's measured capture duration. The caller owns the
/// platform capture call and the clock; this crate reads neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ObserveTimingInput {
    pub capture_ms: u64,
}

/// What the describer is asked. Frame metadata, the sanitized
/// element list, and the user's question. No pixels: the GUI
/// hands those to the real backend directly, so they cannot be
/// logged, persisted, or replayed through this type.
#[derive(Debug, Clone, PartialEq)]
pub struct DescribeRequest {
    pub frame: CaptureFrameMeta,
    pub question: Option<String>,
    pub elements: Vec<AccessibilityElement>,
}

/// What the describer answered. Text for the chat surface, an
/// optional proposed target for grounding, and the backend's own
/// phase timings where it can report them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DescribeOutput {
    pub text: String,
    pub proposed_target: Option<ProposedTarget>,
    pub vision_encode_ms: Option<u64>,
    pub decode_ms: Option<u64>,
    pub decode_tokens: Option<u32>,
}

/// The vision boundary. The real implementation lives with the
/// backend and GUI process over the mtmd pair; it reports the
/// installed pair, or `None` when no pair exists, and the session
/// refuses before capturing anything in that case. Implementors
/// must not download a pair, reach the network, or start a
/// session; they describe the frame they are handed.
pub trait VisionDescriber {
    fn name(&self) -> &'static str;
    fn is_mock(&self) -> bool {
        false
    }
    fn pair(&self) -> Option<VisionPairRef>;
    fn describe(&mut self, request: &DescribeRequest) -> Result<DescribeOutput, ControlError>;
}

/// Deterministic describer for tests and VM proof, labelled mock
/// wherever it surfaces. It never claims to have seen the frame:
/// the text says so, and the timings are fixed synthetic values
/// flagged as mock on the observation. It proposes the first
/// enabled non-window element, or the frame centre as labelled
/// vision coordinates when the list is empty, so both grounding
/// paths are exercised without a model.
#[derive(Debug)]
pub struct MockVisionDescriber {
    pair: Option<VisionPairRef>,
    pub calls: u32,
    fail_next: Option<String>,
    propose: Option<ProposedTarget>,
    pub vision_encode_ms: u64,
    pub decode_ms: u64,
    pub decode_tokens: u32,
}

impl MockVisionDescriber {
    pub fn with_pair(pair: VisionPairRef) -> Self {
        Self {
            pair: Some(pair),
            calls: 0,
            fail_next: None,
            propose: None,
            vision_encode_ms: 12,
            decode_ms: 40,
            decode_tokens: 20,
        }
    }

    pub fn without_pair() -> Self {
        Self {
            pair: None,
            calls: 0,
            fail_next: None,
            propose: None,
            vision_encode_ms: 12,
            decode_ms: 40,
            decode_tokens: 20,
        }
    }

    pub fn fail_next(&mut self, message: &str) {
        self.fail_next = Some(message.to_string());
    }

    /// Override the proposed target, for grounding refusal tests.
    pub fn propose_target(&mut self, target: ProposedTarget) {
        self.propose = Some(target);
    }
}

impl VisionDescriber for MockVisionDescriber {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn is_mock(&self) -> bool {
        true
    }

    fn pair(&self) -> Option<VisionPairRef> {
        self.pair.clone()
    }

    fn describe(&mut self, request: &DescribeRequest) -> Result<DescribeOutput, ControlError> {
        self.calls += 1;
        if let Some(message) = self.fail_next.take() {
            return Err(ControlError::Adapter(message));
        }
        let frame = &request.frame;
        let question_chars = request
            .question
            .as_ref()
            .map(|text| text.chars().count())
            .unwrap_or(0);
        let text = format!(
            "[mock vision] Mock describer: no model saw this frame. \
             Frame {}x{}, {} elements listed, {} redacted zones, \
             question {} characters.",
            frame.screenshot_width,
            frame.screenshot_height,
            request.elements.len(),
            frame.redaction_zones.len(),
            question_chars,
        );
        let proposed_target = match &self.propose {
            Some(target) => Some(target.clone()),
            None => match request
                .elements
                .iter()
                .find(|element| element.enabled && element.role != ElementRole::Window)
            {
                Some(element) => Some(ProposedTarget::Element {
                    element_id: element.element_id.clone(),
                }),
                None => Some(ProposedTarget::Coordinates {
                    point: Point::new(
                        (frame.screenshot_width / 2) as i32,
                        (frame.screenshot_height / 2) as i32,
                    ),
                }),
            },
        };
        Ok(DescribeOutput {
            text,
            proposed_target,
            vision_encode_ms: Some(self.vision_encode_ms),
            decode_ms: Some(self.decode_ms),
            decode_tokens: Some(self.decode_tokens),
        })
    }
}

/// Session configuration: the S3 capture config unchanged, plus
/// the pair suggestion for this machine's tier, supplied by the
/// caller from the suggestion table. The suggestion is only ever
/// shown in the refusal text; nothing here downloads it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ObserveConfig {
    pub capture: CaptureConfig,
    pub pair_suggestion: Option<String>,
}

impl ObserveConfig {
    fn validate(&self) -> Result<(), ObserveError> {
        self.capture.validate()?;
        if let Some(suggestion) = &self.pair_suggestion {
            if suggestion.trim().is_empty()
                || suggestion.chars().count() > MAX_ELEMENT_LABEL_CHARS
                || suggestion.chars().any(|c| c.is_control())
            {
                return Err(ObserveError::InvalidPair(
                    "pair suggestion must be a short plain name".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// One completed observe step, for the chat surface. The
/// description and element labels are the answer the user asked
/// for; history keeps only counts, the frame hash, and the
/// retention verdict. A proposed target that failed validation
/// is dropped with `target_refusal` set, so a hallucinated
/// element id costs the target, not the whole answer, and the
/// failure stays visible for the grounding harness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub frame: CaptureFrameMeta,
    pub description: String,
    pub describer_name: String,
    pub describer_is_mock: bool,
    pub pair: VisionPairRef,
    pub elements: Vec<AccessibilityElement>,
    pub dropped_redacted_elements: usize,
    pub dropped_password_elements: usize,
    pub coordinate_mode: CoordinateMode,
    pub proposed_target: Option<GroundedTarget>,
    pub target_refusal: Option<String>,
    pub timings: ObservationTimings,
    pub timings_are_mock: bool,
    pub question_chars: usize,
}

/// One observe session for one account, wrapping the S3 capture
/// session. Starting still needs the explicit user action and
/// platform consent; describing additionally needs an installed
/// vision pair, checked before the frame source is touched, so a
/// screen is never captured for a model that cannot see it.
pub struct ObserveSession {
    capture: CaptureSession,
    pair_suggestion: Option<String>,
    observations: u64,
    history: VecDeque<CaptureHistoryRecord>,
}

impl ObserveSession {
    pub fn new(
        id: impl Into<String>,
        account: impl Into<String>,
        config: ObserveConfig,
    ) -> Result<Self, ObserveError> {
        config.validate()?;
        let capture = CaptureSession::new(id, account, config.capture)?;
        Ok(Self {
            capture,
            pair_suggestion: config.pair_suggestion,
            observations: 0,
            history: VecDeque::new(),
        })
    }

    pub fn id(&self) -> &str {
        self.capture.id()
    }

    pub fn account(&self) -> &str {
        self.capture.account()
    }

    pub fn state(&self) -> CaptureSessionState {
        self.capture.state()
    }

    pub fn frames_captured(&self) -> u64 {
        self.capture.frames_captured()
    }

    pub fn observations(&self) -> u64 {
        self.observations
    }

    pub fn latest_frame(&self) -> Option<&CaptureFrameMeta> {
        self.capture.latest_frame()
    }

    /// Capture and observe history merged in time order. Records
    /// carry no image bytes, no window titles, no element labels,
    /// no question text, and no description text.
    pub fn history(&self) -> Vec<CaptureHistoryRecord> {
        let mut records: Vec<CaptureHistoryRecord> = self.capture.history().cloned().collect();
        records.extend(self.history.iter().cloned());
        records.sort_by_key(|record| record.at_ms);
        records
    }

    pub fn start(
        &mut self,
        origin: CaptureOrigin,
        consent: StartConsent,
        now_ms: u64,
    ) -> Result<(), ObserveError> {
        Ok(self.capture.start(origin, consent, now_ms)?)
    }

    pub fn check_expiry(&mut self, now_ms: u64) -> CaptureSessionState {
        self.capture.check_expiry(now_ms)
    }

    pub fn pause(&mut self, reason: KillReason, now_ms: u64) -> Result<(), ObserveError> {
        Ok(self.capture.pause(reason, now_ms)?)
    }

    pub fn resume(&mut self, user_action: bool, now_ms: u64) -> Result<(), ObserveError> {
        Ok(self.capture.resume(user_action, now_ms)?)
    }

    pub fn kill(&mut self, reason: KillReason, now_ms: u64) {
        self.capture.kill(reason, now_ms);
    }

    pub fn kill_with_source(
        &mut self,
        source: &mut dyn FrameSource,
        reason: KillReason,
        now_ms: u64,
    ) {
        self.capture.kill_with_source(source, reason, now_ms);
    }

    pub fn complete(&mut self, now_ms: u64) -> Result<(), ObserveError> {
        Ok(self.capture.complete(now_ms)?)
    }

    // Same record shape as the capture session, filled in here so
    // no call site can record under the wrong identity. Detail
    // strings are counts and fixed text only.
    fn record(
        &mut self,
        at_ms: u64,
        app_id: Option<String>,
        event: &str,
        detail: String,
        outcome: Outcome,
        frame: Option<&CaptureFrameMeta>,
    ) {
        if self.history.len() >= MAX_HISTORY_RECORDS {
            self.history.pop_front();
        }
        self.history.push_back(CaptureHistoryRecord {
            account: self.capture.account().to_string(),
            session_id: self.capture.id().to_string(),
            at_ms,
            app_id,
            event: event.to_string(),
            detail,
            tier: Some(RiskTier::Observe),
            outcome,
            frame_hash: frame.map(|meta| meta.frame_hash.clone()),
            redaction_zone_count: frame.map(|meta| meta.redaction_zones.len()).unwrap_or(0),
            retention: frame.map(|meta| meta.retention),
        });
    }

    fn no_pair_detail(&self) -> String {
        let suggestion = match &self.pair_suggestion {
            Some(name) => format!(" Suggested pair for this machine: {name}."),
            None => String::new(),
        };
        format!(
            "No vision model pair is installed, so FALCON cannot look at \
             the screen, and a text model cannot see it.{suggestion} \
             Nothing is downloaded automatically. Install a model and \
             its projector pair first, then start again."
        )
    }

    /// Capture one frame and describe it.
    ///
    /// Order matters. Expiry first, then the pair check, the
    /// question, and basic element validation, all before the
    /// frame source is touched: a refused observe captures
    /// nothing and spends no frame budget. Capture itself reuses
    /// the S3 rules (denylisted windows refused, mandatory
    /// redaction zones, retention decided per frame). Elements
    /// are then validated against the captured frame, password
    /// and redacted elements dropped, and only then does the
    /// describer run. A describer failure or malformed output
    /// kills the session, like a malformed frame in S3, because
    /// the backend can no longer be trusted. If the session
    /// expires during the describe, the answer is discarded.
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        source: &mut dyn FrameSource,
        describer: &mut dyn VisionDescriber,
        focus: &FocusContext,
        zones_stream: &[RedactionZone],
        elements: &[AccessibilityElement],
        question: Option<&str>,
        timing: ObserveTimingInput,
        now_ms: u64,
    ) -> Result<Observation, ObserveError> {
        if self.capture.check_expiry(now_ms) != CaptureSessionState::Active {
            self.record(
                now_ms,
                None,
                "observe_refused",
                "observe refused: session is not active".to_string(),
                Outcome::Refused,
                None,
            );
            return Err(ControlError::SessionNotActive.into());
        }
        let pair = match describer.pair() {
            Some(pair) => match pair.validate() {
                Ok(()) => pair,
                Err(error) => {
                    self.record(
                        now_ms,
                        None,
                        "observe_refused",
                        "observe refused: invalid vision pair".to_string(),
                        Outcome::Refused,
                        None,
                    );
                    return Err(error);
                }
            },
            None => {
                self.record(
                    now_ms,
                    None,
                    "observe_refused",
                    "observe refused: no vision pair installed".to_string(),
                    Outcome::Refused,
                    None,
                );
                return Err(ObserveError::NoVisionPair {
                    detail: self.no_pair_detail(),
                });
            }
        };
        let question = validate_question(question)?;
        if timing.capture_ms > MAX_TIMING_MS {
            return Err(ObserveError::InvalidTiming(
                "capture timing is out of range",
            ));
        }
        validate_elements_basic(elements)?;

        let frame = self.capture.capture(source, focus, zones_stream, now_ms)?;
        let (kept, dropped_redacted, dropped_password) = match filter_elements(elements, &frame) {
            Ok(filtered) => filtered,
            Err(error) => {
                self.record(
                    now_ms,
                    frame.app_id.clone(),
                    "observe_refused",
                    "observe refused: element bounds outside the frame".to_string(),
                    Outcome::Refused,
                    Some(&frame),
                );
                return Err(error);
            }
        };

        let request = DescribeRequest {
            frame: frame.clone(),
            question: question.clone(),
            elements: kept.clone(),
        };
        let output = match describer.describe(&request) {
            Ok(output) => output,
            Err(error) => {
                self.record(
                    now_ms,
                    frame.app_id.clone(),
                    "observe_failed",
                    "vision backend failed; session stopped".to_string(),
                    Outcome::Killed,
                    Some(&frame),
                );
                self.capture.kill(KillReason::PlatformError, now_ms);
                return Err(ObserveError::DescriberFailed(error.to_string()));
            }
        };
        let timings = ObservationTimings {
            capture_ms: timing.capture_ms,
            vision_encode_ms: output.vision_encode_ms,
            decode_ms: output.decode_ms,
            decode_tokens: output.decode_tokens,
            total_ms: timing
                .capture_ms
                .saturating_add(output.vision_encode_ms.unwrap_or(0))
                .saturating_add(output.decode_ms.unwrap_or(0)),
        };
        if let Err(error) = validate_output(&output).and_then(|()| timings.validate()) {
            self.record(
                now_ms,
                frame.app_id.clone(),
                "observe_failed",
                "vision backend returned invalid output; session stopped".to_string(),
                Outcome::Killed,
                Some(&frame),
            );
            self.capture.kill(KillReason::PlatformError, now_ms);
            return Err(error);
        }
        if self
            .capture
            .check_expiry(now_ms.saturating_add(timings.total_ms))
            != CaptureSessionState::Active
        {
            self.record(
                now_ms,
                frame.app_id.clone(),
                "observe_refused",
                "observe refused: session expired during describe".to_string(),
                Outcome::Expired,
                Some(&frame),
            );
            return Err(ObserveError::ExpiredDuringDescribe);
        }

        let (proposed_target, target_refusal) = match &output.proposed_target {
            None => (None, None),
            Some(ProposedTarget::Element { element_id }) => {
                match kept
                    .iter()
                    .find(|element| &element.element_id == element_id)
                {
                    Some(element) => (Some(GroundedTarget::from_element(element)), None),
                    None => (
                        None,
                        Some(format!(
                            "proposed element {element_id} is not in the element list"
                        )),
                    ),
                }
            }
            Some(ProposedTarget::Coordinates { point }) => {
                match GroundedTarget::from_vision_coordinates(*point, &frame) {
                    Ok(target) => (Some(target), None),
                    Err(error) => (None, Some(error.to_string())),
                }
            }
        };
        let coordinate_mode = if kept.is_empty() {
            CoordinateMode::VisionOnlyFallback
        } else {
            CoordinateMode::ElementIds
        };
        let question_chars = question
            .as_ref()
            .map(|text| text.chars().count())
            .unwrap_or(0);
        let describer_is_mock = describer.is_mock();
        self.observations += 1;
        self.record(
            now_ms,
            frame.app_id.clone(),
            "observe",
            format!(
                "described {}x{} frame with {} describer ({}), {} elements, \
                 {} redacted zones, question {} characters, answer {} characters",
                frame.screenshot_width,
                frame.screenshot_height,
                describer.name(),
                if describer_is_mock { "mock" } else { "real" },
                kept.len(),
                frame.redaction_zones.len(),
                question_chars,
                output.text.chars().count(),
            ),
            Outcome::Observed,
            Some(&frame),
        );
        Ok(Observation {
            frame,
            description: output.text,
            describer_name: describer.name().to_string(),
            describer_is_mock,
            pair,
            elements: kept,
            dropped_redacted_elements: dropped_redacted,
            dropped_password_elements: dropped_password,
            coordinate_mode,
            proposed_target,
            target_refusal,
            timings,
            timings_are_mock: describer_is_mock,
            question_chars,
        })
    }
}

fn validate_question(question: Option<&str>) -> Result<Option<String>, ObserveError> {
    let Some(text) = question else {
        return Ok(None);
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_QUESTION_CHARS {
        return Err(ObserveError::InvalidQuestion(
            "question is longer than 500 characters",
        ));
    }
    if trimmed
        .chars()
        .any(|c| c.is_control() && c != '\n' && c != '\t')
    {
        return Err(ObserveError::InvalidQuestion(
            "question must not contain control characters",
        ));
    }
    Ok(Some(trimmed.to_string()))
}

fn validate_elements_basic(elements: &[AccessibilityElement]) -> Result<(), ObserveError> {
    if elements.len() > MAX_ELEMENTS {
        return Err(ObserveError::InvalidElement(format!(
            "element list is capped at {MAX_ELEMENTS}"
        )));
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(elements.len());
    for element in elements {
        element.validate_basic()?;
        if !seen.insert(element.element_id.as_str()) {
            return Err(ObserveError::InvalidElement(format!(
                "duplicate element id {}",
                element.element_id
            )));
        }
    }
    Ok(())
}

/// Validate every element against the captured frame, then drop
/// password fields and anything touching a redaction zone. The
/// dropped counts are reported so the UI can say elements were
/// withheld, without naming them.
fn filter_elements(
    elements: &[AccessibilityElement],
    frame: &CaptureFrameMeta,
) -> Result<(Vec<AccessibilityElement>, usize, usize), ObserveError> {
    let mut kept = Vec::with_capacity(elements.len());
    let mut dropped_redacted = 0;
    let mut dropped_password = 0;
    for element in elements {
        element.bounds.validate_within(frame)?;
        if element.role == ElementRole::PasswordField {
            dropped_password += 1;
            continue;
        }
        if frame
            .redaction_zones
            .iter()
            .any(|zone| element.bounds.intersects_zone(zone))
        {
            dropped_redacted += 1;
            continue;
        }
        kept.push(element.sanitized());
    }
    Ok((kept, dropped_redacted, dropped_password))
}

fn validate_output(output: &DescribeOutput) -> Result<(), ObserveError> {
    if output.text.trim().is_empty() {
        return Err(ObserveError::InvalidDescription("description is empty"));
    }
    if output.text.chars().count() > MAX_DESCRIPTION_CHARS {
        return Err(ObserveError::InvalidDescription(
            "description is longer than 4000 characters",
        ));
    }
    Ok(())
}
