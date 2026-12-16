//! Capture-only session groundwork (v0.0.8 point S3, VM-safe half).
//!
//! This module is the deterministic core a real capture session will
//! sit on. It owns the session state machine, expiry, pause and
//! kill, frame metadata with redaction zones, the screenshot
//! retention policy, refusal paths for denylisted windows, history
//! records, and approval binding for a possible future action. It
//! makes no OS calls: no portal, no PipeWire, no screenshot, no
//! input injection, and it holds no image bytes at any point. A
//! frame here is dimensions, a hash, an app id if known, and the
//! zones that must be redacted before the frame reaches a model.
//!
//! The real Wayland capture path (portal ScreenCast, PipeWire
//! frame pulling, KWin consent dialog, redaction applied to actual
//! pixels, the Stop banner) is ThinkPad work for the v0.1.0
//! control headline and is not claimed here. The GUI layer will
//! implement [`FrameSource`] over that path; tests use
//! [`MockFrameSource`]. Nothing here is reachable from the API
//! server, and no model request can start a session: the origin
//! must be an explicit user action plus the platform consent
//! dialog, the same rule the S1 policy core already enforces.
//!
//! Time and entropy are passed in by the caller, as everywhere in
//! this crate. Timestamps are milliseconds from the caller's clock.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::{
    APPROVAL_TTL_MS, Action, ControlError, Decision, FocusContext, KillReason, MAX_COORDINATE,
    MAX_HISTORY_RECORDS, MAX_PENDING_APPROVALS, MIN_TOKEN_ENTROPY_BYTES, Outcome, Point,
    PolicyConfig, Refusal, RiskTier, Rotation, Session, SessionBudgets, SessionState, StartConsent,
    StreamGeometry, Target, check_frame_hash, constant_time_eq, evaluate, evaluate_capture, hex,
    normalize_app_id, token_hash,
};

/// Longest screenshot edge handed to a model by default. The stream
/// is downscaled to this; smaller is allowed per hardware tier,
/// larger is not, so a settings bug cannot quietly widen what
/// leaves the capture path.
pub const DEFAULT_MAX_LONGEST_EDGE: u32 = 1280;
pub const MIN_LONGEST_EDGE: u32 = 320;
/// Most redaction zones one frame may carry. A frame needing more
/// than this is a frame that should not be captured at all.
pub const MAX_REDACTION_ZONES: usize = 32;
/// Ceilings for the opt-in encrypted-thumbnail retention policy.
/// Retention itself is GUI storage work; these bounds are the
/// policy it must obey if it is ever built.
pub const MAX_RETAINED_THUMBNAILS: u32 = 20;
pub const MAX_THUMBNAIL_AGE_MS: u64 = 24 * 60 * 60 * 1000;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CaptureError {
    #[error(transparent)]
    Control(#[from] ControlError),
    #[error("capture refused: {0}")]
    Refused(String),
    #[error("a capture session can only be started by an explicit user action")]
    NotUserStarted,
    #[error("invalid capture session transition: {0}")]
    InvalidTransition(&'static str),
    #[error("frame is missing a required redaction zone: {0}")]
    MissingRedaction(&'static str),
    #[error("no frame has been captured in this session yet")]
    NoFrame,
    #[error("approval was bound to an older frame; capture again and approve again")]
    StaleFrame,
    #[error("target lies inside a redacted zone")]
    RedactedTarget,
    #[error("invalid capture configuration: {0}")]
    InvalidConfig(String),
}

impl CaptureError {
    fn refused(reason: &Refusal) -> Self {
        // The refusal text is for the approval card and the user,
        // not for history. History stores a fixed string instead,
        // because a denylist hit can carry a window title.
        CaptureError::Refused(reason.message())
    }
}

/// Who asked for this session. Only `UserExplicit` may start one.
/// The other variants exist so a caller wiring a model tool call, an
/// API route, or a schedule into this core gets a refusal in code,
/// not a convention in a comment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureOrigin {
    UserExplicit,
    ModelRequest,
    ApiRequest,
    Scheduled,
}

/// What happens to a screenshot after the model has seen it.
///
/// The default is `None`: no screenshot is stored, only the frame
/// hash in history. `HashOnly` is the same storage with the choice
/// made explicitly. `EncryptedThumbnail` is policy groundwork for
/// an opt-in the GUI may offer later; this crate stores nothing
/// either way, it only decides and counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RetentionPolicy {
    #[default]
    None,
    HashOnly,
    EncryptedThumbnail {
        max_frames: u32,
        max_age_ms: u64,
    },
}

/// The retention verdict for one frame, recorded in its metadata
/// and history entry so the GUI cannot silently keep more.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetentionDecision {
    /// Discard the pixels once the model path is done with them.
    DiscardAfterUse,
    /// Keep only the frame hash, in history.
    KeepHashOnly,
    /// The GUI may keep an encrypted thumbnail within the caps.
    KeepEncryptedThumbnail,
}

/// Session configuration, held backend-side by the GUI. Defaults
/// are the strict ones: default budgets, no allowlist, no auto
/// tier, no retention, 1280 longest edge.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureConfig {
    pub budgets: SessionBudgets,
    pub policy: PolicyConfig,
    pub retention: RetentionPolicy,
    /// Retention past `None` needs the user's explicit opt-in,
    /// recorded by the GUI. A config that asks for retention
    /// without it is refused, not quietly honoured.
    pub retention_user_opt_in: bool,
    pub max_longest_edge: u32,
    pub rotation: Rotation,
    /// Display scale factor, for coordinate mapping reuse.
    pub scale: f64,
    pub offset_x: i32,
    pub offset_y: i32,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            budgets: SessionBudgets::default(),
            policy: PolicyConfig::default(),
            retention: RetentionPolicy::None,
            retention_user_opt_in: false,
            max_longest_edge: DEFAULT_MAX_LONGEST_EDGE,
            rotation: Rotation::None,
            scale: 1.0,
            offset_x: 0,
            offset_y: 0,
        }
    }
}

impl CaptureConfig {
    pub fn validate(&self) -> Result<(), CaptureError> {
        self.budgets.validate()?;
        if !(MIN_LONGEST_EDGE..=DEFAULT_MAX_LONGEST_EDGE).contains(&self.max_longest_edge) {
            return Err(CaptureError::InvalidConfig(
                "longest edge must be between 320 and 1280".to_string(),
            ));
        }
        if !self.scale.is_finite() || !(0.25..=4.0).contains(&self.scale) {
            return Err(CaptureError::InvalidConfig(
                "scale must be between 0.25 and 4.0".to_string(),
            ));
        }
        match self.retention {
            RetentionPolicy::None => Ok(()),
            RetentionPolicy::HashOnly => {
                if self.retention_user_opt_in {
                    Ok(())
                } else {
                    Err(CaptureError::InvalidConfig(
                        "retention needs an explicit user opt-in".to_string(),
                    ))
                }
            }
            RetentionPolicy::EncryptedThumbnail {
                max_frames,
                max_age_ms,
            } => {
                if !self.retention_user_opt_in {
                    return Err(CaptureError::InvalidConfig(
                        "retention needs an explicit user opt-in".to_string(),
                    ));
                }
                if max_frames == 0 || max_frames > MAX_RETAINED_THUMBNAILS {
                    return Err(CaptureError::InvalidConfig(
                        "retained thumbnails are capped at 20".to_string(),
                    ));
                }
                if max_age_ms == 0 || max_age_ms > MAX_THUMBNAIL_AGE_MS {
                    return Err(CaptureError::InvalidConfig(
                        "thumbnail age is capped at 24 hours".to_string(),
                    ));
                }
                Ok(())
            }
        }
    }

    fn retention_decision(&self, already_retained: u32) -> RetentionDecision {
        match self.retention {
            RetentionPolicy::None => RetentionDecision::DiscardAfterUse,
            RetentionPolicy::HashOnly => RetentionDecision::KeepHashOnly,
            RetentionPolicy::EncryptedThumbnail { max_frames, .. } => {
                if already_retained < max_frames {
                    RetentionDecision::KeepEncryptedThumbnail
                } else {
                    // Cap reached: fall back to hash only, never
                    // to keeping more than the user opted into.
                    RetentionDecision::KeepHashOnly
                }
            }
        }
    }
}

/// Why a region of the frame must be blacked out before the frame
/// reaches a model or any thumbnail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedactionReason {
    /// The FALCON window itself: the model must not read its own
    /// approval cards, history, or vault UI.
    FalconWindow,
    Vault,
    PasswordField,
    DenylistedWindow,
    Notification,
    UserMarked,
}

/// A rectangle to redact. Callers supply zones in stream pixels
/// (what the compositor reported); frame metadata stores them in
/// screenshot pixels (what the model saw), converted through the
/// same [`StreamGeometry`] mapping actions use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionZone {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub reason: RedactionReason,
}

impl RedactionZone {
    pub fn new(x: u32, y: u32, width: u32, height: u32, reason: RedactionReason) -> Self {
        Self {
            x,
            y,
            width,
            height,
            reason,
        }
    }

    fn validate_basic(&self) -> Result<(), CaptureError> {
        if self.width == 0 || self.height == 0 {
            return Err(CaptureError::InvalidConfig(
                "redaction zone must have non-zero size".to_string(),
            ));
        }
        Ok(())
    }

    pub fn contains(&self, point: Point) -> bool {
        point.x >= self.x as i32
            && point.y >= self.y as i32
            && (point.x as i64) < i64::from(self.x) + i64::from(self.width)
            && (point.y as i64) < i64::from(self.y) + i64::from(self.height)
    }
}

/// Screenshot dimensions for a stream: downscale so the longest
/// edge is at most `max_longest_edge`, never upscale, keep aspect.
pub fn downscale_dimensions(
    stream_width: u32,
    stream_height: u32,
    max_longest_edge: u32,
) -> (u32, u32) {
    let longest = stream_width.max(stream_height);
    if longest <= max_longest_edge || longest == 0 {
        return (stream_width, stream_height);
    }
    let factor = f64::from(max_longest_edge) / f64::from(longest);
    let width = (f64::from(stream_width) * factor).round().max(1.0) as u32;
    let height = (f64::from(stream_height) * factor).round().max(1.0) as u32;
    (width, height)
}

/// What a frame source reports about one frame. Dimensions and a
/// hash of the pixels the GUI holds; the pixels themselves never
/// enter this crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFrame {
    pub stream_width: u32,
    pub stream_height: u32,
    pub frame_hash: String,
}

/// What the session asks the source for. Single frames on demand;
/// there is no video mode and no persisted grant to ask about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRequest {
    pub sequence: u64,
    pub max_longest_edge: u32,
}

/// The capture boundary. The real implementation lives in the GUI
/// process over the Wayland portal and PipeWire, and is ThinkPad
/// work; it must apply the redaction zones to the pixels before
/// the frame reaches a model, and close the portal session on
/// `close`. This crate decides whether a frame may be taken and
/// what may be kept; it never takes one itself.
pub trait FrameSource {
    fn name(&self) -> &'static str;
    fn next_frame(&mut self, request: &FrameRequest) -> Result<SourceFrame, ControlError>;
    /// Close the underlying platform session. Idempotent.
    fn close(&mut self);
}

/// Deterministic frame source for tests and VM proof, labelled
/// mock wherever it surfaces. It invents frame hashes from a
/// counter, or replays queued descriptors, and can fail once on
/// demand so error paths are testable without a compositor.
#[derive(Debug)]
pub struct MockFrameSource {
    pub stream_width: u32,
    pub stream_height: u32,
    pub requests: u32,
    pub closed: bool,
    queued: VecDeque<SourceFrame>,
    generated: u64,
    fail_next: Option<String>,
}

impl MockFrameSource {
    pub fn new(stream_width: u32, stream_height: u32) -> Self {
        Self {
            stream_width,
            stream_height,
            requests: 0,
            closed: false,
            queued: VecDeque::new(),
            generated: 0,
            fail_next: None,
        }
    }

    pub fn queue(&mut self, frame: SourceFrame) {
        self.queued.push_back(frame);
    }

    pub fn fail_next(&mut self, message: &str) {
        self.fail_next = Some(message.to_string());
    }
}

impl FrameSource for MockFrameSource {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn next_frame(&mut self, request: &FrameRequest) -> Result<SourceFrame, ControlError> {
        if self.closed {
            return Err(ControlError::Adapter(
                "mock frame source is closed".to_string(),
            ));
        }
        self.requests += 1;
        if let Some(message) = self.fail_next.take() {
            return Err(ControlError::Adapter(message));
        }
        if let Some(frame) = self.queued.pop_front() {
            return Ok(frame);
        }
        self.generated += 1;
        let mut hasher = Sha256::new();
        hasher.update(b"falcon-control/mock-capture-frame/v1\0");
        hasher.update(request.sequence.to_le_bytes());
        hasher.update(self.generated.to_le_bytes());
        hasher.update(self.stream_width.to_le_bytes());
        hasher.update(self.stream_height.to_le_bytes());
        Ok(SourceFrame {
            stream_width: self.stream_width,
            stream_height: self.stream_height,
            frame_hash: hex(&hasher.finalize()),
        })
    }

    fn close(&mut self) {
        self.closed = true;
    }
}

/// Metadata for one captured frame. No image bytes, no window
/// title, no typed text: dimensions, hash, app id if known,
/// redaction zones in screenshot pixels, and the retention
/// verdict. This is the most a frame may become outside the GUI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureFrameMeta {
    pub sequence: u64,
    pub captured_at_ms: u64,
    pub stream_width: u32,
    pub stream_height: u32,
    pub screenshot_width: u32,
    pub screenshot_height: u32,
    pub frame_hash: String,
    pub app_id: Option<String>,
    pub redaction_zones: Vec<RedactionZone>,
    pub retention: RetentionDecision,
    pub geometry: StreamGeometry,
}

impl CaptureFrameMeta {
    pub fn is_redacted(&self, screenshot_point: Point) -> bool {
        self.redaction_zones
            .iter()
            .any(|zone| zone.contains(screenshot_point))
    }

    /// Screenshot point to stream pixels, reusing the S1 mapping.
    /// Points inside a redaction zone are refused: a future action
    /// must never target what the model was not allowed to see.
    pub fn screenshot_to_stream(&self, point: Point) -> Result<Point, CaptureError> {
        if self.is_redacted(point) {
            return Err(CaptureError::RedactedTarget);
        }
        Ok(self.geometry.screenshot_to_stream(point)?)
    }

    pub fn screenshot_to_display(&self, point: Point) -> Result<Point, CaptureError> {
        if self.is_redacted(point) {
            return Err(CaptureError::RedactedTarget);
        }
        Ok(self.geometry.screenshot_to_display(point)?)
    }
}

/// Capture session lifecycle. Idle is the pre-consent state: a
/// session object may exist, but it can capture nothing until an
/// explicit user start. Killed, expired, and completed are
/// terminal; a new session needs new consent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CaptureSessionState {
    Idle,
    Active,
    Paused { reason: KillReason },
    Killed { reason: KillReason },
    Expired { reason: KillReason },
    Completed,
}

impl CaptureSessionState {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            CaptureSessionState::Killed { .. }
                | CaptureSessionState::Expired { .. }
                | CaptureSessionState::Completed
        )
    }
}

/// One history entry for a capture session. Like the S1 history
/// shape, it carries no screenshot, no window title, and no typed
/// text; an action is reduced to its redacted form before it gets
/// here, and a frame to its hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureHistoryRecord {
    pub account: String,
    pub session_id: String,
    pub at_ms: u64,
    pub app_id: Option<String>,
    /// started, paused, resumed, killed, expired, completed,
    /// capture, capture_refused, approval_issued,
    /// approval_consumed, approval_refused.
    pub event: String,
    pub detail: String,
    pub tier: Option<RiskTier>,
    pub outcome: Outcome,
    pub frame_hash: Option<String>,
    pub redaction_zone_count: usize,
    pub retention: Option<RetentionDecision>,
}

/// A future action whose approval token was consumed against the
/// exact frame the user saw. This is proof of approval binding,
/// not an executable: capture-only sessions execute nothing, and
/// injection is v0.1.0 ThinkPad work behind its own approval card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundFutureAction {
    pub action_kind: &'static str,
    pub action_hash: String,
    pub frame_hash: String,
    pub frame_sequence: u64,
    pub tier: RiskTier,
}

struct PendingCaptureApproval {
    action_hash: String,
    account: String,
    session_id: String,
    frame_hash: String,
    frame_sequence: u64,
    tier: RiskTier,
    expires_at_ms: u64,
}

/// One capture-only session for one account.
///
/// Wraps the S1 [`Session`] for budgets and expiry (idle 2 minutes,
/// hard cap 15 minutes by default, configurable down only) and
/// adds capture rules on top: user-started only, denylisted
/// windows refused before the source is touched, mandatory
/// redaction zones for the FALCON window and password fields,
/// retention decided per frame, approvals bound to the latest
/// frame, and a bounded history with no image bytes. No `Debug`
/// derive: pending approval bindings should not end up in a log.
pub struct CaptureSession {
    id: String,
    account: String,
    config: CaptureConfig,
    state: CaptureSessionState,
    session: Option<Session>,
    sequence: u64,
    latest_frame: Option<CaptureFrameMeta>,
    retained_thumbnails: u32,
    approvals: HashMap<String, PendingCaptureApproval>,
    approvals_issued: u64,
    history: VecDeque<CaptureHistoryRecord>,
}

impl CaptureSession {
    pub fn new(
        id: impl Into<String>,
        account: impl Into<String>,
        config: CaptureConfig,
    ) -> Result<Self, CaptureError> {
        config.validate()?;
        let id = id.into();
        let account = account.into();
        if id.trim().is_empty() || account.trim().is_empty() {
            return Err(CaptureError::InvalidConfig(
                "session id and account must be non-empty".to_string(),
            ));
        }
        Ok(Self {
            id,
            account,
            config,
            state: CaptureSessionState::Idle,
            session: None,
            sequence: 0,
            latest_frame: None,
            retained_thumbnails: 0,
            approvals: HashMap::new(),
            approvals_issued: 0,
            history: VecDeque::new(),
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn account(&self) -> &str {
        &self.account
    }

    pub fn state(&self) -> CaptureSessionState {
        self.state
    }

    pub fn frames_captured(&self) -> u64 {
        self.sequence
    }

    pub fn retained_thumbnails(&self) -> u32 {
        self.retained_thumbnails
    }

    pub fn latest_frame(&self) -> Option<&CaptureFrameMeta> {
        self.latest_frame.as_ref()
    }

    pub fn history(&self) -> impl Iterator<Item = &CaptureHistoryRecord> {
        self.history.iter()
    }

    pub fn pending_approvals(&self) -> usize {
        self.approvals.len()
    }

    // Internal helper mirroring the history record shape; the
    // account and session id are filled in here so no call site
    // can record an entry under the wrong identity.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        at_ms: u64,
        app_id: Option<String>,
        event: &str,
        detail: String,
        tier: Option<RiskTier>,
        outcome: Outcome,
        frame_hash: Option<String>,
        redaction_zone_count: usize,
        retention: Option<RetentionDecision>,
    ) {
        if self.history.len() >= MAX_HISTORY_RECORDS {
            self.history.pop_front();
        }
        self.history.push_back(CaptureHistoryRecord {
            account: self.account.clone(),
            session_id: self.id.clone(),
            at_ms,
            app_id,
            event: event.to_string(),
            detail,
            tier,
            outcome,
            frame_hash,
            redaction_zone_count,
            retention,
        });
    }

    /// Start the session. The origin must be an explicit user
    /// action and the consent must carry both the user action and
    /// the platform dialog grant, with no vault secret revealed.
    /// A refused start leaves the session idle, so the user can
    /// retry after fixing the cause; nothing was captured.
    pub fn start(
        &mut self,
        origin: CaptureOrigin,
        consent: StartConsent,
        now_ms: u64,
    ) -> Result<(), CaptureError> {
        if self.state != CaptureSessionState::Idle {
            return Err(CaptureError::InvalidTransition("session already started"));
        }
        if origin != CaptureOrigin::UserExplicit {
            return Err(CaptureError::NotUserStarted);
        }
        let session = Session::start(
            self.id.clone(),
            self.account.clone(),
            self.config.budgets,
            consent,
            now_ms,
        )?;
        self.session = Some(session);
        self.state = CaptureSessionState::Active;
        self.record(
            now_ms,
            None,
            "started",
            "capture session started by the user".to_string(),
            Some(RiskTier::Observe),
            Outcome::Observed,
            None,
            0,
            None,
        );
        Ok(())
    }

    // Mirror the wrapped session state after any operation that
    // may have expired or budget-killed it, revoking approvals and
    // dropping the latest frame on the way into a terminal state.
    fn sync_state(&mut self, now_ms: u64) {
        let Some(session) = &self.session else {
            return;
        };
        let next = match session.state() {
            SessionState::Active => CaptureSessionState::Active,
            SessionState::Paused { reason } => CaptureSessionState::Paused { reason },
            SessionState::Killed { reason } => CaptureSessionState::Killed { reason },
            SessionState::Expired { reason } => CaptureSessionState::Expired { reason },
            SessionState::Completed => CaptureSessionState::Completed,
        };
        if next == self.state {
            return;
        }
        let was_terminal = self.state.is_terminal();
        self.state = next;
        if next.is_terminal() && !was_terminal {
            self.approvals.clear();
            self.latest_frame = None;
            let (event, outcome, detail) = match next {
                CaptureSessionState::Expired { reason } => {
                    ("expired", Outcome::Expired, reason.message().to_string())
                }
                CaptureSessionState::Killed { reason } => {
                    ("killed", Outcome::Killed, reason.message().to_string())
                }
                _ => (
                    "completed",
                    Outcome::Completed,
                    "capture session completed".to_string(),
                ),
            };
            self.record(
                now_ms,
                None,
                event,
                detail,
                Some(RiskTier::Observe),
                outcome,
                None,
                0,
                None,
            );
        }
    }

    /// Apply idle and wall-clock expiry and return the state. The
    /// GUI calls this on its banner timer; capture and approval
    /// paths call it themselves before doing anything.
    pub fn check_expiry(&mut self, now_ms: u64) -> CaptureSessionState {
        if let Some(session) = &mut self.session {
            session.check(now_ms);
        }
        self.sync_state(now_ms);
        self.state
    }

    fn require_active(&mut self, now_ms: u64) -> Result<(), CaptureError> {
        if self.check_expiry(now_ms) != CaptureSessionState::Active {
            return Err(ControlError::SessionNotActive.into());
        }
        Ok(())
    }

    /// Pause without killing: physical user input, or the user
    /// pressing pause. Pending approvals are revoked and the
    /// latest frame dropped, because the screen may change while
    /// paused and an approval must never outlive the frame it was
    /// granted against.
    pub fn pause(&mut self, reason: KillReason, now_ms: u64) -> Result<(), CaptureError> {
        self.require_active(now_ms)?;
        if let Some(session) = &mut self.session {
            session.pause(reason);
        }
        self.approvals.clear();
        self.latest_frame = None;
        self.sync_state(now_ms);
        self.record(
            now_ms,
            None,
            "paused",
            reason.message().to_string(),
            Some(RiskTier::Observe),
            Outcome::AskedUser,
            None,
            0,
            None,
        );
        Ok(())
    }

    /// Resume a paused session. Resuming is a user action too; a
    /// model cannot unpause its own session. The wall clock kept
    /// running while paused, so expiry still applies.
    pub fn resume(&mut self, user_action: bool, now_ms: u64) -> Result<(), CaptureError> {
        if !user_action {
            return Err(CaptureError::NotUserStarted);
        }
        if !matches!(self.state, CaptureSessionState::Paused { .. }) {
            return Err(CaptureError::InvalidTransition("session is not paused"));
        }
        let result = match &mut self.session {
            Some(session) => session.resume(now_ms),
            None => Err(ControlError::SessionNotActive),
        };
        self.sync_state(now_ms);
        result?;
        self.record(
            now_ms,
            None,
            "resumed",
            "capture session resumed by the user".to_string(),
            Some(RiskTier::Observe),
            Outcome::Observed,
            None,
            0,
            None,
        );
        Ok(())
    }

    /// Kill the session: the Stop pill, the shortcut, vault
    /// unlock, platform error. Idempotent and valid from every
    /// state including idle, so a Stop pressed before start still
    /// wins. Approvals are revoked; the caller closes the frame
    /// source, or uses [`CaptureSession::kill_with_source`].
    pub fn kill(&mut self, reason: KillReason, now_ms: u64) {
        if self.state.is_terminal() {
            return;
        }
        match &mut self.session {
            Some(session) => {
                session.kill(reason);
                self.sync_state(now_ms);
            }
            None => {
                self.state = CaptureSessionState::Killed { reason };
                self.approvals.clear();
                self.latest_frame = None;
                self.record(
                    now_ms,
                    None,
                    "killed",
                    reason.message().to_string(),
                    Some(RiskTier::Observe),
                    Outcome::Killed,
                    None,
                    0,
                    None,
                );
            }
        }
    }

    pub fn kill_with_source(
        &mut self,
        source: &mut dyn FrameSource,
        reason: KillReason,
        now_ms: u64,
    ) {
        self.kill(reason, now_ms);
        source.close();
    }

    /// The user ended the session cleanly. Terminal, like kill,
    /// but recorded as completion rather than a stop.
    pub fn complete(&mut self, now_ms: u64) -> Result<(), CaptureError> {
        if self.state.is_terminal() || self.state == CaptureSessionState::Idle {
            return Err(CaptureError::InvalidTransition(
                "only a started session can complete",
            ));
        }
        if let Some(session) = &mut self.session {
            session.complete();
        }
        self.sync_state(now_ms);
        Ok(())
    }

    /// Capture one frame through `source`.
    ///
    /// Order matters. Expiry first, then the focus refusal rules
    /// (vault secret revealed, hard denylist), then mandatory
    /// redaction zones, and only then is the frame budget spent
    /// and the source touched: a refused capture never reaches
    /// the platform. Zones are supplied in stream pixels and
    /// stored in screenshot pixels. A source error or malformed
    /// frame metadata kills the session, because redaction and
    /// geometry can no longer be trusted.
    pub fn capture(
        &mut self,
        source: &mut dyn FrameSource,
        focus: &FocusContext,
        zones_stream: &[RedactionZone],
        now_ms: u64,
    ) -> Result<CaptureFrameMeta, CaptureError> {
        self.require_active(now_ms)?;

        if let Decision::Refused { reason } = evaluate_capture(focus) {
            // Denylist hits may carry a window title; history gets
            // a fixed detail and no app id for those.
            let (detail, app_id) = match &reason {
                Refusal::HardDenylist(_) => {
                    ("capture refused: denylisted window".to_string(), None)
                }
                Refusal::VaultSecretRevealed => (
                    "capture refused: vault secret revealed".to_string(),
                    focus.app_id.as_deref().map(normalize_app_id),
                ),
                other => (
                    format!("capture refused: {}", other.message()),
                    focus.app_id.as_deref().map(normalize_app_id),
                ),
            };
            self.record(
                now_ms,
                app_id,
                "capture_refused",
                detail,
                Some(RiskTier::Observe),
                Outcome::Refused,
                None,
                0,
                None,
            );
            return Err(CaptureError::refused(&reason));
        }
        let missing = if focus.is_falcon_window
            && !zones_stream
                .iter()
                .any(|z| z.reason == RedactionReason::FalconWindow)
        {
            Some("the FALCON window region must be redacted")
        } else if focus.element_is_password
            && !zones_stream
                .iter()
                .any(|z| z.reason == RedactionReason::PasswordField)
        {
            Some("the password field must be redacted")
        } else {
            None
        };
        if let Some(what) = missing {
            self.record(
                now_ms,
                focus.app_id.as_deref().map(normalize_app_id),
                "capture_refused",
                format!("capture refused: {what}"),
                Some(RiskTier::Observe),
                Outcome::Refused,
                None,
                zones_stream.len(),
                None,
            );
            return Err(CaptureError::MissingRedaction(what));
        }
        if zones_stream.len() > MAX_REDACTION_ZONES {
            return Err(CaptureError::InvalidConfig(
                "too many redaction zones for one frame".to_string(),
            ));
        }
        for zone in zones_stream {
            zone.validate_basic()?;
        }

        // Spend the frame before pulling it: a crash mid-capture
        // still spent the budget, same as steps in the S1 core.
        let reserve = match &mut self.session {
            Some(session) => session.reserve_frame(now_ms),
            None => Err(ControlError::SessionNotActive),
        };
        if let Err(error) = reserve {
            self.sync_state(now_ms);
            return Err(error.into());
        }

        let request = FrameRequest {
            sequence: self.sequence + 1,
            max_longest_edge: self.config.max_longest_edge,
        };
        let frame = match source.next_frame(&request) {
            Ok(frame) => frame,
            Err(error) => {
                self.kill(KillReason::PlatformError, now_ms);
                return Err(error.into());
            }
        };
        match self.build_frame_meta(frame, focus, zones_stream, now_ms) {
            Ok(meta) => {
                self.sequence = meta.sequence;
                if meta.retention == RetentionDecision::KeepEncryptedThumbnail {
                    self.retained_thumbnails += 1;
                }
                self.record(
                    now_ms,
                    meta.app_id.clone(),
                    "capture",
                    format!(
                        "capture {}x{} frame, {} redaction zones",
                        meta.screenshot_width,
                        meta.screenshot_height,
                        meta.redaction_zones.len()
                    ),
                    Some(RiskTier::Observe),
                    Outcome::Observed,
                    Some(meta.frame_hash.clone()),
                    meta.redaction_zones.len(),
                    Some(meta.retention),
                );
                self.latest_frame = Some(meta.clone());
                Ok(meta)
            }
            Err(error) => {
                self.kill(KillReason::PlatformError, now_ms);
                Err(error)
            }
        }
    }

    fn build_frame_meta(
        &self,
        frame: SourceFrame,
        focus: &FocusContext,
        zones_stream: &[RedactionZone],
        now_ms: u64,
    ) -> Result<CaptureFrameMeta, CaptureError> {
        if frame.stream_width == 0
            || frame.stream_height == 0
            || frame.stream_width > MAX_COORDINATE as u32
            || frame.stream_height > MAX_COORDINATE as u32
        {
            return Err(ControlError::InvalidGeometry(
                "stream dimensions are out of range".to_string(),
            )
            .into());
        }
        check_frame_hash(&frame.frame_hash)?;
        let (screenshot_width, screenshot_height) = downscale_dimensions(
            frame.stream_width,
            frame.stream_height,
            self.config.max_longest_edge,
        );
        let mut geometry = StreamGeometry::new(
            screenshot_width,
            screenshot_height,
            frame.stream_width,
            frame.stream_height,
        )?;
        geometry.rotation = self.config.rotation;
        geometry.scale = self.config.scale;
        geometry.offset_x = self.config.offset_x;
        geometry.offset_y = self.config.offset_y;
        geometry.validate()?;

        let mut zones = Vec::with_capacity(zones_stream.len());
        for zone in zones_stream {
            let right = u64::from(zone.x) + u64::from(zone.width);
            let bottom = u64::from(zone.y) + u64::from(zone.height);
            if right > u64::from(frame.stream_width) || bottom > u64::from(frame.stream_height) {
                return Err(ControlError::InvalidGeometry(
                    "redaction zone lies outside the stream".to_string(),
                )
                .into());
            }
            let top_left =
                geometry.stream_to_screenshot(Point::new(zone.x as i32, zone.y as i32))?;
            let bottom_right = geometry
                .stream_to_screenshot(Point::new((right - 1) as i32, (bottom - 1) as i32))?;
            zones.push(RedactionZone {
                x: top_left.x.max(0) as u32,
                y: top_left.y.max(0) as u32,
                width: (bottom_right.x - top_left.x + 1).max(1) as u32,
                height: (bottom_right.y - top_left.y + 1).max(1) as u32,
                reason: zone.reason,
            });
        }

        Ok(CaptureFrameMeta {
            sequence: self.sequence + 1,
            captured_at_ms: now_ms,
            stream_width: frame.stream_width,
            stream_height: frame.stream_height,
            screenshot_width,
            screenshot_height,
            frame_hash: frame.frame_hash,
            app_id: focus.app_id.as_deref().map(normalize_app_id),
            redaction_zones: zones,
            retention: self.config.retention_decision(self.retained_thumbnails),
            geometry,
        })
    }

    /// Issue a one-time approval token for a possible future
    /// action, bound to the exact action, this account and
    /// session, and the latest captured frame. The user approves
    /// against the frame they were shown; if a newer frame
    /// arrives, the token is stale and consumption refuses.
    ///
    /// Policy runs first: a refused action (denylist, FALCON
    /// window, vault, password field, unlisted app) gets no token
    /// and no approval card, and a target inside a redaction zone
    /// is refused outright. Capture-only sessions never execute
    /// the action; this only proves the binding v0.1.0 will need.
    pub fn issue_approval(
        &mut self,
        action: &Action,
        focus: &FocusContext,
        now_ms: u64,
        entropy: &[u8],
    ) -> Result<String, CaptureError> {
        self.require_active(now_ms)?;
        let frame = self.latest_frame.clone().ok_or(CaptureError::NoFrame)?;
        let tier = match evaluate(action, focus, &self.config.policy) {
            Decision::Allowed { tier } | Decision::NeedsApproval { tier } => tier,
            Decision::Refused { reason } => {
                let detail = match &reason {
                    Refusal::HardDenylist(_) => "approval refused: denylisted window".to_string(),
                    _ => format!("approval refused for {}", action.redacted()),
                };
                self.record(
                    now_ms,
                    None,
                    "approval_refused",
                    detail,
                    None,
                    Outcome::Refused,
                    Some(frame.frame_hash.clone()),
                    frame.redaction_zones.len(),
                    None,
                );
                return Err(CaptureError::refused(&reason));
            }
        };
        if let Action::Move { target }
        | Action::Click { target, .. }
        | Action::DoubleClick { target, .. }
        | Action::Scroll { target, .. } = action
        {
            if let Target::Point(point) = target {
                if frame.is_redacted(*point) {
                    return Err(CaptureError::RedactedTarget);
                }
                frame.geometry.screenshot_to_stream(*point)?;
            }
        }
        if entropy.len() < MIN_TOKEN_ENTROPY_BYTES {
            return Err(ControlError::WeakEntropy.into());
        }
        self.approvals
            .retain(|_, approval| approval.expires_at_ms > now_ms);
        if self.approvals.len() >= MAX_PENDING_APPROVALS {
            return Err(ControlError::TooManyApprovals.into());
        }
        self.approvals_issued += 1;
        let action_hash = action.hash();
        let mut hasher = Sha256::new();
        hasher.update(b"falcon-control/capture-approval/v1\0");
        hasher.update(entropy);
        hasher.update(self.approvals_issued.to_le_bytes());
        hasher.update(action_hash.as_bytes());
        hasher.update(self.account.as_bytes());
        hasher.update(self.id.as_bytes());
        hasher.update(frame.frame_hash.as_bytes());
        hasher.update(frame.sequence.to_le_bytes());
        let token = format!("fca_{}", hex(&hasher.finalize()));
        self.approvals.insert(
            token_hash(&token),
            PendingCaptureApproval {
                action_hash,
                account: self.account.clone(),
                session_id: self.id.clone(),
                frame_hash: frame.frame_hash.clone(),
                frame_sequence: frame.sequence,
                tier,
                expires_at_ms: now_ms.saturating_add(APPROVAL_TTL_MS),
            },
        );
        self.record(
            now_ms,
            frame.app_id.clone(),
            "approval_issued",
            action.redacted(),
            Some(tier),
            Outcome::Observed,
            Some(frame.frame_hash),
            frame.redaction_zones.len(),
            None,
        );
        Ok(token)
    }

    /// Spend an approval token. Single use even on a mismatch, so
    /// a token cannot be probed against other actions or frames.
    /// Pausing does not spend tokens; it revokes them. The result
    /// is proof of binding only, never an execution.
    pub fn consume_approval(
        &mut self,
        token: &str,
        action: &Action,
        now_ms: u64,
    ) -> Result<BoundFutureAction, CaptureError> {
        self.require_active(now_ms)?;
        let approval = self
            .approvals
            .remove(&token_hash(token))
            .ok_or(ControlError::ApprovalMissing)?;
        if approval.expires_at_ms <= now_ms {
            return Err(ControlError::ApprovalExpired.into());
        }
        if approval.account != self.account {
            return Err(ControlError::ApprovalWrongAccount.into());
        }
        if approval.session_id != self.id {
            return Err(ControlError::ApprovalWrongSession.into());
        }
        if !constant_time_eq(approval.action_hash.as_bytes(), action.hash().as_bytes()) {
            return Err(ControlError::ApprovalWrongAction.into());
        }
        let frame = self.latest_frame.as_ref().ok_or(CaptureError::StaleFrame)?;
        if frame.frame_hash != approval.frame_hash || frame.sequence != approval.frame_sequence {
            return Err(CaptureError::StaleFrame);
        }
        let bound = BoundFutureAction {
            action_kind: action.kind(),
            action_hash: approval.action_hash,
            frame_hash: approval.frame_hash,
            frame_sequence: approval.frame_sequence,
            tier: approval.tier,
        };
        self.record(
            now_ms,
            frame.app_id.clone(),
            "approval_consumed",
            action.redacted(),
            Some(bound.tier),
            Outcome::Observed,
            Some(bound.frame_hash.clone()),
            frame.redaction_zones.len(),
            None,
        );
        Ok(bound)
    }

    /// Revoke every pending approval without ending the session,
    /// for example when the approval card is dismissed.
    pub fn revoke_approvals(&mut self) {
        self.approvals.clear();
    }
}
