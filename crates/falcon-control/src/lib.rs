//! Screen and mouse control policy core (v0.0.7 point S1, with the
//! capture-only session groundwork of v0.0.8 point S3 in
//! [`capture`] and the vision observe groundwork of v0.0.9 point
//! S4 in [`observe`]).
//!
//! This crate is the pure-logic layer of the control feature planned
//! for v0.1.0. It knows what an action is, how risky it is, whether
//! the focused app may be acted on, how one-time approval tokens are
//! issued and consumed, how a session budget and kill switch behave,
//! how screenshot coordinates map onto a capture stream and a global
//! display, and what a history record may contain. It makes no OS
//! calls: no capture, no input injection, no clock reads, no random
//! number generation. Time and entropy are passed in by the caller,
//! which keeps every rule here unit-testable with a mock adapter.
//!
//! The platform adapters (Wayland portal, X11, Windows, macOS) live
//! in the GUI process, beside the account session and the approval
//! UI, and implement [`ControlAdapter`]. The agent loop that asks a
//! model for one action at a time also lives there. This crate only
//! decides; it never acts.
//!
//! Hard rule: control is never exposed through the API server. No
//! /v1 route, no API key scope, chat keys and admin keys alike get
//! nothing. Nothing in this crate may be wired into falcon-api.
//!
//! Approval model, mirroring terminal control in the GUI: starting a
//! session needs an explicit user action plus the platform consent
//! dialog, a model request alone can never start one. Low-risk
//! actions need step-by-step approval by default, with an opt-in
//! auto tier held backend-side per account and session. High-risk
//! actions always need a manual one-time token bound to the exact
//! action hash, the account, and the session, with a short expiry.
//! Honest limit, same as terminal control: a manual token trusts the
//! frontend to have shown the approval card and seen the click. What
//! the token buys is that execution on its own does nothing, a token
//! cannot be replayed or swapped onto another action, account, or
//! session, and auto-approval cannot be switched on from page state
//! alone.

pub mod capture;
pub mod observe;

use std::collections::{BTreeSet, HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

// Longest text one type action may carry. Typing is the highest-risk
// action, so it stays short enough to show in full on the approval
// card. There is no clipboard paste path: paste bypasses
// per-character visibility and can carry secrets.
pub const MAX_TYPE_CHARS: usize = 512;
// Longest wait one action may ask for. Longer pauses belong to the
// session idle timeout, not to a model proposal.
pub const MAX_WAIT_MS: u64 = 10_000;
// Largest scroll delta per axis in one action, in wheel notches.
pub const MAX_SCROLL_NOTCHES: i32 = 100;
// Screenshot coordinates above this are nonsense for any real frame
// and are refused before they reach coordinate mapping.
pub const MAX_COORDINATE: i32 = 16_384;
pub const MAX_ELEMENT_ID_CHARS: usize = 128;
pub const MAX_QUESTION_CHARS: usize = 500;
pub const MAX_SUMMARY_CHARS: usize = 500;

// Approval tokens live this long at most and work exactly once. The
// caller may ask for less, never more.
pub const APPROVAL_TTL_MS: u64 = 60_000;
pub const MAX_PENDING_APPROVALS: usize = 64;
// Minimum entropy the caller must supply for a token. The GUI layer
// reads it from the OS; this crate never does.
pub const MIN_TOKEN_ENTROPY_BYTES: usize = 16;

// Session budget defaults and ceilings. Budgets are configurable
// down from the defaults, never up past the ceilings.
pub const DEFAULT_MAX_STEPS: u32 = 30;
pub const MAX_STEPS_CEILING: u32 = 100;
pub const DEFAULT_MAX_FRAMES: u32 = 64;
pub const MAX_FRAMES_CEILING: u32 = 200;
pub const DEFAULT_IDLE_TIMEOUT_MS: u64 = 2 * 60 * 1000;
pub const IDLE_TIMEOUT_CEILING_MS: u64 = 2 * 60 * 1000;
pub const DEFAULT_WALL_CLOCK_MS: u64 = 15 * 60 * 1000;
pub const WALL_CLOCK_CEILING_MS: u64 = 15 * 60 * 1000;
// Two steps in a row with no visible change stop the loop and ask
// the user instead of letting the model repeat itself.
pub const MAX_UNCHANGED_STEPS: u32 = 2;

// History kept per account in memory. The GUI persists records; the
// cap here bounds what a session can grow.
pub const MAX_HISTORY_RECORDS: usize = 1000;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ControlError {
    #[error("invalid action: {0}")]
    InvalidAction(String),
    #[error("coordinate ({x}, {y}) is outside the {width}x{height} frame")]
    OutOfBounds {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    #[error("invalid stream geometry: {0}")]
    InvalidGeometry(String),
    #[error("invalid session budget: {0}")]
    InvalidBudget(String),
    #[error("a control session needs an explicit user action and the platform consent dialog")]
    SessionNotConsented,
    #[error("close the revealed vault secret before starting a control session")]
    VaultSecretRevealed,
    #[error("approval token missing, used, or expired; approve the action again")]
    ApprovalMissing,
    #[error("approval expired; approve the action again")]
    ApprovalExpired,
    #[error("approval was issued to a different account")]
    ApprovalWrongAccount,
    #[error("approval was issued for a different session")]
    ApprovalWrongSession,
    #[error("approval does not match this action")]
    ApprovalWrongAction,
    #[error("too many pending approvals, act on one or wait for one to expire")]
    TooManyApprovals,
    #[error("approval lifetime must be between 1 and {APPROVAL_TTL_MS} ms")]
    InvalidApprovalTtl,
    #[error("token entropy must be at least {MIN_TOKEN_ENTROPY_BYTES} bytes from the OS")]
    WeakEntropy,
    #[error("session is not active")]
    SessionNotActive,
    #[error("session budget exhausted: {0}")]
    BudgetExhausted(&'static str),
    #[error("frame hash must be 64 lowercase hex characters")]
    InvalidFrameHash,
    #[error("adapter error: {0}")]
    Adapter(String),
}

// ---------------------------------------------------------------------
// Action schema
// ---------------------------------------------------------------------

/// A point in screenshot space: the downscaled image the model saw.
/// Mapping to stream and display space is [`StreamGeometry`]'s job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    pub fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// Where an action lands. When the platform offers an accessibility
/// tree, the model picks an element id and the adapter resolves its
/// bounds; raw coordinates are the vision-only fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Target {
    Point(Point),
    Element {
        #[serde(rename = "element_id")]
        element_id: String,
    },
}

impl Target {
    fn validate(&self) -> Result<(), ControlError> {
        match self {
            Target::Point(p) => {
                if !(0..=MAX_COORDINATE).contains(&p.x) || !(0..=MAX_COORDINATE).contains(&p.y) {
                    return Err(invalid("target coordinates are out of range"));
                }
                Ok(())
            }
            Target::Element { element_id } => {
                let len = element_id.chars().count();
                if len == 0 || len > MAX_ELEMENT_ID_CHARS {
                    return Err(invalid("element id length is out of range"));
                }
                if element_id
                    .chars()
                    .any(|c| c.is_control() || c.is_whitespace())
                {
                    return Err(invalid("element id must not contain whitespace"));
                }
                Ok(())
            }
        }
    }

    fn describe(&self) -> String {
        match self {
            Target::Point(p) => format!("at ({}, {})", p.x, p.y),
            Target::Element { element_id } => format!("on element {element_id}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

impl MouseButton {
    fn name(self) -> &'static str {
        match self {
            MouseButton::Left => "left",
            MouseButton::Right => "right",
            MouseButton::Middle => "middle",
        }
    }
}

/// One proposed step. The set is closed: anything outside it is
/// refused at parse time, the same way hallucinated tool names are
/// dropped in the inference layer. One action per step, always.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Action {
    Move {
        target: Target,
    },
    Click {
        target: Target,
        #[serde(default)]
        button: MouseButton,
    },
    DoubleClick {
        target: Target,
        #[serde(default)]
        button: MouseButton,
    },
    Scroll {
        target: Target,
        dx: i32,
        dy: i32,
    },
    Type {
        text: String,
    },
    Key {
        keys: Vec<String>,
    },
    Wait {
        millis: u64,
    },
    Done {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
    },
    AskUser {
        question: String,
    },
}

fn invalid(message: &str) -> ControlError {
    ControlError::InvalidAction(message.to_string())
}

impl Action {
    /// Short stable name, for history records and logs.
    pub fn kind(&self) -> &'static str {
        match self {
            Action::Move { .. } => "move",
            Action::Click { .. } => "click",
            Action::DoubleClick { .. } => "double_click",
            Action::Scroll { .. } => "scroll",
            Action::Type { .. } => "type",
            Action::Key { .. } => "key",
            Action::Wait { .. } => "wait",
            Action::Done { .. } => "done",
            Action::AskUser { .. } => "ask_user",
        }
    }

    /// True when the action injects input into another app. Wait,
    /// done, and ask_user never touch the desktop.
    pub fn injects_input(&self) -> bool {
        !matches!(
            self,
            Action::Wait { .. } | Action::Done { .. } | Action::AskUser { .. }
        )
    }

    /// Structural limits only. Whether the action may run here and
    /// now is [`evaluate`]'s decision.
    pub fn validate(&self) -> Result<(), ControlError> {
        match self {
            Action::Move { target }
            | Action::Click { target, .. }
            | Action::DoubleClick { target, .. } => target.validate(),
            Action::Scroll { target, dx, dy } => {
                target.validate()?;
                if *dx == 0 && *dy == 0 {
                    return Err(invalid("scroll needs a non-zero delta"));
                }
                if !(-MAX_SCROLL_NOTCHES..=MAX_SCROLL_NOTCHES).contains(&dx)
                    || !(-MAX_SCROLL_NOTCHES..=MAX_SCROLL_NOTCHES).contains(&dy)
                {
                    return Err(invalid("scroll delta is too large for one step"));
                }
                Ok(())
            }
            Action::Type { text } => {
                let len = text.chars().count();
                if len == 0 || len > MAX_TYPE_CHARS {
                    return Err(invalid("typed text length is out of range"));
                }
                // Newline and tab are real keystrokes the approval
                // card can show; other control characters are not
                // typeable text and usually mean a smuggled escape.
                if text
                    .chars()
                    .any(|c| c.is_control() && c != '\n' && c != '\t')
                {
                    return Err(invalid("typed text contains control characters"));
                }
                Ok(())
            }
            Action::Key { keys } => validate_chord(keys).map(|_| ()),
            Action::Wait { millis } => {
                if *millis > MAX_WAIT_MS {
                    return Err(invalid("wait is too long for one step"));
                }
                Ok(())
            }
            Action::Done { summary } => match summary {
                Some(text) if text.chars().count() > MAX_SUMMARY_CHARS => {
                    Err(invalid("done summary is too long"))
                }
                _ => Ok(()),
            },
            Action::AskUser { question } => {
                let len = question.chars().count();
                if len == 0 || len > MAX_QUESTION_CHARS {
                    return Err(invalid("question length is out of range"));
                }
                Ok(())
            }
        }
    }

    /// Plain words for the approval card. For typing this includes
    /// the exact text, because the user approves what will be typed.
    /// Never write this string to history; use [`Action::redacted`].
    pub fn describe_for_approval(&self) -> String {
        match self {
            Action::Move { target } => format!("Move the pointer {}", target.describe()),
            Action::Click { target, button } => {
                format!("{}-click {}", button.name(), target.describe())
            }
            Action::DoubleClick { target, button } => {
                format!("Double {}-click {}", button.name(), target.describe())
            }
            Action::Scroll { target, dx, dy } => {
                format!("Scroll by ({dx}, {dy}) {}", target.describe())
            }
            Action::Type { text } => format!("Type this text: {text:?}"),
            Action::Key { keys } => format!("Press {}", normalize_chord(keys).join("+")),
            Action::Wait { millis } => format!("Wait {millis} ms"),
            Action::Done { summary } => match summary {
                Some(text) => format!("Finish the task: {text}"),
                None => "Finish the task".to_string(),
            },
            Action::AskUser { question } => format!("Ask the user: {question}"),
        }
    }

    /// The history-safe form: what happened, without typed text, the
    /// question, or the summary. Lengths stand in for content.
    pub fn redacted(&self) -> String {
        match self {
            Action::Type { text } => {
                format!("type {} characters", text.chars().count())
            }
            Action::AskUser { question } => {
                format!("ask_user ({} characters)", question.chars().count())
            }
            Action::Done { summary } => match summary {
                Some(text) => format!("done ({} characters)", text.chars().count()),
                None => "done".to_string(),
            },
            other => other.describe_for_approval().to_lowercase(),
        }
    }

    /// Hash of the canonical form, the value approval tokens bind
    /// to. Any change to the action, however small, changes it.
    pub fn hash(&self) -> String {
        let canonical = serde_json::to_string(self).unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(b"falcon-control/action/v1\0");
        hasher.update(canonical.as_bytes());
        hex(&hasher.finalize())
    }
}

/// Parse one model-proposed action from JSON. Unknown action names
/// and unknown fields are refused, so a hallucinated field cannot
/// ride along into execution. The result is validated before it is
/// returned.
pub fn parse_action(json: &str) -> Result<Action, ControlError> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| invalid(&format!("not valid JSON: {e}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| invalid("action must be a JSON object"))?;
    let name = object
        .get("action")
        .and_then(|v| v.as_str())
        .ok_or_else(|| invalid("action name is missing"))?;
    let allowed: &[&str] = match name {
        "move" => &["action", "target"],
        "click" | "double_click" => &["action", "target", "button"],
        "scroll" => &["action", "target", "dx", "dy"],
        "type" => &["action", "text"],
        "key" => &["action", "keys"],
        "wait" => &["action", "millis"],
        "done" => &["action", "summary"],
        "ask_user" => &["action", "question"],
        other => return Err(invalid(&format!("unknown action {other:?}"))),
    };
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid(&format!("unknown field {key:?} for {name}")));
        }
    }
    let action: Action = serde_json::from_value(value)
        .map_err(|e| invalid(&format!("action does not match the schema: {e}")))?;
    action.validate()?;
    Ok(action)
}

// Key chords come from a short allowlist. Anything else is refused
// in policy, not left to the model: no super-key combos, no
// ctrl+alt+delete class chords, no terminal-opening shortcuts, no
// paste chord (paste is a clipboard path around the type rules).
const ALLOWED_SINGLE_KEYS: &[&str] = &[
    "enter",
    "escape",
    "tab",
    "space",
    "backspace",
    "delete",
    "home",
    "end",
    "page_up",
    "page_down",
    "up",
    "down",
    "left",
    "right",
];
const ALLOWED_CTRL_KEYS: &[&str] = &["a", "c", "x", "z", "y", "s", "f"];
const ALLOWED_SHIFT_KEYS: &[&str] = &["tab"];

/// Lowercased, trimmed, de-duplicated chord with modifiers first in
/// a fixed order, so "C+ctrl" and "ctrl+c" are the same chord.
pub fn normalize_chord(keys: &[String]) -> Vec<String> {
    let mut modifiers: Vec<String> = Vec::new();
    let mut rest: Vec<String> = Vec::new();
    for key in keys {
        let key = key.trim().to_lowercase().replace(['-', ' '], "_");
        let key = match key.as_str() {
            "control" => "ctrl".to_string(),
            "esc" => "escape".to_string(),
            "return" => "enter".to_string(),
            "pgup" => "page_up".to_string(),
            "pgdn" | "pgdown" => "page_down".to_string(),
            _ => key,
        };
        if key.is_empty() {
            continue;
        }
        let bucket = if matches!(key.as_str(), "ctrl" | "alt" | "shift" | "super" | "meta") {
            &mut modifiers
        } else {
            &mut rest
        };
        if !bucket.contains(&key) {
            bucket.push(key);
        }
    }
    let order = ["ctrl", "alt", "shift", "super", "meta"];
    modifiers.sort_by_key(|m| order.iter().position(|o| o == m).unwrap_or(order.len()));
    modifiers.extend(rest);
    modifiers
}

/// The normalized chord when it is on the allowlist, an error
/// otherwise. Every allowed chord is still high risk and needs a
/// manual approval token; the allowlist only bounds what can be
/// asked for at all.
pub fn validate_chord(keys: &[String]) -> Result<Vec<String>, ControlError> {
    let chord = normalize_chord(keys);
    let parts: Vec<&str> = chord.iter().map(|s| s.as_str()).collect();
    let allowed = match parts.as_slice() {
        [single] => ALLOWED_SINGLE_KEYS.contains(single),
        ["ctrl", key] => ALLOWED_CTRL_KEYS.contains(key),
        ["shift", key] => ALLOWED_SHIFT_KEYS.contains(key),
        _ => false,
    };
    if allowed {
        Ok(chord)
    } else {
        Err(invalid(&format!(
            "key chord {} is not on the allowlist",
            chord.join("+")
        )))
    }
}

/// True for chords that submit or confirm: enter on its own. These
/// are named in the approval card as submit actions.
pub fn chord_submits(keys: &[String]) -> bool {
    normalize_chord(keys) == ["enter"]
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------
// Risk tiers, allowlist, hard denylist
// ---------------------------------------------------------------------

/// How much consent an action needs inside an approved session.
///
/// Observe is capture only. Low is move, scroll, and a left click in
/// an allowlisted app. High is everything that types, presses keys,
/// submits, double-clicks, right-clicks, acts outside the allowlist
/// when that is permitted at all, or cannot be classified. None is
/// wait, done, and ask_user: no input reaches the desktop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskTier {
    None,
    Observe,
    Low,
    High,
}

/// What the platform layer knows about the surface an action would
/// land on. Every field may be missing: focus detection on Wayland
/// is limited, and where the compositor does not tell us, the policy
/// treats the surface as unclassified rather than guessing. The UI
/// must say the guarantee is weaker in that case; this crate never
/// claims enforcement the caller cannot prove.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusContext {
    /// App id or desktop-file name of the focused surface, if known.
    pub app_id: Option<String>,
    /// Window title, if known. Used for denylist matching and shown
    /// on the approval card; never trusted as proof of identity.
    pub window_title: Option<String>,
    /// Accessibility role of the target element, if a tree is present.
    pub element_role: Option<String>,
    /// The accessibility tree marks the target as a password field.
    pub element_is_password: bool,
    /// The FALCON window itself is the target. The model must never
    /// click its own Stop button or approve its own actions.
    pub is_falcon_window: bool,
    /// A vault secret is currently revealed on screen.
    pub vault_secret_revealed: bool,
}

/// Per-account policy choices, held backend-side by the GUI. The
/// defaults are the strict ones: nothing allowlisted, no auto tier,
/// no acting outside the allowlist.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyConfig {
    /// Apps the user allowlisted for this session, normalized.
    pub allowlisted_apps: BTreeSet<String>,
    /// When false, input outside the allowlist is refused. When
    /// true, it is high risk and always needs a manual token. The
    /// hard denylist refuses either way.
    pub allow_unlisted_with_manual: bool,
    /// Opt-in auto-approval for low-risk actions, per account and
    /// session. High risk is never auto-approved.
    pub auto_low_risk: bool,
}

impl PolicyConfig {
    pub fn with_allowlist<'a>(apps: impl IntoIterator<Item = &'a str>) -> Self {
        Self {
            allowlisted_apps: apps.into_iter().map(normalize_app_id).collect(),
            ..Self::default()
        }
    }

    fn is_allowlisted(&self, app_id: &str) -> bool {
        self.allowlisted_apps.contains(&normalize_app_id(app_id))
    }
}

/// Lowercase, trimmed, with a trailing .desktop removed, so
/// "org.kde.Dolphin.desktop" and "org.kde.dolphin" compare equal.
pub fn normalize_app_id(app_id: &str) -> String {
    let lowered = app_id.trim().to_lowercase();
    lowered
        .strip_suffix(".desktop")
        .unwrap_or(&lowered)
        .to_string()
}

// Apps control must never act in, whatever the allowlist says:
// password managers, system authentication prompts, keyrings. The
// match is on normalized app id and window title, token based, so
// "bitwarden-desktop" and a window titled "Bitwarden" both hit,
// while an unrelated app that merely contains the letters does not.
const DENYLISTED_TOKENS: &[&str] = &[
    "1password",
    "bitwarden",
    "keepass",
    "keepassxc",
    "lastpass",
    "dashlane",
    "nordpass",
    "protonpass",
    "seahorse",
    "kwallet",
    "gnome-keyring",
    "polkit",
    "pinentry",
    "gcr-prompter",
    "authenticator",
];

const DENYLISTED_TITLE_PHRASES: &[&str] = &[
    "authentication required",
    "enter your password",
    "unlock your keyring",
    "password manager",
    "falcon vault",
];

fn tokens_of(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '-')
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .collect()
}

/// Why an action was refused outright, in words the GUI can show.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    /// The action itself is malformed or over a structural limit.
    Invalid(String),
    /// Password manager, auth dialog, keyring, or similar.
    HardDenylist(String),
    /// The target is the FALCON window.
    FalconWindow,
    /// A vault secret is revealed on screen.
    VaultSecretRevealed,
    /// Typing or key input aimed at a password field.
    PasswordField,
    /// The focused app is not on the session allowlist.
    NotAllowlisted(String),
    /// The focused app is unknown and unlisted apps are refused.
    UnknownFocus,
}

impl Refusal {
    pub fn message(&self) -> String {
        match self {
            Refusal::Invalid(why) => format!("That action is not valid: {why}"),
            Refusal::HardDenylist(what) => {
                format!("Control never acts in {what}. Do this step yourself.")
            }
            Refusal::FalconWindow => "Control never acts in the FALCON window itself.".to_string(),
            Refusal::VaultSecretRevealed => {
                "A vault secret is revealed. Hide it before control continues.".to_string()
            }
            Refusal::PasswordField => {
                "Control never types into a password field. Type it yourself.".to_string()
            }
            Refusal::NotAllowlisted(app) => {
                format!("{app} is not on the allowlist for this session.")
            }
            Refusal::UnknownFocus => {
                "The focused app could not be identified, so control will not act.".to_string()
            }
        }
    }
}

/// The policy verdict for one proposed action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum Decision {
    /// May run now: no-input actions, capture inside an approved
    /// session, and low-risk actions under the auto opt-in.
    Allowed { tier: RiskTier },
    /// Needs a one-time approval token from the user first.
    NeedsApproval { tier: RiskTier },
    /// Must not run. No approval card can override a refusal.
    Refused { reason: Refusal },
}

impl Decision {
    pub fn tier(&self) -> Option<RiskTier> {
        match self {
            Decision::Allowed { tier } | Decision::NeedsApproval { tier } => Some(*tier),
            Decision::Refused { .. } => None,
        }
    }
}

fn denylist_hit(focus: &FocusContext) -> Option<String> {
    for text in [&focus.app_id, &focus.window_title].into_iter().flatten() {
        let tokens = tokens_of(text);
        for token in &tokens {
            // A token hits when it equals a denylisted name or
            // carries it as a hyphenated part, like
            // "bitwarden-desktop". Plain substring matches inside a
            // longer word do not hit.
            let hit = DENYLISTED_TOKENS
                .iter()
                .any(|denied| token == denied || token.split('-').any(|part| part == *denied));
            if hit {
                return Some(text.clone());
            }
        }
        let lowered = text.to_lowercase();
        if DENYLISTED_TITLE_PHRASES
            .iter()
            .any(|phrase| lowered.contains(phrase))
        {
            return Some(text.clone());
        }
    }
    None
}

/// Classify and judge one action against the focused surface.
///
/// Order matters: structural validity first, then the hard denylist
/// and the FALCON-window and vault rules, then the password-field
/// rule, then the allowlist, then the tier. A refusal at any step
/// is final; the approval card is never shown for a refused action.
pub fn evaluate(action: &Action, focus: &FocusContext, policy: &PolicyConfig) -> Decision {
    if let Err(error) = action.validate() {
        return Decision::Refused {
            reason: Refusal::Invalid(error.to_string()),
        };
    }
    if !action.injects_input() {
        return Decision::Allowed {
            tier: RiskTier::None,
        };
    }
    if focus.is_falcon_window {
        return Decision::Refused {
            reason: Refusal::FalconWindow,
        };
    }
    if focus.vault_secret_revealed {
        return Decision::Refused {
            reason: Refusal::VaultSecretRevealed,
        };
    }
    if let Some(what) = denylist_hit(focus) {
        return Decision::Refused {
            reason: Refusal::HardDenylist(what),
        };
    }
    if focus.element_is_password {
        // Escape and tab only move focus away, so they stay
        // available; anything that could enter or submit a secret
        // is refused in policy, not left to the model.
        let leaving = matches!(action, Action::Key { keys }
            if matches!(normalize_chord(keys).as_slice(), [k] if k == "escape" || k == "tab"));
        if !leaving && matches!(action, Action::Type { .. } | Action::Key { .. }) {
            return Decision::Refused {
                reason: Refusal::PasswordField,
            };
        }
    }

    // Where the action lands decides the base tier. Outside the
    // allowlist is refused by default, or high risk when the user
    // opted into manual approval for unlisted apps.
    let in_allowlisted_app = match &focus.app_id {
        Some(app_id) if policy.is_allowlisted(app_id) => true,
        Some(app_id) => {
            if !policy.allow_unlisted_with_manual {
                return Decision::Refused {
                    reason: Refusal::NotAllowlisted(app_id.clone()),
                };
            }
            false
        }
        None => {
            if !policy.allow_unlisted_with_manual {
                return Decision::Refused {
                    reason: Refusal::UnknownFocus,
                };
            }
            false
        }
    };

    let tier = match action {
        Action::Move { .. } | Action::Scroll { .. } if in_allowlisted_app => RiskTier::Low,
        Action::Click {
            button: MouseButton::Left,
            ..
        } if in_allowlisted_app => RiskTier::Low,
        // Double-clicks open things, right and middle clicks open
        // menus and paste on some platforms, typing and keys are
        // always manual, and anything outside the allowlist or
        // unclassified is high risk.
        _ => RiskTier::High,
    };

    if tier == RiskTier::Low && policy.auto_low_risk {
        Decision::Allowed { tier }
    } else {
        Decision::NeedsApproval { tier }
    }
}

/// Capture inside an approved session is observe tier and needs no
/// per-frame token, but it is still refused while a vault secret is
/// revealed or a hard-denylisted window is focused: a password
/// manager or auth dialog is never captured, whatever the
/// allowlist says. Every capture is logged by the caller. The
/// FALCON window region must be redacted before the frame reaches
/// a model; the capture session core in [`capture`] enforces that
/// a redaction zone is present, and applying it to real pixels is
/// platform work in the GUI layer.
pub fn evaluate_capture(focus: &FocusContext) -> Decision {
    if focus.vault_secret_revealed {
        return Decision::Refused {
            reason: Refusal::VaultSecretRevealed,
        };
    }
    if let Some(what) = denylist_hit(focus) {
        return Decision::Refused {
            reason: Refusal::HardDenylist(what),
        };
    }
    Decision::Allowed {
        tier: RiskTier::Observe,
    }
}

// ---------------------------------------------------------------------
// One-time approval tokens
// ---------------------------------------------------------------------

struct Approval {
    action_hash: String,
    account: String,
    session_id: String,
    expires_at_ms: u64,
}

/// Pending approval tokens, held backend-side by the GUI.
///
/// A token is issued only after the user approves the card for a
/// high-risk action, or, for low-risk actions, after the user
/// approves the card or while the auto opt-in is on for this
/// account and session. That choice is the caller's; this store
/// enforces the binding. Tokens are stored as hashes, so a memory
/// dump of the store does not hand out usable tokens.
#[derive(Default)]
pub struct ApprovalStore {
    pending: HashMap<String, Approval>,
    issued: u64,
}

impl ApprovalStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Issue a token for exactly this action, account, and session.
    ///
    /// `entropy` must come from the OS random source in the GUI
    /// layer; this crate reads no OS state. The issue counter is
    /// mixed in so two tokens for the same action never collide,
    /// even if the caller repeats entropy by mistake. That mixing
    /// does not rescue weak entropy, which is why short input is
    /// refused outright.
    pub fn issue(
        &mut self,
        action: &Action,
        account: &str,
        session_id: &str,
        now_ms: u64,
        entropy: &[u8],
    ) -> Result<String, ControlError> {
        self.issue_with_ttl(
            action,
            account,
            session_id,
            now_ms,
            APPROVAL_TTL_MS,
            entropy,
        )
    }

    pub fn issue_with_ttl(
        &mut self,
        action: &Action,
        account: &str,
        session_id: &str,
        now_ms: u64,
        ttl_ms: u64,
        entropy: &[u8],
    ) -> Result<String, ControlError> {
        action.validate()?;
        if ttl_ms == 0 || ttl_ms > APPROVAL_TTL_MS {
            return Err(ControlError::InvalidApprovalTtl);
        }
        if entropy.len() < MIN_TOKEN_ENTROPY_BYTES {
            return Err(ControlError::WeakEntropy);
        }
        self.pending.retain(|_, a| a.expires_at_ms > now_ms);
        if self.pending.len() >= MAX_PENDING_APPROVALS {
            return Err(ControlError::TooManyApprovals);
        }
        self.issued += 1;
        let action_hash = action.hash();
        let mut hasher = Sha256::new();
        hasher.update(b"falcon-control/approval/v1\0");
        hasher.update(entropy);
        hasher.update(self.issued.to_le_bytes());
        hasher.update(action_hash.as_bytes());
        hasher.update(account.as_bytes());
        hasher.update(session_id.as_bytes());
        let token = format!("fca_{}", hex(&hasher.finalize()));
        self.pending.insert(
            token_hash(&token),
            Approval {
                action_hash,
                account: account.to_string(),
                session_id: session_id.to_string(),
                expires_at_ms: now_ms.saturating_add(ttl_ms),
            },
        );
        Ok(token)
    }

    /// Spend a token. Single use even on a mismatch: the entry is
    /// removed before any check, so a token cannot be probed
    /// against other actions, accounts, or sessions.
    pub fn consume(
        &mut self,
        token: &str,
        action: &Action,
        account: &str,
        session_id: &str,
        now_ms: u64,
    ) -> Result<(), ControlError> {
        let approval = self
            .pending
            .remove(&token_hash(token))
            .ok_or(ControlError::ApprovalMissing)?;
        if approval.expires_at_ms <= now_ms {
            return Err(ControlError::ApprovalExpired);
        }
        if approval.account != account {
            return Err(ControlError::ApprovalWrongAccount);
        }
        if approval.session_id != session_id {
            return Err(ControlError::ApprovalWrongSession);
        }
        if !constant_time_eq(approval.action_hash.as_bytes(), action.hash().as_bytes()) {
            return Err(ControlError::ApprovalWrongAction);
        }
        Ok(())
    }

    /// Drop every token for a session. The kill switch calls this so
    /// an approval granted a second before Stop cannot run after it.
    pub fn revoke_session(&mut self, session_id: &str) {
        self.pending.retain(|_, a| a.session_id != session_id);
    }

    pub fn revoke_account(&mut self, account: &str) {
        self.pending.retain(|_, a| a.account != account);
    }
}

fn token_hash(token: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"falcon-control/token/v1\0");
    hasher.update(token.as_bytes());
    hex(&hasher.finalize())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------
// Session budgets and kill switch
// ---------------------------------------------------------------------

/// Per-task limits, enforced in code by the loop. Defaults: 30
/// steps, 64 frames, 2 minutes idle, 15 minutes wall clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionBudgets {
    pub max_steps: u32,
    pub max_frames: u32,
    pub idle_timeout_ms: u64,
    pub wall_clock_ms: u64,
}

impl Default for SessionBudgets {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_frames: DEFAULT_MAX_FRAMES,
            idle_timeout_ms: DEFAULT_IDLE_TIMEOUT_MS,
            wall_clock_ms: DEFAULT_WALL_CLOCK_MS,
        }
    }
}

impl SessionBudgets {
    /// Budgets may be tightened, never loosened past the ceilings.
    /// Out-of-range values are refused, not silently clamped, so a
    /// settings bug shows up instead of quietly widening a session.
    pub fn validate(&self) -> Result<(), ControlError> {
        let bad = |what: &str| ControlError::InvalidBudget(what.to_string());
        if self.max_steps == 0 || self.max_steps > MAX_STEPS_CEILING {
            return Err(bad("max steps is out of range"));
        }
        if self.max_frames == 0 || self.max_frames > MAX_FRAMES_CEILING {
            return Err(bad("max frames is out of range"));
        }
        if self.idle_timeout_ms == 0 || self.idle_timeout_ms > IDLE_TIMEOUT_CEILING_MS {
            return Err(bad("idle timeout is out of range"));
        }
        if self.wall_clock_ms == 0 || self.wall_clock_ms > WALL_CLOCK_CEILING_MS {
            return Err(bad("wall clock limit is out of range"));
        }
        if self.idle_timeout_ms > self.wall_clock_ms {
            return Err(bad("idle timeout cannot exceed the wall clock limit"));
        }
        Ok(())
    }
}

/// Why a session stopped. The banner, the global shortcut, and
/// expiry are three independent kill paths; the rest are the loop
/// protecting itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KillReason {
    /// The red Stop pill in the control banner.
    UserStop,
    /// The global shortcut, for when the banner is not reachable.
    GlobalShortcut,
    IdleTimeout,
    WallClockLimit,
    BudgetExhausted,
    /// The user grabbed the mouse or keyboard mid-session.
    PhysicalInput,
    /// Two steps in a row changed nothing on screen.
    NoVisibleChange,
    /// The vault was unlocked or a secret revealed mid-session.
    VaultUnlocked,
    /// The platform session went away or errored.
    PlatformError,
}

impl KillReason {
    pub fn message(self) -> &'static str {
        match self {
            KillReason::UserStop => "Control stopped.",
            KillReason::GlobalShortcut => "Control stopped by the shortcut.",
            KillReason::IdleTimeout => "Control stopped after being idle.",
            KillReason::WallClockLimit => "Control reached its time limit and stopped.",
            KillReason::BudgetExhausted => "Control reached its step limit and stopped.",
            KillReason::PhysicalInput => "You took over the mouse or keyboard, so control paused.",
            KillReason::NoVisibleChange => {
                "The last steps changed nothing on screen, so control paused to ask you."
            }
            KillReason::VaultUnlocked => "The vault was opened, so control stopped.",
            KillReason::PlatformError => "The screen session ended, so control stopped.",
        }
    }
}

/// Session lifecycle. Killed, expired, and completed are terminal:
/// nothing resumes from them, a new session needs new consent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SessionState {
    Active,
    Paused { reason: KillReason },
    Killed { reason: KillReason },
    Expired { reason: KillReason },
    Completed,
}

impl SessionState {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            SessionState::Killed { .. } | SessionState::Expired { .. } | SessionState::Completed
        )
    }
}

/// What the loop should do after a step's verification frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopSignal {
    Continue,
    /// Stop and ask the user; the session is paused.
    AskUser,
}

/// Proof that a human started this session. A model request alone
/// can never produce one: both flags must be set by GUI code paths
/// that run on a user click and the platform consent dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StartConsent {
    pub user_action: bool,
    pub platform_dialog_granted: bool,
    /// A revealed vault secret blocks session start. Starting a
    /// session also locks the vault; that lock is the GUI's job,
    /// this flag is the check that it happened.
    pub vault_secret_revealed: bool,
}

/// One control session for one account. Time is passed in as
/// milliseconds from any monotonic clock the caller likes; this
/// crate reads no clock itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Session {
    id: String,
    account: String,
    budgets: SessionBudgets,
    state: SessionState,
    started_at_ms: u64,
    last_activity_ms: u64,
    steps_used: u32,
    frames_used: u32,
    unchanged_streak: u32,
}

impl Session {
    pub fn start(
        id: impl Into<String>,
        account: impl Into<String>,
        budgets: SessionBudgets,
        consent: StartConsent,
        now_ms: u64,
    ) -> Result<Self, ControlError> {
        budgets.validate()?;
        if !consent.user_action || !consent.platform_dialog_granted {
            return Err(ControlError::SessionNotConsented);
        }
        if consent.vault_secret_revealed {
            return Err(ControlError::VaultSecretRevealed);
        }
        Ok(Self {
            id: id.into(),
            account: account.into(),
            budgets,
            state: SessionState::Active,
            started_at_ms: now_ms,
            last_activity_ms: now_ms,
            steps_used: 0,
            frames_used: 0,
            unchanged_streak: 0,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn account(&self) -> &str {
        &self.account
    }

    pub fn state(&self) -> SessionState {
        self.state
    }

    pub fn steps_used(&self) -> u32 {
        self.steps_used
    }

    pub fn frames_used(&self) -> u32 {
        self.frames_used
    }

    /// Apply idle and wall-clock expiry for the current time and
    /// return the resulting state. The loop calls this before every
    /// capture, proposal, and execution.
    pub fn check(&mut self, now_ms: u64) -> SessionState {
        if self.state.is_terminal() {
            return self.state;
        }
        if now_ms.saturating_sub(self.started_at_ms) >= self.budgets.wall_clock_ms {
            self.state = SessionState::Expired {
                reason: KillReason::WallClockLimit,
            };
        } else if now_ms.saturating_sub(self.last_activity_ms) >= self.budgets.idle_timeout_ms {
            self.state = SessionState::Expired {
                reason: KillReason::IdleTimeout,
            };
        }
        self.state
    }

    fn require_active(&mut self, now_ms: u64) -> Result<(), ControlError> {
        if self.check(now_ms) != SessionState::Active {
            return Err(ControlError::SessionNotActive);
        }
        Ok(())
    }

    /// Reserve one step before executing an action. Counting before
    /// execution means a crash mid-action still spent the step.
    pub fn reserve_step(&mut self, now_ms: u64) -> Result<(), ControlError> {
        self.require_active(now_ms)?;
        if self.steps_used >= self.budgets.max_steps {
            self.state = SessionState::Killed {
                reason: KillReason::BudgetExhausted,
            };
            return Err(ControlError::BudgetExhausted("steps"));
        }
        self.steps_used += 1;
        self.last_activity_ms = now_ms;
        Ok(())
    }

    /// Reserve one captured frame. Capture is observe tier, but it
    /// is still budgeted: frames are the expensive, sensitive input.
    pub fn reserve_frame(&mut self, now_ms: u64) -> Result<(), ControlError> {
        self.require_active(now_ms)?;
        if self.frames_used >= self.budgets.max_frames {
            self.state = SessionState::Killed {
                reason: KillReason::BudgetExhausted,
            };
            return Err(ControlError::BudgetExhausted("frames"));
        }
        self.frames_used += 1;
        self.last_activity_ms = now_ms;
        Ok(())
    }

    /// Record whether the verification frame visibly changed. Two
    /// unchanged steps in a row pause the session and ask the user
    /// instead of looping.
    pub fn note_visible_change(&mut self, changed: bool) -> LoopSignal {
        if changed {
            self.unchanged_streak = 0;
            return LoopSignal::Continue;
        }
        self.unchanged_streak += 1;
        if self.unchanged_streak >= MAX_UNCHANGED_STEPS && self.state == SessionState::Active {
            self.state = SessionState::Paused {
                reason: KillReason::NoVisibleChange,
            };
            return LoopSignal::AskUser;
        }
        LoopSignal::Continue
    }

    /// Pause without killing: physical user input, or the loop
    /// asking a question. Resuming needs an explicit user action.
    pub fn pause(&mut self, reason: KillReason) {
        if self.state == SessionState::Active {
            self.state = SessionState::Paused { reason };
        }
    }

    /// Resume a paused session. The idle clock restarts; the wall
    /// clock does not, so pausing cannot stretch a session forever.
    pub fn resume(&mut self, now_ms: u64) -> Result<(), ControlError> {
        if !matches!(self.state, SessionState::Paused { .. }) {
            return Err(ControlError::SessionNotActive);
        }
        if now_ms.saturating_sub(self.started_at_ms) >= self.budgets.wall_clock_ms {
            self.state = SessionState::Expired {
                reason: KillReason::WallClockLimit,
            };
            return Err(ControlError::SessionNotActive);
        }
        self.state = SessionState::Active;
        self.last_activity_ms = now_ms;
        self.unchanged_streak = 0;
        Ok(())
    }

    /// Kill the session. Idempotent, and valid from every state:
    /// the Stop pill and the shortcut must work even while paused.
    /// The caller still has to close the platform session, revoke
    /// approval tokens, and release held input on the adapter.
    pub fn kill(&mut self, reason: KillReason) {
        if !self.state.is_terminal() {
            self.state = SessionState::Killed { reason };
        }
    }

    /// The model reported done, or the user ended the task cleanly.
    pub fn complete(&mut self) {
        if !self.state.is_terminal() {
            self.state = SessionState::Completed;
        }
    }
}

// ---------------------------------------------------------------------
// Coordinate mapping
// ---------------------------------------------------------------------

/// Clockwise rotation of the stream content relative to the
/// display, as reported by the compositor. A portrait monitor fed
/// by a landscape stream is the usual case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Rotation {
    #[default]
    None,
    Clockwise90,
    Clockwise180,
    Clockwise270,
}

impl Rotation {
    fn swaps_axes(self) -> bool {
        matches!(self, Rotation::Clockwise90 | Rotation::Clockwise270)
    }
}

/// The three coordinate spaces a click travels through.
///
/// Screenshot space is the downscaled image the model saw. Stream
/// space is the capture stream's own pixels, which is what portal
/// absolute pointer motion is relative to. Display space is global
/// logical coordinates across all monitors, for adapters that inject
/// there; the monitor offset may be negative for a display left of
/// or above the primary.
///
/// The scale factor is display scaling: a 3840x2160 stream at scale
/// 2.0 is a 1920x1080 logical display. Screenshot and stream must
/// share an aspect ratio, because the screenshot is a downscale of
/// the stream; a mismatch means a bug upstream and is refused at
/// construction rather than mapped wrongly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StreamGeometry {
    pub screenshot_width: u32,
    pub screenshot_height: u32,
    pub stream_width: u32,
    pub stream_height: u32,
    pub rotation: Rotation,
    pub scale: f64,
    pub offset_x: i32,
    pub offset_y: i32,
}

impl StreamGeometry {
    pub fn new(
        screenshot_width: u32,
        screenshot_height: u32,
        stream_width: u32,
        stream_height: u32,
    ) -> Result<Self, ControlError> {
        let geometry = Self {
            screenshot_width,
            screenshot_height,
            stream_width,
            stream_height,
            rotation: Rotation::None,
            scale: 1.0,
            offset_x: 0,
            offset_y: 0,
        };
        geometry.validate()?;
        Ok(geometry)
    }

    pub fn validate(&self) -> Result<(), ControlError> {
        let bad = |what: &str| ControlError::InvalidGeometry(what.to_string());
        if self.screenshot_width == 0
            || self.screenshot_height == 0
            || self.stream_width == 0
            || self.stream_height == 0
        {
            return Err(bad("dimensions must be non-zero"));
        }
        if !self.scale.is_finite() || !(0.25..=4.0).contains(&self.scale) {
            return Err(bad("scale must be between 0.25 and 4.0"));
        }
        let screenshot_aspect =
            f64::from(self.screenshot_width) / f64::from(self.screenshot_height);
        let stream_aspect = f64::from(self.stream_width) / f64::from(self.stream_height);
        if (screenshot_aspect - stream_aspect).abs() / stream_aspect > 0.02 {
            return Err(bad(
                "screenshot and stream aspect ratios differ; the screenshot must be a downscale of the stream",
            ));
        }
        Ok(())
    }

    /// Logical display size after rotation and scaling.
    pub fn logical_size(&self) -> (f64, f64) {
        let (w, h) = if self.rotation.swaps_axes() {
            (self.stream_height, self.stream_width)
        } else {
            (self.stream_width, self.stream_height)
        };
        (f64::from(w) / self.scale, f64::from(h) / self.scale)
    }

    fn check_screenshot_point(&self, point: Point) -> Result<(), ControlError> {
        if point.x < 0
            || point.y < 0
            || point.x >= self.screenshot_width as i32
            || point.y >= self.screenshot_height as i32
        {
            return Err(ControlError::OutOfBounds {
                x: point.x,
                y: point.y,
                width: self.screenshot_width,
                height: self.screenshot_height,
            });
        }
        Ok(())
    }

    /// Screenshot point to stream pixels. Out-of-frame points are
    /// refused, never clamped: a clamped click lands on an edge the
    /// model did not choose.
    pub fn screenshot_to_stream(&self, point: Point) -> Result<Point, ControlError> {
        self.validate()?;
        self.check_screenshot_point(point)?;
        // Centre of the screenshot pixel, scaled, so a 2x downscale
        // maps pixel 0 to stream pixel 1 rather than 0.
        let x = (f64::from(point.x) + 0.5) * f64::from(self.stream_width)
            / f64::from(self.screenshot_width)
            - 0.5;
        let y = (f64::from(point.y) + 0.5) * f64::from(self.stream_height)
            / f64::from(self.screenshot_height)
            - 0.5;
        Ok(Point::new(x.round() as i32, y.round() as i32))
    }

    pub fn stream_to_screenshot(&self, point: Point) -> Result<Point, ControlError> {
        self.validate()?;
        if point.x < 0
            || point.y < 0
            || point.x >= self.stream_width as i32
            || point.y >= self.stream_height as i32
        {
            return Err(ControlError::OutOfBounds {
                x: point.x,
                y: point.y,
                width: self.stream_width,
                height: self.stream_height,
            });
        }
        let x = (f64::from(point.x) + 0.5) * f64::from(self.screenshot_width)
            / f64::from(self.stream_width)
            - 0.5;
        let y = (f64::from(point.y) + 0.5) * f64::from(self.screenshot_height)
            / f64::from(self.stream_height)
            - 0.5;
        Ok(Point::new(x.round() as i32, y.round() as i32))
    }

    // Stream pixels to display logical coordinates, before the
    // monitor offset. Rotation turns the stream content clockwise
    // onto the display: at 90 degrees the stream's top-left corner
    // lands on the display's top-right.
    fn stream_to_logical(&self, x: f64, y: f64) -> (f64, f64) {
        let w = f64::from(self.stream_width);
        let h = f64::from(self.stream_height);
        let (rx, ry) = match self.rotation {
            Rotation::None => (x, y),
            Rotation::Clockwise90 => (h - 1.0 - y, x),
            Rotation::Clockwise180 => (w - 1.0 - x, h - 1.0 - y),
            Rotation::Clockwise270 => (y, w - 1.0 - x),
        };
        (rx / self.scale, ry / self.scale)
    }

    fn logical_to_stream(&self, x: f64, y: f64) -> (f64, f64) {
        let w = f64::from(self.stream_width);
        let h = f64::from(self.stream_height);
        let (rx, ry) = (x * self.scale, y * self.scale);
        match self.rotation {
            Rotation::None => (rx, ry),
            Rotation::Clockwise90 => (ry, h - 1.0 - rx),
            Rotation::Clockwise180 => (w - 1.0 - rx, h - 1.0 - ry),
            Rotation::Clockwise270 => (w - 1.0 - ry, rx),
        }
    }

    /// Screenshot point to global display logical coordinates,
    /// including rotation, scaling, and the monitor offset.
    pub fn screenshot_to_display(&self, point: Point) -> Result<Point, ControlError> {
        let stream = self.screenshot_to_stream(point)?;
        let (x, y) = self.stream_to_logical(f64::from(stream.x), f64::from(stream.y));
        Ok(Point::new(
            x.round() as i32 + self.offset_x,
            y.round() as i32 + self.offset_y,
        ))
    }

    /// Global display logical coordinates back to a screenshot
    /// point, for marking the target on the approval crop. Points
    /// on another monitor are out of bounds here.
    pub fn display_to_screenshot(&self, point: Point) -> Result<Point, ControlError> {
        self.validate()?;
        let (logical_w, logical_h) = self.logical_size();
        let local_x = f64::from(point.x - self.offset_x);
        let local_y = f64::from(point.y - self.offset_y);
        if local_x < 0.0 || local_y < 0.0 || local_x >= logical_w || local_y >= logical_h {
            return Err(ControlError::OutOfBounds {
                x: point.x,
                y: point.y,
                width: logical_w.round() as u32,
                height: logical_h.round() as u32,
            });
        }
        let (stream_x, stream_y) = self.logical_to_stream(local_x, local_y);
        self.stream_to_screenshot(Point::new(stream_x.round() as i32, stream_y.round() as i32))
    }
}

// ---------------------------------------------------------------------
// History records
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Executed,
    Observed,
    Refused,
    ApprovalDenied,
    Expired,
    Killed,
    AskedUser,
    Completed,
}

/// One per-account history entry.
///
/// No screenshots are stored, by design: the record carries the
/// frame hash so a step can be correlated, never the frame. Typed
/// text, questions, and summaries are reduced to lengths by
/// [`Action::redacted`]. Optional thumbnail history, if it is ever
/// added, belongs in encrypted storage like the vault and off by
/// default; it does not belong in this record shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryRecord {
    pub account: String,
    pub session_id: String,
    pub at_unix_ms: u64,
    /// App the action landed in, if known.
    pub app_id: Option<String>,
    /// Action kind, for example "click" or "type".
    pub action: String,
    /// Redacted one-line description. Never contains typed text.
    pub detail: String,
    pub tier: Option<RiskTier>,
    pub outcome: Outcome,
    /// Hash of the frame the model saw, if a frame was captured.
    pub frame_hash: Option<String>,
}

/// Who, where, and when a history record belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordContext<'a> {
    pub account: &'a str,
    pub session_id: &'a str,
    pub at_unix_ms: u64,
    pub app_id: Option<&'a str>,
}

impl HistoryRecord {
    pub fn from_action(
        context: RecordContext<'_>,
        action: &Action,
        tier: Option<RiskTier>,
        outcome: Outcome,
        frame_hash: Option<&str>,
    ) -> Result<Self, ControlError> {
        if let Some(hash) = frame_hash {
            check_frame_hash(hash)?;
        }
        Ok(Self {
            account: context.account.to_string(),
            session_id: context.session_id.to_string(),
            at_unix_ms: context.at_unix_ms,
            app_id: context.app_id.map(|a| a.to_string()),
            action: action.kind().to_string(),
            detail: action.redacted(),
            tier,
            outcome,
            frame_hash: frame_hash.map(|h| h.to_string()),
        })
    }

    /// A capture entry: observe tier, frame hash, no action detail
    /// beyond the frame size.
    pub fn capture(context: RecordContext<'_>, frame: &FrameMeta) -> Result<Self, ControlError> {
        check_frame_hash(&frame.frame_hash)?;
        Ok(Self {
            account: context.account.to_string(),
            session_id: context.session_id.to_string(),
            at_unix_ms: context.at_unix_ms,
            app_id: context.app_id.map(|a| a.to_string()),
            action: "capture".to_string(),
            detail: format!("capture {}x{} frame", frame.width, frame.height),
            tier: Some(RiskTier::Observe),
            outcome: Outcome::Observed,
            frame_hash: Some(frame.frame_hash.clone()),
        })
    }
}

fn check_frame_hash(hash: &str) -> Result<(), ControlError> {
    let valid = hash.len() == 64
        && hash
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c));
    if valid {
        Ok(())
    } else {
        Err(ControlError::InvalidFrameHash)
    }
}

/// Bounded in-memory history, viewable and clearable per account.
/// Persistence is the GUI's job; the shape and the cap live here.
#[derive(Debug, Default)]
pub struct HistoryLog {
    records: VecDeque<HistoryRecord>,
    cap: usize,
}

impl HistoryLog {
    pub fn new() -> Self {
        Self {
            records: VecDeque::new(),
            cap: MAX_HISTORY_RECORDS,
        }
    }

    pub fn with_cap(cap: usize) -> Self {
        Self {
            records: VecDeque::new(),
            cap: cap.max(1),
        }
    }

    pub fn push(&mut self, record: HistoryRecord) {
        if self.records.len() >= self.cap {
            self.records.pop_front();
        }
        self.records.push_back(record);
    }

    pub fn for_account<'a>(
        &'a self,
        account: &'a str,
    ) -> impl Iterator<Item = &'a HistoryRecord> + 'a {
        self.records.iter().filter(move |r| r.account == account)
    }

    pub fn clear_account(&mut self, account: &str) {
        self.records.retain(|r| r.account != account);
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

// ---------------------------------------------------------------------
// Adapter trait and mock
// ---------------------------------------------------------------------

/// Metadata for one captured frame. The pixels stay in the GUI
/// layer; the policy core only ever sees size and hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameMeta {
    pub width: u32,
    pub height: u32,
    pub frame_hash: String,
    pub captured_at_ms: u64,
}

/// An action cleared by policy and approval, with its target
/// already mapped to display coordinates when it has one. Element
/// targets carry no point; the adapter resolves element bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedAction {
    pub action: Action,
    pub display_point: Option<Point>,
    pub tier: RiskTier,
}

/// The platform boundary. Real implementations live in the GUI
/// process: Wayland portal ScreenCast plus RemoteDesktop, X11,
/// Windows, macOS. Where a platform cannot offer the consent layer,
/// the adapter reports unavailable with a plain reason instead of
/// falling back to a bypass. No uinput, no /dev/input, ever.
pub trait ControlAdapter {
    /// Short platform name for logs and the UI, for example
    /// "wayland-portal" or "mock".
    fn name(&self) -> &'static str;
    /// Capture one frame on demand. FALCON takes single frames; it
    /// does not record video, and the grant is never persisted.
    fn capture_frame(&mut self) -> Result<FrameMeta, ControlError>;
    /// Execute exactly one planned action.
    fn execute(&mut self, planned: &PlannedAction) -> Result<(), ControlError>;
    /// Release any held button or modifier so nothing stays stuck.
    /// Called on kill, on close, and after any adapter error.
    fn release_all(&mut self);
    /// Close the platform session. Idempotent.
    fn close(&mut self);
}

/// Deterministic adapter for tests and for proving the loop in the
/// VM, labelled mock wherever it surfaces. It records what it was
/// asked to do and invents frame hashes from a counter.
#[derive(Debug)]
pub struct MockAdapter {
    pub width: u32,
    pub height: u32,
    pub executed: Vec<PlannedAction>,
    pub frames_captured: u32,
    pub release_count: u32,
    pub closed: bool,
    fail_next: Option<String>,
    clock_ms: u64,
}

impl MockAdapter {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            executed: Vec::new(),
            frames_captured: 0,
            release_count: 0,
            closed: false,
            fail_next: None,
            clock_ms: 0,
        }
    }

    /// The next capture or execute fails with this message, once.
    pub fn fail_next(&mut self, message: &str) {
        self.fail_next = Some(message.to_string());
    }

    fn take_failure(&mut self) -> Result<(), ControlError> {
        if self.closed {
            return Err(ControlError::Adapter("mock adapter is closed".to_string()));
        }
        match self.fail_next.take() {
            Some(message) => Err(ControlError::Adapter(message)),
            None => Ok(()),
        }
    }
}

impl ControlAdapter for MockAdapter {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn capture_frame(&mut self) -> Result<FrameMeta, ControlError> {
        self.take_failure()?;
        self.frames_captured += 1;
        self.clock_ms += 100;
        let mut hasher = Sha256::new();
        hasher.update(b"falcon-control/mock-frame/v1\0");
        hasher.update(self.frames_captured.to_le_bytes());
        hasher.update(self.width.to_le_bytes());
        hasher.update(self.height.to_le_bytes());
        Ok(FrameMeta {
            width: self.width,
            height: self.height,
            frame_hash: hex(&hasher.finalize()),
            captured_at_ms: self.clock_ms,
        })
    }

    fn execute(&mut self, planned: &PlannedAction) -> Result<(), ControlError> {
        self.take_failure()?;
        planned.action.validate()?;
        self.executed.push(planned.clone());
        Ok(())
    }

    fn release_all(&mut self) {
        self.release_count += 1;
    }

    fn close(&mut self) {
        if !self.closed {
            self.release_all();
            self.closed = true;
        }
    }
}
