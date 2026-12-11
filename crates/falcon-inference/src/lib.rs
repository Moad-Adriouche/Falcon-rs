//! `falcon-inference`: inference orchestration.
//!
//! The engine owns the backends and the loaded model. It validates
//! requests, tracks the context window and drains generation
//! streams. It never touches llama.cpp directly; that stays behind
//! the backend trait.

pub mod cancellation;
pub mod context;
pub mod engine;
pub mod generation;
pub mod request;
pub mod sampling;
pub mod streaming;
pub mod tool_calls;

pub use cancellation::CancellationToken;
pub use context::ContextWindow;
pub use engine::{
    InferenceEngine, MAX_EMBED_INPUTS, MAX_EMBED_TOKENS_PER_TEXT, MAX_EMBED_TOKENS_TOTAL,
};
pub use generation::{GeneratedText, drain};
pub use request::{validate_chat_messages, validate_request};
pub use sampling::SamplingParams;
pub use streaming::drain_controlled;
pub use tool_calls::{
    FunctionDefinition, NamedFunction, ToolCall, ToolChoice, ToolDefinition, inject_tools,
    parse_tool_calls, render_tool_instruction,
};
