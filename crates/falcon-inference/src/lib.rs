//! `falcon-inference`: inference orchestration.
//!
//! The engine owns the backends and the loaded model. It validates
//! requests, tracks the context window and drains generation
//! streams. It never touches llama.cpp directly; that stays behind
//! the backend trait.

pub mod context;
pub mod engine;
pub mod generation;
pub mod request;
pub mod sampling;

pub use context::ContextWindow;
pub use engine::InferenceEngine;
pub use generation::{GeneratedText, drain};
pub use request::validate_request;
pub use sampling::SamplingParams;
