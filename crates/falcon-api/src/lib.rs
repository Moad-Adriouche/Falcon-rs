//! `falcon-api`: the local HTTP API for FALCON.rs.
//!
//! An axum server bound to localhost by default, with
//! OpenAI-shaped completion endpoints, SSE streaming, and admin
//! endpoints behind a bearer token (D-06). A browser boundary
//! guard (loopback Host and Origin, JSON-only state changes)
//! keeps web pages from driving the local API; see `routes`.
//! HTTP runs on Tokio;
//! generation runs on blocking threads through the scheduler
//! (Phase 8) and the engine, so a slow generation never blocks
//! HTTP handling.

pub mod apikeys;
pub mod errors;
pub mod handlers;
pub mod routes;
pub mod server;
pub mod state;
pub mod streaming;
pub mod types;

pub use server::{router, run_server, serve_listener};
pub use state::Runtime;
