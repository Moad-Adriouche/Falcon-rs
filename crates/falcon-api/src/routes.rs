//! Route table. Read endpoints are open; generation endpoints
//! are open; the two admin endpoints check the bearer token
//! inside their handlers (D-06).

use std::sync::Arc;

use axum::Router;
use axum::http::StatusCode;
use axum::routing::{get, post};

use crate::errors::ApiError;
use crate::handlers::{
    chat_completions, completions, hardware, health, list_models, load_model, metrics,
    runtime_info, unload_model,
};
use crate::state::Runtime;

pub fn router(rt: Arc<Runtime>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/models/load", post(load_model))
        .route("/models/unload", post(unload_model))
        .route("/hardware", get(hardware))
        .route("/runtime", get(runtime_info))
        .route("/metrics", get(metrics))
        .fallback(not_found)
        .with_state(rt)
}

async fn not_found() -> ApiError {
    ApiError::new(
        StatusCode::NOT_FOUND,
        "not_found_error",
        "not_found",
        "unknown route".to_string(),
    )
}
