//! Route table. Read endpoints are open; generation endpoints
//! are open; the two admin endpoints check the bearer token
//! inside their handlers (D-06). API keys use the same admin
//! check (D-NEW, see the integration note).

use std::sync::Arc;

use axum::Router;
use axum::http::StatusCode;
use axum::routing::{get, post};

use crate::errors::ApiError;
use crate::handlers::{
    chat_completions, completions, create_key, embeddings, hardware, health, list_keys,
    list_models, load_model, metrics, revoke_key, runtime_info, unload_model,
};
use crate::state::Runtime;

pub fn router(rt: Arc<Runtime>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/models/load", post(load_model))
        .route("/models/unload", post(unload_model))
        .route("/v1/keys", get(list_keys).post(create_key))
        .route("/v1/keys/{id}/revoke", post(revoke_key))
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
