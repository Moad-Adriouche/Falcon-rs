//! HTTP handlers. Generation never runs on a Tokio worker: the
//! handler admits the workload through the scheduler, then the
//! generation runs on a blocking thread holding the engine lock
//! for the whole drain, and the lease is returned by that same
//! task on every path out, so a lease is never left held.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Bytes;
use axum::extract::{FromRequest, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use falcon_backends::{CancellationToken, ChatMessage, ChatRole, GenerationRequest};
use falcon_core::FalconError;
use falcon_inference::validate_request;
use falcon_memory::{MemorySnapshot, RamBudget};
use falcon_scheduler::{Admission, Priority, Workload, WorkloadOutcome};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::mpsc::Sender;
use tokio_stream::wrappers::ReceiverStream;

use crate::errors::ApiError;
use crate::state::{Runtime, estimate_inputs};
use crate::streaming::{StreamKind, StreamOutcome, drain_to_sse};
use crate::types::{
    ChatCompletionRequestBody, CompletionRequestBody, LoadRequestBody, UnloadRequestBody,
};

pub type SharedRuntime = Arc<Runtime>;

/// JSON extractor that fails with a JSON error body, like every
/// other failure in this API, instead of axum's default text.
pub struct ApiJson<T>(pub T);

impl<T, S> FromRequest<S> for ApiJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let bytes = Bytes::from_request(req, state)
            .await
            .map_err(|_| ApiError::bad_request("request body could not be read"))?;
        serde_json::from_slice(&bytes)
            .map(ApiJson)
            .map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Constant-time token compare, so a wrong token does not fail
/// faster than a right one. Localhost only, but cheap to do.
fn tokens_equal(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.bytes().zip(b.bytes()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Admin endpoints (D-06) need `Authorization: Bearer <token>`.
fn require_admin(rt: &Runtime, headers: &HeaderMap) -> Result<(), ApiError> {
    let given = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("");
    if tokens_equal(given, rt.admin_token()) {
        Ok(())
    } else {
        Err(ApiError::unauthorized(
            "admin endpoints need a bearer token; see the server startup log",
        ))
    }
}

fn falcon_err(rt: &Runtime, err: FalconError) -> ApiError {
    ApiError::from_falcon(err, &rt.redact_paths())
}

pub async fn health(State(rt): State<SharedRuntime>) -> Json<Value> {
    rt.record_request();
    Json(json!({
        "status": "ok",
        "service": "falcon",
        "phase": 12,
        "uptime_secs": rt.uptime_secs(),
    }))
}

pub async fn list_models(State(rt): State<SharedRuntime>) -> Json<Value> {
    rt.record_request();
    let models: Vec<Value> = rt
        .list_models()
        .into_iter()
        .map(|(name, state)| {
            json!({
                "id": name,
                "object": "model",
                "owned_by": "falcon",
                "state": state,
            })
        })
        .collect();
    Json(json!({
        "object": "list",
        "data": models,
    }))
}

pub async fn load_model(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<LoadRequestBody>,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    if let Err(e) = require_admin(&rt, &headers) {
        rt.record_error();
        return Err(e);
    }
    let context = body.context_tokens.unwrap_or(4096);
    if context == 0 {
        rt.record_error();
        return Err(ApiError::bad_request("context_tokens must be at least 1"));
    }
    let name = body.model.clone();
    let rt2 = rt.clone();
    let loaded =
        tokio::task::spawn_blocking(move || rt2.load_model(&name, context, body.gpu_layers))
            .await
            .map_err(|e| ApiError::internal(format!("load task failed: {e}")))?;
    match loaded {
        Ok(backend) => Ok(Json(json!({
            "model": body.model,
            "backend": backend.as_str(),
            "state": "loaded",
            "context_tokens": context,
        }))),
        Err(e) => {
            rt.record_error();
            Err(falcon_err(&rt, e))
        }
    }
}

pub async fn unload_model(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<UnloadRequestBody>,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    if let Err(e) = require_admin(&rt, &headers) {
        rt.record_error();
        return Err(e);
    }
    let name = body.model.clone();
    let rt2 = rt.clone();
    let unloaded = tokio::task::spawn_blocking(move || rt2.unload_model(&name))
        .await
        .map_err(|e| ApiError::internal(format!("unload task failed: {e}")))?;
    match unloaded {
        Ok(()) => Ok(Json(json!({
            "model": body.model,
            "state": "unloaded",
        }))),
        Err(e) => {
            rt.record_error();
            Err(falcon_err(&rt, e))
        }
    }
}

pub async fn hardware(State(rt): State<SharedRuntime>) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    serde_json::to_value(&rt.hardware)
        .map(Json)
        .map_err(|e| ApiError::internal(format!("failed to render hardware: {e}")))
}

pub async fn runtime_info(State(rt): State<SharedRuntime>) -> Json<Value> {
    rt.record_request();
    let snapshot = MemorySnapshot::from_profile(&rt.hardware);
    let budget = RamBudget::from_snapshot(&snapshot, &rt.config.memory);
    let scheduler = rt.scheduler_status();
    let loaded = rt.loaded_model().map(|l| {
        json!({
            "name": l.name,
            "backend": l.backend.as_str(),
            "context_tokens": l.context_tokens,
        })
    });
    Json(json!({
        "phase": 12,
        "api": {
            "host": rt.config.api.host,
            "port": rt.config.api.port,
        },
        "model_dir": rt.config.model_dir.display().to_string(),
        "memory": {
            "usable_bytes": budget.usable_bytes,
            "reserved_bytes": rt.memory_reserved_bytes(),
            "reservation_count": scheduler.reservation_count,
        },
        "loaded_model": loaded,
        "scheduler": {
            "queued": scheduler.queued,
            "running": scheduler.running,
            "reserved_ram_bytes": scheduler.reserved_ram_bytes,
            "models_loaded": scheduler.models_loaded,
        },
        "uptime_secs": rt.uptime_secs(),
    }))
}

pub async fn metrics(State(rt): State<SharedRuntime>) -> Json<Value> {
    rt.record_request();
    let m = rt.metrics();
    let diag = rt.diagnostics();
    let scheduler = rt.scheduler_status();
    Json(json!({
        "uptime_secs": rt.uptime_secs(),
        "rss_bytes": diag.rss_bytes,
        "open_fds": diag.open_fds,
        "requests": m.requests,
        "generations": m.generations,
        "tokens_generated": m.tokens_generated,
        "errors": m.errors,
        "loads": m.loads,
        "load_errors": m.load_errors,
        "load_ms": m.load_ms,
        "generation_ms": m.generation_ms,
        "time_to_first_token_ms": m.time_to_first_token_ms,
        "falcon_work_ms": m.falcon_work_ms,
        "backend_eval_ms": m.backend_eval_ms,
        "prompt_eval_ms": m.prompt_eval_ms,
        "admission_ms": m.admission_ms,
        "scheduler": {
            "queued": scheduler.queued,
            "running": scheduler.running,
            "reserved_ram_bytes": scheduler.reserved_ram_bytes,
        },
        "memory_reserved_bytes": rt.memory_reserved_bytes(),
        "recent_errors": diag.recent_errors,
        "recent_selections": diag.recent_selections,
    }))
}

/// Sampling settings from a request body, on top of the engine
/// defaults. Ranges are checked again by `validate_request`.
fn sampling(req: &mut GenerationRequest, body: &crate::types::SamplingBody) {
    if let Some(n) = body.max_tokens {
        req.max_tokens = n;
    }
    if let Some(t) = body.temperature {
        req.temperature = t;
    }
    if let Some(k) = body.top_k {
        req.top_k = k;
    }
    if let Some(p) = body.top_p {
        req.top_p = p;
    }
    if let Some(r) = body.repeat_penalty {
        req.repeat_penalty = r;
    }
    if let Some(stop) = &body.stop {
        req.stop_sequences = stop.clone().into_vec();
    }
    if let Some(secs) = body.timeout_secs {
        req.timeout = Some(Duration::from_secs(secs));
    }
}

fn parse_chat_role(role: &str) -> Result<ChatRole, ApiError> {
    match role {
        "system" => Ok(ChatRole::System),
        "user" => Ok(ChatRole::User),
        "assistant" => Ok(ChatRole::Assistant),
        other => Err(ApiError::bad_request(format!(
            "unknown chat role '{other}': expected system, user or assistant"
        ))),
    }
}

/// One generation, from admission to response. Shared by the
/// completion and chat endpoints; only the request shape and the
/// chunk shape differ.
async fn run_generation(
    rt: SharedRuntime,
    model: String,
    mut req: GenerationRequest,
    kind: StreamKind,
    stream: bool,
) -> Result<Response, ApiError> {
    let loaded = rt.loaded_model().ok_or_else(|| {
        ApiError::conflict("no model is loaded; load one first with POST /models/load")
    })?;
    if loaded.name != model {
        return Err(ApiError::conflict(format!(
            "model '{model}' is not loaded; the loaded model is '{}'",
            loaded.name
        )));
    }
    if let Err(e) = validate_request(&req, loaded.context_tokens) {
        rt.record_error();
        return Err(falcon_err(&rt, e));
    }
    // The workload's own token is the generation's token: the
    // scheduler and the drain share it, so cancelling the
    // workload cancels the generation.
    let inputs = estimate_inputs(
        &loaded.path,
        loaded.context_tokens,
        loaded.gpu_layers,
        &rt.hardware,
    );
    let workload = Workload::new(&model, loaded.backend.clone(), Priority::Normal, inputs);
    let admitted_at = std::time::Instant::now();
    let (workload_id, decision) = rt.admit_workload(workload);
    rt.record_admission(admitted_at.elapsed());
    let lease = match decision {
        Admission::Admitted(lease) => lease,
        Admission::Evict(names) => {
            // Never evict the model this generation needs; the
            // rest can go, then admission is tried once more.
            // The first workload is cancelled first: the API
            // answers at once instead of queueing, so a refused
            // workload must not sit queued forever.
            let others: Vec<String> = names.into_iter().filter(|n| n != &model).collect();
            if others.is_empty() {
                rt.cancel_workload(workload_id);
                rt.record_error();
                return Err(ApiError::unavailable(
                    "insufficient memory: the model does not fit even after eviction",
                ));
            }
            let rt2 = rt.clone();
            tokio::task::spawn_blocking(move || rt2.evict_models(&others))
                .await
                .map_err(|e| ApiError::internal(format!("eviction task failed: {e}")))?;
            rt.cancel_workload(workload_id);
            let (retry_id, retry) = rt.admit_workload(Workload::new(
                &model,
                loaded.backend.clone(),
                Priority::Normal,
                estimate_inputs(
                    &loaded.path,
                    loaded.context_tokens,
                    loaded.gpu_layers,
                    &rt.hardware,
                ),
            ));
            match retry {
                Admission::Admitted(lease) => lease,
                _ => {
                    let err = admission_error(&rt, retry_id);
                    rt.cancel_workload(retry_id);
                    rt.record_error();
                    return Err(err);
                }
            }
        }
        Admission::None => {
            let err = admission_error(&rt, workload_id);
            rt.cancel_workload(workload_id);
            rt.record_error();
            return Err(err);
        }
    };
    let token = rt.workload_token(workload_id).unwrap_or_default();
    req.cancellation = Some(token.clone());
    let id = rt.next_id(match kind {
        StreamKind::Completion => "cmpl",
        StreamKind::Chat => "chatcmpl",
    });
    let created = now_unix();
    let model_name = model.clone();

    if stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
        let rt2 = rt.clone();
        tokio::task::spawn_blocking(move || {
            let outcome = run_stream_blocking(
                &rt2,
                lease,
                &req,
                &token,
                Some(tx),
                kind,
                &model_name,
                &id,
                created,
            );
            if let Err(e) = outcome {
                tracing::warn!("streamed generation failed to start: {e}");
            }
        });
        let stream = ReceiverStream::new(rx);
        return Ok(Sse::new(stream).into_response());
    }

    let rt2 = rt.clone();
    let task_id = id.clone();
    let task_model = model_name.clone();
    let outcome = tokio::task::spawn_blocking(move || {
        run_stream_blocking(
            &rt2,
            lease,
            &req,
            &token,
            None,
            kind,
            &task_model,
            &task_id,
            created,
        )
    })
    .await
    .map_err(|e| ApiError::internal(format!("generation task failed: {e}")))?;
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(e) => {
            rt.record_error();
            return Err(falcon_err(&rt, e));
        }
    };
    let finish_reason = if outcome.finished {
        Value::String("stop".to_string())
    } else if outcome.cancelled {
        Value::String("cancelled".to_string())
    } else {
        Value::Null
    };
    let usage = json!({
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.tokens_generated,
        "total_tokens": outcome
            .prompt_tokens
            .map(|p| p + outcome.tokens_generated)
            .unwrap_or(outcome.tokens_generated),
    });
    let body = match kind {
        StreamKind::Completion => json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "text": outcome.text,
                "index": 0,
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        }),
        StreamKind::Chat => json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": outcome.text,
                },
                "index": 0,
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        }),
    };
    Ok((StatusCode::OK, Json(body)).into_response())
}

/// An SSE error event for a generation that failed before its
/// first token. Internal errors carry the plain message, without
/// the "internal error: " prefix, as in the JSON error body, and
/// internal paths are redacted the same way.
fn stream_error_event(rt: &Runtime, err: &FalconError) -> Event {
    let message = match err {
        FalconError::Internal(text) => text.clone(),
        _ => err.to_string(),
    };
    let message = crate::errors::redact_paths(&message, &rt.redact_paths());
    Event::default().event("error").data(
        json!({
            "error": {
                "message": message,
                "type": "server_error",
                "code": "internal_error",
            },
        })
        .to_string(),
    )
}

/// The error for a workload that was not admitted: the memory
/// reason when it failed allocation, else "model is busy".
fn admission_error(rt: &Runtime, id: falcon_scheduler::WorkloadId) -> ApiError {
    match rt.workload_error(id) {
        Some(reason) if reason.contains("insufficient memory") => ApiError::unavailable(reason),
        Some(reason) => ApiError::conflict(reason),
        None => ApiError::conflict("model is busy; retry the request"),
    }
}

/// The blocking half of a generation: start the stream under the
/// engine lock, drain it (forwarding SSE chunks when asked),
/// record the tokens, and return the lease on every path out.
/// The engine lock is held for the whole drain, so no second
/// generation or load can start meanwhile.
fn run_stream_blocking(
    rt: &Runtime,
    lease: falcon_scheduler::Lease,
    req: &GenerationRequest,
    token: &CancellationToken,
    tx: Option<Sender<Result<Event, Infallible>>>,
    kind: StreamKind,
    model: &str,
    id: &str,
    created: u64,
) -> Result<StreamOutcome, FalconError> {
    let outcome = {
        let mut engine = rt.engine();
        match engine.generate_stream(req) {
            Ok(mut stream) => {
                let out = drain_to_sse(
                    &mut stream,
                    &req.stop_sequences,
                    req.timeout,
                    token,
                    tx.as_ref(),
                    kind,
                    model,
                    id,
                    created,
                );
                engine.record_generated(out.tokens_generated);
                Ok(out)
            }
            Err(e) => {
                // A streaming client already holds an open SSE
                // response, so this failure cannot become an HTTP
                // error status. Send an error event and close with
                // [DONE], so the client can tell failure from a
                // stream that simply ended. The lease is still
                // returned below, on the same path as every other
                // outcome.
                if let Some(tx) = tx.as_ref() {
                    let _ = tx.blocking_send(Ok(stream_error_event(rt, &e)));
                    let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
                }
                Err(e)
            }
        }
    };
    match &outcome {
        Ok(out) => {
            let result = if out.cancelled {
                WorkloadOutcome::Cancelled
            } else if out.finished {
                WorkloadOutcome::Completed
            } else {
                WorkloadOutcome::Failed("generation ended without finishing".to_string())
            };
            rt.complete_lease(lease, result);
            rt.record_generation_timing(&out.timing);
        }
        Err(e) => {
            rt.complete_lease(lease, WorkloadOutcome::Failed(e.to_string()));
            rt.record_error();
            let message = crate::errors::redact_paths(&e.to_string(), &rt.redact_paths());
            rt.record_diagnostic_error(&message);
        }
    }
    outcome
}

pub async fn completions(
    State(rt): State<SharedRuntime>,
    ApiJson(body): ApiJson<CompletionRequestBody>,
) -> Result<Response, ApiError> {
    rt.record_request();
    let mut req = GenerationRequest {
        prompt: body.prompt.clone(),
        ..Default::default()
    };
    sampling(&mut req, &body.sampling);
    run_generation(
        rt,
        body.model.clone(),
        req,
        StreamKind::Completion,
        body.stream,
    )
    .await
}

pub async fn chat_completions(
    State(rt): State<SharedRuntime>,
    ApiJson(body): ApiJson<ChatCompletionRequestBody>,
) -> Result<Response, ApiError> {
    rt.record_request();
    let mut messages = Vec::with_capacity(body.messages.len());
    for turn in &body.messages {
        let role = parse_chat_role(&turn.role)?;
        messages.push(ChatMessage::new(role, turn.content.clone()));
    }
    let mut req = GenerationRequest {
        chat_messages: messages,
        ..Default::default()
    };
    sampling(&mut req, &body.sampling);
    run_generation(rt, body.model.clone(), req, StreamKind::Chat, body.stream).await
}
