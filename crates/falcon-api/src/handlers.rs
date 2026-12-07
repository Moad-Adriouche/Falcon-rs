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
use falcon_inference::tool_calls::{ToolChoice, ToolDefinition};
use falcon_inference::{inject_tools, parse_tool_calls, validate_request};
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
    ChatCompletionRequestBody, CompletionRequestBody, CreateKeyRequestBody, LoadRequestBody,
    ResponseFormatBody, UnloadRequestBody,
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

/// Admin endpoints (D-06) need `Authorization: Bearer <token>`,
/// or a live API key from the key store (same admin rights).
fn require_admin(rt: &Runtime, headers: &HeaderMap) -> Result<(), ApiError> {
    let given = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("");
    if rt.is_admin(given) {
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

/// List API keys (metadata only, never hashes or secrets).
/// Admin auth, same as the load/unload endpoints.
pub async fn list_keys(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    if let Err(e) = require_admin(&rt, &headers) {
        rt.record_error();
        return Err(e);
    }
    let store = crate::apikeys::load(&crate::apikeys::keys_path()).map_err(|e| {
        rt.record_error();
        falcon_err(&rt, e)
    })?;
    let keys: Vec<Value> = store
        .keys
        .iter()
        .map(crate::apikeys::public_metadata)
        .collect();
    Ok(Json(json!({
        "object": "list",
        "data": keys,
    })))
}

/// Create an API key. Returns the secret once: the caller must
/// copy it now, it is never shown again. Admin auth.
pub async fn create_key(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<CreateKeyRequestBody>,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    if let Err(e) = require_admin(&rt, &headers) {
        rt.record_error();
        return Err(e);
    }
    let (entry, secret) =
        crate::apikeys::create(&crate::apikeys::keys_path(), &body.name, body.expires_days)
            .map_err(|e| {
                rt.record_error();
                falcon_err(&rt, e)
            })?;
    let mut out = crate::apikeys::public_metadata(&entry);
    out["secret"] = json!(secret);
    Ok(Json(out))
}

/// Revoke an API key by id or prefix. The record stays, marked
/// revoked. Admin auth.
pub async fn revoke_key(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    if let Err(e) = require_admin(&rt, &headers) {
        rt.record_error();
        return Err(e);
    }
    let entry = crate::apikeys::revoke(&crate::apikeys::keys_path(), &id).map_err(|e| {
        rt.record_error();
        falcon_err(&rt, e)
    })?;
    Ok(Json(crate::apikeys::public_metadata(&entry)))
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

/// Validate `response_format`: only `{"type": "json_object"}` is
/// supported. Returns true when JSON mode is on.
fn json_mode(format: Option<&ResponseFormatBody>) -> Result<bool, ApiError> {
    match format {
        None => Ok(false),
        Some(f) if f.kind == "json_object" => Ok(true),
        Some(f) => Err(ApiError::bad_request(format!(
            "unsupported response_format type '{}': only 'json_object' is supported",
            f.kind
        ))),
    }
}

/// Validate the tools and choice for a chat request. Returns the
/// tools and the effective choice when tool calling is active,
/// else `None` (no tools, or an explicit "none" choice).
fn active_tools(
    tools: Option<Vec<ToolDefinition>>,
    choice: Option<ToolChoice>,
) -> Result<Option<(Vec<ToolDefinition>, ToolChoice)>, ApiError> {
    let tools = match tools {
        Some(t) if !t.is_empty() => t,
        _ => {
            // A choice without tools is a client error, except
            // "none", which simply means no tools.
            if let Some(c) = &choice {
                if !c.is_none() {
                    return Err(ApiError::bad_request(
                        "tool_choice needs tools: send a tools list with the choice",
                    ));
                }
            }
            return Ok(None);
        }
    };
    for tool in &tools {
        if tool.kind != "function" {
            return Err(ApiError::bad_request(format!(
                "unsupported tool type '{}': only 'function' tools are supported",
                tool.kind
            )));
        }
        if tool.function.name.trim().is_empty() {
            return Err(ApiError::bad_request(
                "tool function name must not be empty",
            ));
        }
    }
    let choice = choice.unwrap_or(ToolChoice::Simple("auto".to_string()));
    match &choice {
        ToolChoice::Simple(s) if s == "auto" || s == "none" => {}
        ToolChoice::Simple(s) => {
            return Err(ApiError::bad_request(format!(
                "unsupported tool_choice '{s}': expected 'auto' or 'none'"
            )));
        }
        ToolChoice::Named { kind, function } => {
            if kind != "function" {
                return Err(ApiError::bad_request(format!(
                    "unsupported tool_choice type '{kind}': only 'function' is supported"
                )));
            }
            if !tools.iter().any(|t| t.function.name == function.name) {
                return Err(ApiError::bad_request(format!(
                    "tool_choice names unknown tool '{}'",
                    function.name
                )));
            }
        }
    }
    if choice.is_none() {
        return Ok(None);
    }
    Ok(Some((tools, choice)))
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
    parse_tools: bool,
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
    let mut finish_reason = if outcome.finished {
        Value::String("stop".to_string())
    } else if outcome.cancelled {
        Value::String("cancelled".to_string())
    } else {
        Value::Null
    };
    // Tool calling is prompt-based: parse the calls out of the
    // assistant text and shape the message the OpenAI way. The
    // call markup is stripped from the content; when nothing is
    // left, the content is null. No tool is ever executed here.
    let mut message_text = outcome.text.clone();
    let mut tool_calls_json: Option<Value> = None;
    if kind == StreamKind::Chat && parse_tools {
        let (calls, rest) = parse_tool_calls(&outcome.text);
        if !calls.is_empty() {
            finish_reason = Value::String("tool_calls".to_string());
            message_text = rest;
            tool_calls_json = Some(json!(
                calls
                    .iter()
                    .map(|c| {
                        json!({
                            "id": rt.next_id("call"),
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": c.arguments_json(),
                            },
                        })
                    })
                    .collect::<Vec<_>>()
            ));
        }
    }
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
        StreamKind::Chat => {
            let mut message = json!({
                "role": "assistant",
                "content": if message_text.is_empty() {
                    Value::Null
                } else {
                    Value::String(message_text)
                },
            });
            if let Some(calls) = tool_calls_json {
                message["tool_calls"] = calls;
            }
            json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "message": message,
                    "index": 0,
                    "finish_reason": finish_reason,
                }],
                "usage": usage,
            })
        }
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
    let started_at = std::time::Instant::now();
    let started_unix = falcon_history::now_unix();
    let data_dir = falcon_core::config::default_data_dir();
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
            // Run history: best effort, never fails the request.
            let mut record = falcon_history::RunRecord::new("api", model);
            record.started_unix = started_unix;
            record.prompt_tokens = out.prompt_tokens;
            record.generated_tokens = out.tokens_generated;
            record.tokens_per_sec = out.timing.tokens_per_second().map(|t| t as f32);
            record.duration_ms = out.timing.total.as_millis() as u64;
            record.outcome = if out.cancelled {
                "cancelled".to_string()
            } else if out.finished {
                "completed".to_string()
            } else {
                "unfinished".to_string()
            };
            if let Err(e) = falcon_history::record_run(&data_dir, &record) {
                tracing::warn!("failed to record api run: {e}");
            }
        }
        Err(e) => {
            rt.complete_lease(lease, WorkloadOutcome::Failed(e.to_string()));
            rt.record_error();
            let message = crate::errors::redact_paths(&e.to_string(), &rt.redact_paths());
            rt.record_diagnostic_error(&message);
            let mut record = falcon_history::RunRecord::new("api", model);
            record.started_unix = started_unix;
            record.duration_ms = started_at.elapsed().as_millis() as u64;
            record.outcome = "error".to_string();
            record.error = Some(message);
            if let Err(e) = falcon_history::record_run(&data_dir, &record) {
                tracing::warn!("failed to record api run: {e}");
            }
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
    req.json_mode = json_mode(body.response_format.as_ref())?;
    sampling(&mut req, &body.sampling);
    run_generation(
        rt,
        body.model.clone(),
        req,
        StreamKind::Completion,
        body.stream,
        false,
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
    req.json_mode = json_mode(body.response_format.as_ref())?;
    sampling(&mut req, &body.sampling);
    let mut parse_tools = false;
    if let Some((tools, choice)) = active_tools(body.tools, body.tool_choice)? {
        if body.stream {
            return Err(ApiError::bad_request(
                "tool calling is not supported with streaming; send stream: false",
            ));
        }
        inject_tools(&mut req.chat_messages, &tools, &choice);
        parse_tools = true;
    }
    run_generation(
        rt,
        body.model.clone(),
        req,
        StreamKind::Chat,
        body.stream,
        parse_tools,
    )
    .await
}

/// `POST /v1/embeddings`: one L2-normalised vector per input
/// text, OpenAI shape. No scheduler admission: the model is
/// already loaded, and the call runs on a blocking thread holding
/// the engine lock, so it serialises with generations. Uses the
/// loaded model; any other name, or no loaded model, is a 409
/// like the completion endpoints.
pub async fn embeddings(
    State(rt): State<SharedRuntime>,
    ApiJson(body): ApiJson<crate::types::EmbeddingRequestBody>,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    let loaded = rt.loaded_model().ok_or_else(|| {
        ApiError::conflict("no model is loaded; load one first with POST /models/load")
    })?;
    if loaded.name != body.model {
        return Err(ApiError::conflict(format!(
            "model '{}' is not loaded; the loaded model is '{}'",
            body.model, loaded.name
        )));
    }
    let texts = body.input.into_vec();
    if texts.is_empty() {
        rt.record_error();
        return Err(ApiError::bad_request("input must not be empty"));
    }
    if texts.iter().any(|t| t.trim().is_empty()) {
        rt.record_error();
        return Err(ApiError::bad_request("input texts must not be empty"));
    }
    let model_name = body.model.clone();
    let rt2 = rt.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut engine = rt2.engine();
        engine.embed(&texts)
    })
    .await
    .map_err(|e| ApiError::internal(format!("embedding task failed: {e}")))?;
    let result = match result {
        Ok(result) => result,
        Err(e) => {
            rt.record_error();
            return Err(falcon_err(&rt, e));
        }
    };
    let data: Vec<Value> = result
        .vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| {
            json!({
                "object": "embedding",
                "index": index,
                "embedding": embedding,
            })
        })
        .collect();
    Ok(Json(json!({
        "object": "list",
        "data": data,
        "model": model_name,
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "total_tokens": result.prompt_tokens,
        },
    })))
}
