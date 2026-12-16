//! HTTP handlers. Generation never runs on a Tokio worker: the
//! handler admits the workload through the scheduler, then the
//! generation runs on a blocking thread holding the engine lock
//! for the whole drain, and the lease is returned by that same
//! task on every path out, so a lease is never left held.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{ConnectInfo, FromRequest, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use falcon_backends::{
    CancellationToken, ChatMessage, ChatRole, FinishReason, GenerationEvent, GenerationRequest,
    GenerationStream, StreamPoll,
};
use falcon_core::FalconError;
use falcon_core::config::{MissionConfig, MissionPriority};
use falcon_core::locking::LockRecover;
use falcon_inference::tool_calls::parse_tool_calls_offered;
use falcon_inference::tool_calls::{ToolChoice, ToolDefinition};
use falcon_inference::{
    DelegationGuard, delegate_tool, inject_tools, parse_tool_calls, validate_request,
};
use falcon_memory::{MemorySnapshot, RamBudget};
use falcon_scheduler::{Admission, Priority, Workload, WorkloadOutcome};
use falcon_telemetry::{BackendTimings, GenerationTiming, WaitTimer};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::sync::mpsc::Sender;
use tokio_stream::wrappers::ReceiverStream;

use crate::errors::ApiError;
use crate::state::{LoadOptions, Runtime, embed_estimate_inputs, estimate_inputs};
use crate::streaming::{StreamKind, StreamOutcome, drain_to_sse};
use crate::types::{
    ChatCompletionRequestBody, CompletionRequestBody, CreateKeyRequestBody, LoadRequestBody,
    MAX_BODY_BYTES, MAX_CONTEXT_TOKENS, MAX_DIMENSIONS, MAX_EXPIRES_DAYS, MAX_GPU_LAYERS,
    MAX_LOGIT_BIAS_ENTRIES, MAX_MAX_TOKENS, MAX_MESSAGES, MAX_QUEUE_WAIT_SECS, MAX_REPEAT_PENALTY,
    MAX_STOP_SEQUENCE_BYTES, MAX_STOP_SEQUENCES, MAX_TIMEOUT_SECS, MAX_TOOLS, MAX_TOP_LOGPROBS,
    ResponseFormatBody, SamplingBody, UnloadRequestBody, validate_cache_type,
};

pub type SharedRuntime = Arc<Runtime>;

/// JSON extractor that fails with a JSON error body, like every
/// other failure in this API, instead of axum's default text.
///
/// The body is read with an explicit `MAX_BODY_BYTES` cap
/// here, in the extractor every JSON endpoint shares, instead
/// of a `DefaultBodyLimit` layer on the router: the cap then
/// cannot be lost by a route added without the layer, and a
/// body over the cap is a 413 naming the limit rather than
/// axum's plain-text rejection. 8 MiB leaves room for a long
/// prompt or chat history while bounding what one request can
/// make the server buffer before validation runs.
pub struct ApiJson<T>(pub T);

impl<T, S> FromRequest<S> for ApiJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, _state: &S) -> Result<Self, Self::Rejection> {
        let bytes = axum::body::to_bytes(req.into_body(), MAX_BODY_BYTES)
            .await
            .map_err(|e| {
                // to_bytes fails when the body passes the cap
                // (and, rarely, when the connection drops
                // mid-body). Only the cap is the client's
                // fault to fix, so only it gets the 413.
                if e.to_string().contains("length limit") {
                    ApiError::new(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "invalid_request_error",
                        "body_too_large",
                        format!(
                            "request body is too large: at most {MAX_BODY_BYTES} bytes (8 MiB)"
                        ),
                    )
                } else {
                    ApiError::bad_request("request body could not be read")
                }
            })?;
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

/// The token from an `Authorization: Bearer <token>` header.
/// The scheme is case-insensitive (RFC 9110: auth schemes are),
/// so `bearer` and `BEARER` work like `Bearer`; the token
/// itself is compared exactly, later, by the caller. Anything
/// that is not a bearer header yields an empty token, which
/// never matches.
fn bearer_token(headers: &HeaderMap) -> &str {
    let Some(value) = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return "";
    };
    let Some((scheme, token)) = value.split_once(' ') else {
        return "";
    };
    if scheme.eq_ignore_ascii_case("bearer") {
        token.trim()
    } else {
        ""
    }
}

/// Admin endpoints (D-06) need `Authorization: Bearer <token>`,
/// or a live API key from the key store (same admin rights).
fn require_admin(rt: &Runtime, headers: &HeaderMap) -> Result<(), ApiError> {
    if rt.is_admin(bearer_token(headers)) {
        Ok(())
    } else {
        Err(ApiError::unauthorized(
            "admin endpoints need a bearer token; see the server startup log",
        ))
    }
}

/// Info endpoints (`/hardware`, `/runtime`, `/metrics`) carry
/// machine and orchestration state, so they are not open to
/// the network: loopback peers pass without a credential
/// (the GUI backend calls them that way), anyone else needs
/// a valid bearer credential of either scope. A missing peer
/// address means an in-process caller, which is local by
/// construction; the real server always sets it.
fn require_info_access(
    rt: &Runtime,
    headers: &HeaderMap,
    peer: Option<SocketAddr>,
    keys_path: Option<&std::path::Path>,
) -> Result<(), ApiError> {
    let loopback = peer.map(|addr| addr.ip().is_loopback()).unwrap_or(true);
    let authenticated = match keys_path {
        Some(path) => {
            crate::apikeys::authenticate_at(path, rt.admin_token(), bearer_token(headers)).is_some()
        }
        None => rt.is_authenticated(bearer_token(headers)),
    };
    if loopback || authenticated {
        Ok(())
    } else {
        Err(ApiError::unauthorized(
            "this endpoint needs a bearer credential from non-loopback addresses",
        ))
    }
}

/// Peer address extractor: `Some` on a real socket (the
/// server sets connect info), `None` for in-process callers.
pub struct PeerAddr(pub Option<SocketAddr>);

impl<S> axum::extract::FromRequestParts<S> for PeerAddr
where
    S: Send + Sync,
{
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        _state: &S,
    ) -> Result<Self, Self::Rejection> {
        Ok(PeerAddr(
            parts
                .extensions
                .get::<ConnectInfo<SocketAddr>>()
                .map(|info| info.0),
        ))
    }
}

/// Key store path the router resolved, for info-endpoint
/// auth against the same store the route guard used.
pub struct KeysPath(pub Option<std::path::PathBuf>);

impl<S> axum::extract::FromRequestParts<S> for KeysPath
where
    S: Send + Sync,
{
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        _state: &S,
    ) -> Result<Self, Self::Rejection> {
        Ok(KeysPath(
            parts
                .extensions
                .get::<std::sync::Arc<std::path::PathBuf>>()
                .map(|path| (**path).clone()),
        ))
    }
}

/// Turn an admin handler's result into a response, adding the
/// `WWW-Authenticate: Bearer` challenge a 401 must carry
/// (RFC 9110) so clients know how to authenticate. The header
/// lives here rather than in `ApiError` because only the admin
/// endpoints authenticate this way.
fn admin_response(result: Result<Json<Value>, ApiError>) -> Result<Json<Value>, Response> {
    result.map_err(|err| {
        let mut response = err.into_response();
        if response.status() == StatusCode::UNAUTHORIZED {
            response.headers_mut().insert(
                axum::http::header::WWW_AUTHENTICATE,
                axum::http::HeaderValue::from_static("Bearer"),
            );
        }
        response
    })
}

/// Cancels a generation when the handler future holding it is
/// dropped. That drop is how a client disconnect reaches a
/// non-streaming handler: axum drops the future while it waits
/// on `spawn_blocking`, and without this guard the blocking
/// task would generate to completion for nobody, holding the
/// engine lock and the scheduler lease the whole time. With
/// it, the token fires on drop, the drain stops at its next
/// poll slice, and the blocking task returns the lease
/// promptly. Disarm it once the work has finished normally,
/// so a completed request is not marked cancelled.
struct CancelOnDrop {
    token: CancellationToken,
    armed: bool,
}

impl CancelOnDrop {
    fn new(token: CancellationToken) -> Self {
        CancelOnDrop { token, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.cancel();
        }
    }
}

/// The same idea for a workload that admission has not
/// admitted yet (the eviction wait in `admit`): dropping the
/// handler future must still cancel the workload, or its
/// scheduler entry is left behind with nobody to clean it up.
struct CancelWorkloadOnDrop {
    rt: SharedRuntime,
    id: falcon_scheduler::WorkloadId,
    armed: bool,
}

impl CancelWorkloadOnDrop {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelWorkloadOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.rt.cancel_workload(self.id);
        }
    }
}

fn falcon_err(rt: &Runtime, err: FalconError) -> ApiError {
    ApiError::from_falcon(err, &rt.redact_paths())
}

/// Record a failure in `/metrics`, but only when it is the
/// server's fault (5xx). A 4xx refusal (bad request, unknown
/// model, busy model, failed auth) is the client being told
/// no, not a server error. Each failure is recorded at exactly
/// one place: the handler that turns it into a response, or
/// `run_stream_blocking` for generation failures.
fn record_failure(rt: &Runtime, err: &ApiError) {
    if err.status().is_server_error() {
        rt.record_error();
    }
}

/// Map a `FalconError` to an API error and record it under the
/// same rule as `record_failure`.
fn falcon_failure(rt: &Runtime, err: FalconError) -> ApiError {
    let api_err = falcon_err(rt, err);
    record_failure(rt, &api_err);
    api_err
}

/// A 400 for a numeric field outside its bound. The message
/// names the field, the value sent, and the bound, so the
/// client can fix the request without guessing.
fn out_of_range(field: &str, value: impl std::fmt::Display, bound: &str) -> ApiError {
    ApiError::bad_request(format!("{field} {value} is out of range ({bound})"))
}

/// Check a finite float field against its range. The range
/// check alone rejects NaN and infinity, which JSON numbers
/// like 1e999 deserialize to.
fn check_float(
    field: &str,
    value: f32,
    range: std::ops::RangeInclusive<f32>,
) -> Result<(), ApiError> {
    if range.contains(&value) {
        Ok(())
    } else {
        Err(out_of_range(
            field,
            value,
            &format!("{} to {}", range.start(), range.end()),
        ))
    }
}

/// Validate every numeric field of a sampling body before any
/// of it is merged or admitted. This runs ahead of the loaded
/// model check, so an absurd value is a 400 even when no model
/// is loaded, and ahead of admission, so it can never hold a
/// lease or reach the engine. `validate_request` in
/// falcon-inference checks the merged request again.
fn validate_sampling_body(body: &SamplingBody) -> Result<(), ApiError> {
    if let Some(n) = body.max_tokens {
        if !(1..=MAX_MAX_TOKENS).contains(&n) {
            return Err(out_of_range(
                "max_tokens",
                n,
                &format!("1 to {MAX_MAX_TOKENS}"),
            ));
        }
    }
    if let Some(n) = body.max_completion_tokens {
        if !(1..=MAX_MAX_TOKENS).contains(&n) {
            return Err(out_of_range(
                "max_completion_tokens",
                n,
                &format!("1 to {MAX_MAX_TOKENS}"),
            ));
        }
    }
    if let Some(t) = body.temperature {
        check_float("temperature", t, 0.0..=2.0)?;
    }
    if let Some(k) = body.top_k {
        if !(0..=100).contains(&k) {
            return Err(out_of_range("top_k", k, "0 to 100"));
        }
    }
    if let Some(p) = body.top_p {
        // (0.0, 1.0]: the lower bound is exclusive.
        if !(p > 0.0 && p <= 1.0) {
            return Err(out_of_range("top_p", p, "greater than 0.0, at most 1.0"));
        }
    }
    if let Some(r) = body.repeat_penalty {
        if !(r > 0.0 && r <= MAX_REPEAT_PENALTY) {
            return Err(out_of_range(
                "repeat_penalty",
                r,
                &format!("greater than 0.0, at most {MAX_REPEAT_PENALTY}"),
            ));
        }
    }
    if let Some(p) = body.min_p {
        check_float("min_p", p, 0.0..=1.0)?;
    }
    // seed: any u64 is valid, the type is the bound.
    if let Some(p) = body.presence_penalty {
        check_float("presence_penalty", p, -2.0..=2.0)?;
    }
    if let Some(p) = body.frequency_penalty {
        check_float("frequency_penalty", p, -2.0..=2.0)?;
    }
    if let Some(secs) = body.timeout_secs {
        // The wedge this prevents: the drain computes
        // Instant::now() + timeout while holding the engine
        // lock, and an overflow there panics, poisons the
        // mutex, and leaks the lease.
        if !(1..=MAX_TIMEOUT_SECS).contains(&secs) {
            return Err(out_of_range(
                "timeout_secs",
                secs,
                &format!("1 to {MAX_TIMEOUT_SECS}"),
            ));
        }
    }
    if let Some(secs) = body.queue_wait_secs {
        if secs > MAX_QUEUE_WAIT_SECS {
            return Err(out_of_range(
                "queue_wait_secs",
                secs,
                &format!("0 to {MAX_QUEUE_WAIT_SECS}"),
            ));
        }
    }
    if let Some(n) = body.top_logprobs {
        if n > MAX_TOP_LOGPROBS {
            return Err(out_of_range(
                "top_logprobs",
                n,
                &format!("0 to {MAX_TOP_LOGPROBS}"),
            ));
        }
        if n > 0 {
            return Err(ApiError::bad_request(
                "top_logprobs is not supported: logprobs are not returned; \
                 omit top_logprobs or send 0",
            ));
        }
    }
    if let Some(logprobs) = &body.logprobs {
        // The defaults are accepted: false (chat) and 0
        // (completions). Anything asking for logprobs back is
        // refused, streaming or not, because no per-token
        // logprob reaches this layer: the sampler returns a
        // token, not a distribution. Silently serving the
        // request without logprobs would break the client's
        // expectations without telling it, the same failure
        // shape `n` and image parts already refuse.
        let is_default = match logprobs {
            Value::Bool(false) => true,
            Value::Number(n) => n.as_f64() == Some(0.0),
            Value::Null => true,
            _ => false,
        };
        if !is_default {
            return Err(ApiError::bad_request(
                "logprobs is not supported: logprobs are not returned; \
                 omit logprobs or send false",
            ));
        }
    }
    if let Some(stop) = &body.stop {
        // Every generated token is matched against every stop
        // sequence, and the drain holds back a tail as long as
        // the longest one, so both the count and each length
        // are capped. The error names the field, like the
        // numeric bounds above.
        let sequences = match stop {
            crate::types::StopSequences::One(s) => std::slice::from_ref(s),
            crate::types::StopSequences::Many(v) => v.as_slice(),
        };
        if sequences.len() > MAX_STOP_SEQUENCES {
            return Err(out_of_range(
                "stop",
                format!("{} sequences", sequences.len()),
                &format!("at most {MAX_STOP_SEQUENCES} sequences"),
            ));
        }
        for sequence in sequences {
            if sequence.len() > MAX_STOP_SEQUENCE_BYTES {
                return Err(out_of_range(
                    "stop",
                    format!("a {} byte sequence", sequence.len()),
                    &format!("at most {MAX_STOP_SEQUENCE_BYTES} bytes each"),
                ));
            }
        }
    }
    if let Some(bias) = &body.logit_bias {
        // Shape and range are checked first, so no field is
        // an unbounded numeric input. Then any non-zero bias
        // is refused: nothing threads a logit bias to the
        // sampler, and silently generating without it would
        // pretend the request was honoured. An empty object
        // and all-zero entries are the default and pass.
        let entries = bias.as_object().ok_or_else(|| {
            ApiError::bad_request("logit_bias must be an object of token id to bias")
        })?;
        if entries.len() > MAX_LOGIT_BIAS_ENTRIES {
            return Err(out_of_range(
                "logit_bias",
                format!("{} entries", entries.len()),
                &format!("at most {MAX_LOGIT_BIAS_ENTRIES} entries"),
            ));
        }
        for (token, value) in entries {
            let value = value.as_f64().ok_or_else(|| {
                ApiError::bad_request(format!("logit_bias['{token}'] must be a number"))
            })?;
            if !(-100.0..=100.0).contains(&value) {
                return Err(out_of_range(
                    &format!("logit_bias['{token}']"),
                    value,
                    "-100 to 100",
                ));
            }
            if value != 0.0 {
                return Err(ApiError::bad_request(
                    "logit_bias is not supported: logit biases are not applied \
                     to the sampler; omit logit_bias or send only zero biases",
                ));
            }
        }
    }
    Ok(())
}

/// Validate the merged sampling values, so a bad server
/// default from `[api.sampling]` is also a clear 400 instead
/// of reaching the sampler. Body values were already checked
/// by `validate_sampling_body` under their own names.
fn validate_merged_sampling(req: &GenerationRequest) -> Result<(), ApiError> {
    if !(1..=MAX_MAX_TOKENS).contains(&req.max_tokens) {
        return Err(out_of_range(
            "max_tokens",
            req.max_tokens,
            &format!("1 to {MAX_MAX_TOKENS}"),
        ));
    }
    check_float("temperature", req.temperature, 0.0..=2.0)?;
    if !(0..=100).contains(&req.top_k) {
        return Err(out_of_range("top_k", req.top_k, "0 to 100"));
    }
    if !(req.top_p > 0.0 && req.top_p <= 1.0) {
        return Err(out_of_range(
            "top_p",
            req.top_p,
            "greater than 0.0, at most 1.0",
        ));
    }
    if !(req.repeat_penalty > 0.0 && req.repeat_penalty <= MAX_REPEAT_PENALTY) {
        return Err(out_of_range(
            "repeat_penalty",
            req.repeat_penalty,
            &format!("greater than 0.0, at most {MAX_REPEAT_PENALTY}"),
        ));
    }
    check_float("min_p", req.min_p, 0.0..=1.0)?;
    check_float("presence_penalty", req.presence_penalty, -2.0..=2.0)?;
    check_float("frequency_penalty", req.frequency_penalty, -2.0..=2.0)?;
    Ok(())
}

/// Validate a load context against the absolute cap and, when
/// the GGUF header carries one, the model's own
/// `context_length`. `None` means the header did not say, so
/// only the absolute cap applies.
fn validate_context_tokens(context: u32, model_context: Option<u32>) -> Result<(), ApiError> {
    if !(1..=MAX_CONTEXT_TOKENS).contains(&context) {
        return Err(out_of_range(
            "context_tokens",
            context,
            &format!("1 to {MAX_CONTEXT_TOKENS}"),
        ));
    }
    if let Some(limit) = model_context.filter(|limit| *limit > 0) {
        if context > limit {
            return Err(ApiError::bad_request(format!(
                "context_tokens {context} exceeds this model's context_length ({limit})"
            )));
        }
    }
    Ok(())
}

/// Validate a key expiry before it reaches the store, where
/// `days * 86_400` on an unbounded value overflows.
fn validate_expires_days(expires_days: Option<i64>) -> Result<(), ApiError> {
    if let Some(days) = expires_days {
        if !(1..=MAX_EXPIRES_DAYS).contains(&days) {
            return Err(out_of_range(
                "expires_days",
                days,
                &format!("1 to {MAX_EXPIRES_DAYS}, or omit for no expiry"),
            ));
        }
    }
    Ok(())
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

/// One model in the OpenAI model-object shape, shared by
/// the list and single-model endpoints so both always agree.
/// A loaded model also carries its context and requested
/// load options; cache types apply at context creation
/// (see `LoadOptions`).
fn model_json(rt: &Runtime, name: &str, state: &str) -> Value {
    let mut model = json!({
        "id": name,
        "object": "model",
        "owned_by": "falcon",
        "state": state,
    });
    if let Some(loaded) = rt.loaded_named(name) {
        model["backend"] = json!(loaded.backend.as_str());
        model["context_tokens"] = json!(loaded.context_tokens);
        model["cache_type_k"] = json!(loaded.load_options.cache_type_k);
        model["cache_type_v"] = json!(loaded.load_options.cache_type_v);
        model["cache_type_applied"] = json!(true);
        model["flash_attn"] = json!(loaded.load_options.flash_attn);
    }
    model
}

pub async fn list_models(State(rt): State<SharedRuntime>) -> Json<Value> {
    rt.record_request();
    let models: Vec<Value> = rt
        .list_models()
        .into_iter()
        .map(|(name, state)| {
            // The list keeps its original shape exactly;
            // load-option detail rides on the single-model
            // endpoint and /runtime, not on every list entry.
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

/// `GET /v1/models/{id}`: one model, same shape as a list
/// entry plus loaded detail when it is loaded. An unknown
/// id is the same 404 shape as loading an unknown model.
pub async fn get_model(
    State(rt): State<SharedRuntime>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    match rt.list_models().into_iter().find(|(name, _)| name == &id) {
        Some((name, state)) => Ok(Json(model_json(&rt, &name, state))),
        None => Err(ApiError::not_found(format!("unknown model '{id}'"))),
    }
}

pub async fn load_model(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<LoadRequestBody>,
) -> Result<Json<Value>, Response> {
    admin_response(load_model_inner(rt, headers, body).await)
}

async fn load_model_inner(
    rt: SharedRuntime,
    headers: HeaderMap,
    body: LoadRequestBody,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    require_admin(&rt, &headers)?;
    let context = body.context_tokens.unwrap_or(4096);
    // Bound the numbers before the estimate or the backend
    // sees them: an absurd context inflates the KV estimate,
    // and one past the model's trained window cannot work.
    // The model's context_length is known here when the file
    // resolves and its header carries it; an unknown model
    // falls through to the load, which answers 404.
    let model_context = rt
        .resolve_model(&body.model)
        .and_then(|path| falcon_models::read_metadata(&path).ok())
        .and_then(|meta| meta.context_length);
    validate_context_tokens(context, model_context)?;
    if let Some(layers) = body.gpu_layers {
        if layers > MAX_GPU_LAYERS {
            return Err(out_of_range(
                "gpu_layers",
                layers,
                &format!("0 to {MAX_GPU_LAYERS}"),
            ));
        }
    }
    // Cache types are validated (and canonicalised) before
    // the load starts, so a bad value is a 400 that never
    // disturbs a loaded model. The state layer validates
    // again for its other callers.
    let load_options = LoadOptions {
        cache_type_k: validate_cache_type("cache_type_k", body.cache_type_k.as_deref())
            .map_err(ApiError::bad_request)?,
        cache_type_v: validate_cache_type("cache_type_v", body.cache_type_v.as_deref())
            .map_err(ApiError::bad_request)?,
        flash_attn: body.flash_attn,
    };
    let name = body.model.clone();
    let rt2 = rt.clone();
    let options = load_options.clone();
    let loaded = tokio::task::spawn_blocking(move || {
        rt2.load_model_with_options(&name, context, body.gpu_layers, options)
    })
    .await
    .map_err(|e| {
        rt.record_error();
        ApiError::internal(format!("load task failed: {e}"))
    })?;
    match loaded {
        Ok(backend) => Ok(Json(json!({
            "model": body.model,
            "backend": backend.as_str(),
            "state": "loaded",
            "context_tokens": context,
            // Echo what was requested. Cache types apply at
            // context creation on first generation (see
            // LoadOptions); flash_attn is the model's
            // generation default from now on.
            "cache_type_k": load_options.cache_type_k,
            "cache_type_v": load_options.cache_type_v,
            "cache_type_applied": true,
            "flash_attn": load_options.flash_attn,
        }))),
        Err(e) => Err(falcon_failure(&rt, e)),
    }
}

pub async fn unload_model(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<UnloadRequestBody>,
) -> Result<Json<Value>, Response> {
    admin_response(unload_model_inner(rt, headers, body).await)
}

async fn unload_model_inner(
    rt: SharedRuntime,
    headers: HeaderMap,
    body: UnloadRequestBody,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    require_admin(&rt, &headers)?;
    let name = body.model.clone();
    let rt2 = rt.clone();
    let unloaded = tokio::task::spawn_blocking(move || rt2.unload_model(&name))
        .await
        .map_err(|e| {
            rt.record_error();
            ApiError::internal(format!("unload task failed: {e}"))
        })?;
    match unloaded {
        Ok(()) => Ok(Json(json!({
            "model": body.model,
            "state": "unloaded",
        }))),
        Err(e) => Err(falcon_failure(&rt, e)),
    }
}

/// List API keys (metadata only, never hashes or secrets).
/// Admin auth, same as the load/unload endpoints.
pub async fn list_keys(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
) -> Result<Json<Value>, Response> {
    admin_response(list_keys_inner(rt, headers).await)
}

async fn list_keys_inner(rt: SharedRuntime, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    require_admin(&rt, &headers)?;
    let store =
        crate::apikeys::load(&crate::apikeys::keys_path()).map_err(|e| falcon_failure(&rt, e))?;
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
) -> Result<Json<Value>, Response> {
    admin_response(create_key_inner(rt, headers, body).await)
}

async fn create_key_inner(
    rt: SharedRuntime,
    headers: HeaderMap,
    body: CreateKeyRequestBody,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    require_admin(&rt, &headers)?;
    validate_expires_days(body.expires_days)?;
    let scope = match body.scope.as_deref() {
        None => crate::apikeys::KeyScope::Admin,
        Some(text) => crate::apikeys::KeyScope::parse(text).ok_or_else(|| {
            ApiError::bad_request(format!("scope must be \"admin\" or \"chat\", got {text:?}"))
        })?,
    };
    let (entry, secret) = crate::apikeys::create_scoped(
        &crate::apikeys::keys_path(),
        &body.name,
        body.expires_days,
        scope,
    )
    .map_err(|e| falcon_failure(&rt, e))?;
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
) -> Result<Json<Value>, Response> {
    admin_response(revoke_key_inner(rt, headers, id).await)
}

async fn revoke_key_inner(
    rt: SharedRuntime,
    headers: HeaderMap,
    id: String,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    require_admin(&rt, &headers)?;
    let entry = crate::apikeys::revoke(&crate::apikeys::keys_path(), &id)
        .map_err(|e| falcon_failure(&rt, e))?;
    Ok(Json(crate::apikeys::public_metadata(&entry)))
}

pub async fn hardware(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    peer: PeerAddr,
    keys: KeysPath,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    require_info_access(&rt, &headers, peer.0, keys.0.as_deref())?;
    serde_json::to_value(&rt.hardware)
        .map(Json)
        .map_err(|e| ApiError::internal(format!("failed to render hardware: {e}")))
}

pub async fn runtime_info(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    peer: PeerAddr,
    keys: KeysPath,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    require_info_access(&rt, &headers, peer.0, keys.0.as_deref())?;
    let snapshot = MemorySnapshot::from_profile(&rt.hardware);
    let budget = RamBudget::from_snapshot(&snapshot, &rt.config.memory);
    let scheduler = rt.scheduler_status();
    let loaded = rt.loaded_model().map(|l| {
        json!({
            "name": l.name,
            "backend": l.backend.as_str(),
            "context_tokens": l.context_tokens,
            // Requested load options, echoed as stored.
            // Cache types apply at context creation.
            "cache_type_k": l.load_options.cache_type_k,
            "cache_type_v": l.load_options.cache_type_v,
            "cache_type_applied": true,
            "flash_attn": l.load_options.flash_attn,
        })
    });
    let missions: Vec<Value> = rt
        .mission_infos()
        .into_iter()
        .map(|m| {
            json!({
                "name": m.name,
                "model": m.model,
                "role": m.role,
                "state": m.state,
                "can_delegate_to": m.can_delegate_to,
                "priority": m.priority,
            })
        })
        .collect();
    Ok(Json(json!({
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
        "ram": {
            "reserved_bytes": rt.memory_reserved_bytes(),
            "usable_bytes": budget.usable_bytes,
        },
        "loaded_model": loaded,
        "loaded_models": rt.loaded_names(),
        "missions": missions,
        "queue_depth": scheduler.queued,
        "scheduler": {
            "queued": scheduler.queued,
            "running": scheduler.running,
            "reserved_ram_bytes": scheduler.reserved_ram_bytes,
            "models_loaded": scheduler.models_loaded,
        },
        "uptime_secs": rt.uptime_secs(),
    })))
}

pub async fn metrics(
    State(rt): State<SharedRuntime>,
    headers: HeaderMap,
    peer: PeerAddr,
    keys: KeysPath,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    require_info_access(&rt, &headers, peer.0, keys.0.as_deref())?;
    let m = rt.metrics();
    let diag = rt.diagnostics();
    let scheduler = rt.scheduler_status();
    Ok(Json(json!({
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
        // KV prefix reuse over measured generations only;
        // the fraction is null until one generation reports
        // both prompt counts, never a fake 0%.
        "kv_measured_generations": m.kv_measured_generations,
        "kv_reuse_generations": m.kv_reuse_generations,
        "kv_reused_tokens": m.kv_reused_tokens,
        "kv_prompt_tokens": m.kv_prompt_tokens,
        "kv_reuse_fraction": m.kv_reuse_fraction(),
        "scheduler": {
            "queued": scheduler.queued,
            "running": scheduler.running,
            "reserved_ram_bytes": scheduler.reserved_ram_bytes,
        },
        "memory_reserved_bytes": rt.memory_reserved_bytes(),
        "recent_errors": diag.recent_errors,
        "recent_selections": diag.recent_selections,
    })))
}

/// Sampling settings for one request: the engine defaults,
/// then the server defaults from `[api.sampling]`, then the
/// request body on top. A field the request names always wins
/// over the server default. Ranges are checked again by
/// `validate_request`.
fn sampling(
    req: &mut GenerationRequest,
    defaults: &falcon_core::config::ApiSamplingConfig,
    body: &crate::types::SamplingBody,
) -> Result<(), ApiError> {
    validate_sampling_body(body)?;
    if let Some(n) = body.n {
        if n != 1 {
            return Err(ApiError::bad_request(format!(
                "n={n} is not supported: only one choice is generated"
            )));
        }
    }
    if let Some(n) = defaults.max_tokens {
        req.max_tokens = n;
    }
    if let Some(t) = defaults.temperature {
        req.temperature = t;
    }
    if let Some(k) = defaults.top_k {
        req.top_k = k;
    }
    if let Some(p) = defaults.top_p {
        req.top_p = p;
    }
    if let Some(p) = defaults.min_p {
        req.min_p = p;
    }
    if let Some(r) = defaults.repeat_penalty {
        req.repeat_penalty = r;
    }
    if let Some(seed) = defaults.seed {
        req.seed = Some(seed);
    }
    // No per-request field for this: batch threads are a server
    // setting (context creation), set by flag or config.
    if let Some(n) = defaults.batch_threads {
        req.threads_batch = Some(n);
    }
    // max_completion_tokens is OpenAI's newer name for the same
    // cap; max_tokens wins when a client sends both.
    if let Some(n) = body.max_completion_tokens {
        req.max_tokens = n;
    }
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
    if let Some(p) = body.min_p {
        req.min_p = p;
    }
    if let Some(r) = body.repeat_penalty {
        req.repeat_penalty = r;
    }
    if let Some(seed) = body.seed {
        req.seed = Some(seed);
    }
    if let Some(p) = body.presence_penalty {
        req.presence_penalty = p;
    }
    if let Some(p) = body.frequency_penalty {
        req.frequency_penalty = p;
    }
    if let Some(stop) = &body.stop {
        req.stop_sequences = stop.clone().into_vec();
    }
    if let Some(secs) = body.timeout_secs {
        req.timeout = Some(Duration::from_secs(secs));
    }
    validate_merged_sampling(req)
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
    if let Some(t) = &tools {
        if t.len() > MAX_TOOLS {
            return Err(out_of_range(
                "tools",
                format!("{} tools", t.len()),
                &format!("at most {MAX_TOOLS} tools"),
            ));
        }
    }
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

/// Scheduler priority for a mission priority.
fn scheduler_priority(priority: MissionPriority) -> Priority {
    match priority {
        MissionPriority::Low => Priority::Low,
        MissionPriority::Normal => Priority::Normal,
        MissionPriority::High => Priority::High,
        MissionPriority::Critical => Priority::Critical,
    }
}

/// How long mission work waits in the queue for a busy model
/// before answering 409. Generous, because a queued chat
/// behind a long generation is the point; bounded, because a
/// wedged model must not hold requests forever.
const QUEUE_WAIT: Duration = Duration::from_secs(300);

/// How long plain API chat and completions wait in the queue
/// for a busy model by default, before answering 409. Short
/// next to the mission bound: long enough to ride out one
/// ordinary generation ahead of it, short enough that a
/// client which expected the old immediate 409 is not held
/// for minutes. A client may ask for a different bound with
/// `queue_wait_secs` (0 opts out and answers at once, up to
/// the mission bound).
const PLAIN_QUEUE_WAIT: Duration = Duration::from_secs(30);

/// `Retry-After` hint, in seconds, on a busy 409: the queue
/// bound passed, or the client opted out of queueing. The
/// running generation's remaining length is unknown, so this
/// is a conservative hint, not a promise the model is free.
const BUSY_RETRY_AFTER_SECS: &str = "5";

/// The queue bound for one request: the client's explicit
/// `queue_wait_secs` when sent (0 means do not queue, answer
/// at once), else the default for the request kind. The
/// value was range-checked by `validate_sampling_body`.
fn queue_wait(requested: Option<u64>, default: Duration) -> Option<Duration> {
    match requested {
        Some(0) => None,
        Some(secs) => Some(Duration::from_secs(secs)),
        None => Some(default),
    }
}

/// Turn a generation handler's error into a response, adding
/// `Retry-After` when the refusal is a busy model: the queue
/// bound passed, the client opted out of queueing, or a model
/// switch is in progress. Other refusals (unknown or unloaded
/// model, memory, bad request) carry no hint, because waiting
/// alone does not fix them.
fn generation_error_response(err: ApiError) -> Response {
    let busy = err.status() == StatusCode::CONFLICT && err.message().contains("busy");
    let mut response = err.into_response();
    if busy {
        response.headers_mut().insert(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from_static(BUSY_RETRY_AFTER_SECS),
        );
    }
    response
}

/// Admit one workload through the scheduler, with the eviction
/// retry generations already had: when admission asks to evict
/// other loaded models, evict them and try again. The model
/// the workload needs is never evicted.
///
/// With a wait bound (`wait` set), the workload queues: it
/// stays in the scheduler queue until the model frees, the
/// bound passes, or admission fails it for memory. Without
/// one it is answered at once, 409 busy or 503 memory.
/// Either way the scheduler decides admission order by
/// effective priority with submission order breaking ties, so
/// queued work is never jumped by later work at the same or a
/// lower priority; plain work queues at Low (see
/// `GenOptions::default`), the lowest mission priority, so
/// an earlier mission always stays ahead of it and a later
/// Normal or higher mission passes it by design.
async fn admit(
    rt: &SharedRuntime,
    model: &str,
    backend: falcon_backends::BackendId,
    inputs: falcon_memory::EstimateInputs,
    priority: Priority,
    wait: Option<Duration>,
) -> Result<(falcon_scheduler::WorkloadId, falcon_scheduler::Lease), ApiError> {
    if let Some(wait) = wait {
        return admit_queued(rt, model, backend, inputs, priority, wait).await;
    }
    let workload = Workload::new(model, backend.clone(), priority, inputs.clone());
    let admitted_at = std::time::Instant::now();
    let (workload_id, decision) = rt.admit_workload(workload);
    rt.record_admission(admitted_at.elapsed());
    match decision {
        Admission::Admitted(lease) => Ok((workload_id, lease)),
        Admission::Evict(names) => {
            let others: Vec<String> = names.into_iter().filter(|n| n != model).collect();
            if others.is_empty() {
                rt.cancel_workload(workload_id);
                let err = ApiError::unavailable(
                    "insufficient memory: the model does not fit even after eviction",
                );
                record_failure(rt, &err);
                return Err(err);
            }
            // If the client disconnects during the eviction
            // wait, this future is dropped before the explicit
            // cancel below can run; the guard cancels the
            // not-yet-admitted workload instead, so its
            // scheduler entry is not left behind.
            let mut guard = CancelWorkloadOnDrop {
                rt: rt.clone(),
                id: workload_id,
                armed: true,
            };
            let rt2 = rt.clone();
            let evicted = tokio::task::spawn_blocking(move || rt2.evict_models(&others)).await;
            guard.disarm();
            if let Err(e) = evicted {
                rt.cancel_workload(workload_id);
                rt.record_error();
                return Err(ApiError::internal(format!("eviction task failed: {e}")));
            }
            rt.cancel_workload(workload_id);
            let (retry_id, retry) =
                rt.admit_workload(Workload::new(model, backend, priority, inputs));
            match retry {
                Admission::Admitted(lease) => Ok((retry_id, lease)),
                _ => {
                    let err = admission_error(rt, retry_id);
                    rt.cancel_workload(retry_id);
                    record_failure(rt, &err);
                    Err(err)
                }
            }
        }
        Admission::None => {
            let err = admission_error(rt, workload_id);
            rt.cancel_workload(workload_id);
            record_failure(rt, &err);
            Err(err)
        }
    }
}

/// Queued admission, bounded by `wait`. Polls the scheduler
/// for its own workload only; priority and aging inside the
/// scheduler decide who wins, so a queued mission request is
/// never jumped by a later plain one for the same model, and
/// plain requests keep submission order among themselves.
/// Aging lifts a long-waiting plain request, so a steady
/// stream of mission work cannot starve it past its bound
/// without the bound itself answering 409. A memory refusal
/// still answers at once with 503, as does a model that is
/// not loaded; only a busy model (or work ahead in the
/// queue) is waited out.
async fn admit_queued(
    rt: &SharedRuntime,
    model: &str,
    backend: falcon_backends::BackendId,
    inputs: falcon_memory::EstimateInputs,
    priority: Priority,
    wait: Duration,
) -> Result<(falcon_scheduler::WorkloadId, falcon_scheduler::Lease), ApiError> {
    let admitted_at = std::time::Instant::now();
    let (workload_id, mut decision) =
        rt.submit_queued(Workload::new(model, backend, priority, inputs));
    // A disconnect while queued cancels the workload instead
    // of leaving it to win admission for nobody.
    let mut guard = CancelWorkloadOnDrop {
        rt: rt.clone(),
        id: workload_id,
        armed: true,
    };
    let deadline = std::time::Instant::now() + wait;
    loop {
        match decision {
            Admission::Admitted(lease) => {
                guard.disarm();
                rt.record_admission(admitted_at.elapsed());
                return Ok((workload_id, lease));
            }
            Admission::Evict(names) => {
                let others: Vec<String> = names.into_iter().filter(|n| n != model).collect();
                if others.is_empty() {
                    guard.disarm();
                    rt.cancel_workload(workload_id);
                    let err = ApiError::unavailable(
                        "insufficient memory: the model does not fit even after eviction",
                    );
                    record_failure(rt, &err);
                    return Err(err);
                }
                let rt2 = rt.clone();
                let evicted = tokio::task::spawn_blocking(move || rt2.evict_models(&others)).await;
                if let Err(e) = evicted {
                    guard.disarm();
                    rt.cancel_workload(workload_id);
                    rt.record_error();
                    return Err(ApiError::internal(format!("eviction task failed: {e}")));
                }
            }
            Admission::None => {
                if rt.workload_error(workload_id).is_some() {
                    guard.disarm();
                    let err = admission_error(rt, workload_id);
                    rt.cancel_workload(workload_id);
                    record_failure(rt, &err);
                    return Err(err);
                }
            }
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            // Queue depth at expiry, this request included:
            // the scheduler exposes no exact position, so the
            // depth is reported as what it is, not dressed up
            // as a place in line. The busy wording is what
            // earns the Retry-After header at the handler.
            let depth = rt.scheduler_status().queued;
            guard.disarm();
            rt.cancel_workload(workload_id);
            return Err(ApiError::conflict(format!(
                "model '{model}' stayed busy for {} seconds in the queue \
                 (queue depth {depth} at expiry); retry the request, or send \
                 a larger queue_wait_secs",
                wait.as_secs()
            )));
        }
        // Poll, but never sleep past the bound: the last try
        // lands on the deadline, so a model freeing at the
        // bound still admits and expiry is not overshot by a
        // whole poll interval.
        tokio::time::sleep((deadline - now).min(Duration::from_millis(50))).await;
        decision = rt.try_admit_queued(workload_id);
    }
}

/// Run-history trace for one generation: the mission it
/// belonged to and, for delegated work, its parent run.
#[derive(Debug, Clone, Default)]
struct Trace {
    parent_id: Option<String>,
    mission: Option<String>,
    /// Preset record id, so children can name their parent
    /// before the parent generation has finished.
    record_id: Option<String>,
}

/// How one generation is admitted and recorded. The default
/// is plain API work: Low priority, a short bounded queue
/// wait, no mission trace. Low is deliberate: it is the
/// lowest mission priority, so plain work cannot jump a
/// mission already queued for the same model (submission
/// order breaks the tie), Normal and higher missions pass
/// it by design, and scheduler aging still lifts it if
/// mission work keeps arriving. Mission
/// work overrides both fields with its configured priority
/// and the longer mission bound.
#[derive(Clone)]
struct GenOptions {
    priority: Priority,
    /// Queue bound when the model is busy; `None` answers at
    /// once (the client sent `queue_wait_secs: 0`).
    queue_wait: Option<Duration>,
    trace: Trace,
    /// Explicit per-request flash attention choice. `None`
    /// means the loaded model's load-time default applies;
    /// admission resolves the two, so an explicit false in
    /// the request wins over a load-time true.
    flash_attn: Option<bool>,
    /// Mission name for the response body, when routed.
    mission: Option<String>,
    /// Parent request cancellation, for delegated work: when
    /// it fires, this generation's token fires with it.
    parent_token: Option<CancellationToken>,
}

impl Default for GenOptions {
    fn default() -> Self {
        Self {
            priority: Priority::Low,
            queue_wait: Some(PLAIN_QUEUE_WAIT),
            trace: Trace::default(),
            flash_attn: None,
            mission: None,
            parent_token: None,
        }
    }
}

/// Admit one generation: the model must be loaded by name,
/// the request validated, the workload admitted (queued
/// within its bound when the model is busy). Sets the
/// request cancellation token to the workload's own, so
/// scheduler and drain share it.
async fn admit_generation(
    rt: &SharedRuntime,
    model: &str,
    req: &mut GenerationRequest,
    opts: &GenOptions,
) -> Result<
    (
        falcon_scheduler::WorkloadId,
        falcon_scheduler::Lease,
        CancellationToken,
    ),
    ApiError,
> {
    let loaded = rt.loaded_named(model).ok_or_else(|| {
        let names = rt.loaded_names();
        if names.is_empty() {
            ApiError::conflict("no model is loaded; load one first with POST /models/load")
        } else {
            ApiError::conflict(format!(
                "model '{model}' is not loaded; loaded models: {}",
                names.join(", ")
            ))
        }
    })?;
    // Flash attention: the request's explicit choice wins,
    // then the load-time default for this model, then off.
    // Threaded to the backend on the generation request,
    // which is where the inference layer exposes it.
    req.flash_attn = opts
        .flash_attn
        .or(loaded.load_options.flash_attn)
        .unwrap_or(false);
    // Cache types come from the load options and are threaded
    // to context creation on the generation request.
    req.cache_type_k = loaded.load_options.cache_type_k.clone();
    req.cache_type_v = loaded.load_options.cache_type_v.clone();
    // O5 thread accounting: with several models resident, an
    // unset thread count would count as the whole pool budget
    // and serialise everything. Split the physical cores so
    // two generations can actually overlap; a single loaded
    // model keeps the backend default (full speed).
    if req.threads.is_none() && rt.loaded_names().len() > 1 {
        let cores = rt
            .hardware
            .cpu
            .physical_cores
            .unwrap_or(rt.hardware.cpu.logical_cores)
            .max(2) as u32;
        req.threads = Some((cores / 2).max(1));
    }
    if let Err(e) = validate_request(req, loaded.context_tokens) {
        return Err(falcon_failure(rt, e));
    }
    let inputs = estimate_inputs(
        &loaded.path,
        loaded.context_tokens,
        loaded.gpu_layers,
        &rt.hardware,
    );
    let (admitted_id, lease) = admit(
        rt,
        model,
        loaded.backend.clone(),
        inputs,
        opts.priority,
        opts.queue_wait,
    )
    .await?;
    let token = rt.workload_token(admitted_id).unwrap_or_default();
    req.cancellation = Some(token.clone());
    Ok((admitted_id, lease, token))
}

/// One generation, from admission to response. Shared by the
/// completion and chat endpoints; only the request shape and
/// the chunk shape differ. `offered_tools` is the tool names
/// the model was offered, or `None` when tool calling is not
/// active; parsed calls are validated against it.
async fn run_generation(
    rt: SharedRuntime,
    model: String,
    mut req: GenerationRequest,
    kind: StreamKind,
    stream: bool,
    offered_tools: Option<Vec<String>>,
    opts: GenOptions,
) -> Result<Response, ApiError> {
    let (_admitted_id, lease, token) = admit_generation(&rt, &model, &mut req, &opts).await?;
    let id = rt.next_id(match kind {
        StreamKind::Completion => "cmpl",
        StreamKind::Chat => "chatcmpl",
    });
    let created = now_unix();
    let model_name = model.clone();

    if stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
        let rt2 = rt.clone();
        let trace = opts.trace.clone();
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
                &trace,
                None,
            );
            if let Err(e) = outcome {
                tracing::warn!("streamed generation failed to start: {e}");
            }
        });
        let stream = ReceiverStream::new(rx);
        return Ok(Sse::new(stream).into_response());
    }

    // A client disconnect drops this future while it waits
    // below; the guard then cancels the token, the drain
    // stops at its next poll slice, and the blocking task
    // returns the lease instead of generating for nobody.
    let mut guard = CancelOnDrop::new(token.clone());
    let rt2 = rt.clone();
    let task_id = id.clone();
    let task_model = model_name.clone();
    let trace = opts.trace.clone();
    let joined = tokio::task::spawn_blocking(move || {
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
            &trace,
            None,
        )
    })
    .await;
    guard.disarm();
    let outcome = joined.map_err(|e| {
        rt.record_error();
        ApiError::internal(format!("generation task failed: {e}"))
    })?;
    // A failure here was already recorded by
    // run_stream_blocking; recording it again double-counted
    // every failed generation in /metrics.
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(e) => return Err(falcon_err(&rt, e)),
    };
    Ok(shape_response(
        &rt,
        &model,
        kind,
        &outcome,
        offered_tools.as_deref(),
        &id,
        created,
        opts.mission.as_deref(),
        None,
    ))
}

/// One non-streaming chat generation returning its outcome,
/// for the delegation router. Admission, lease, trace and
/// cancellation behave exactly as in `run_generation`.
async fn generate_once(
    rt: &SharedRuntime,
    model: &str,
    mut req: GenerationRequest,
    opts: &GenOptions,
    filtered: Option<FilteredSink>,
) -> Result<StreamOutcome, ApiError> {
    let (_id, lease, token) = admit_generation(rt, model, &mut req, opts).await?;
    // Link parent cancellation into this workload's token.
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    if let Some(parent) = &opts.parent_token {
        let parent = parent.clone();
        let token = token.clone();
        let done = done.clone();
        tokio::spawn(async move {
            while !done.load(std::sync::atomic::Ordering::SeqCst) {
                if parent.is_cancelled() {
                    token.cancel();
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        });
    }
    let mut guard = CancelOnDrop::new(token.clone());
    let rt2 = rt.clone();
    let task_model = model.to_string();
    let id = rt.next_id("chatcmpl");
    let trace = opts.trace.clone();
    let joined = tokio::task::spawn_blocking(move || {
        run_stream_blocking(
            &rt2,
            lease,
            &req,
            &token,
            None,
            StreamKind::Chat,
            &task_model,
            &id,
            now_unix(),
            &trace,
            filtered,
        )
    })
    .await;
    guard.disarm();
    done.store(true, std::sync::atomic::Ordering::SeqCst);
    let outcome = joined.map_err(|e| {
        rt.record_error();
        ApiError::internal(format!("generation task failed: {e}"))
    })?;
    outcome.map_err(|e| falcon_err(rt, e))
}

/// Where a delegated primary turn streams its answer: the
/// client channel plus the chunk identity. Only the primary
/// (depth 0) gets one, and only when the client asked for
/// streaming. Specialist turns never stream to the client:
/// their text goes back to the primary as a tool result.
#[derive(Clone)]
struct FilteredSink {
    tx: Sender<Result<Event, Infallible>>,
    model: String,
    id: String,
    created: u64,
}

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// Holdback filter for one primary turn, so the final answer
/// can stream token by token without delegate markup ever
/// reaching the client.
///
/// The problem: a primary turn may be a delegate call instead
/// of answer text, in either form `parse_tool_calls` accepts,
/// a `<tool_call>` block or a bare JSON object, and streamed
/// text cannot be taken back. So text is emitted as soon as
/// it is provably not delegate markup, and held while it
/// could still become some:
///
/// - plain prose streams at once, piece by piece;
/// - a `<tool_call>` block, or a tail that is still a prefix
///   of the tag, is held until the block closes; a delegate
///   block is then dropped with the rest of the turn, any
///   other block is emitted verbatim (the pre-streaming
///   behaviour for user tool calls in a delegated reply);
/// - a `{` that could open a bare JSON call is held until
///   its matching `}`; a delegate object is dropped with the
///   rest of the turn, anything else is emitted verbatim. A
///   `{` that cannot open a JSON object (the next
///   non-whitespace character is neither a quote nor `}`)
///   streams at once, so ordinary code braces do not stall
///   the stream. A JSON-looking object in the answer is held
///   only until it closes.
///
/// Once a delegate call is seen, the rest of the turn is
/// suppressed: that turn is a delegation turn, not the
/// answer, and its remaining prose is not final text. Prose
/// before the call has already streamed and stays streamed;
/// that is the one place streaming content can differ from
/// the non-streaming body, which drops the whole turn's
/// prose. At the end of a turn, held text that never became
/// a delegate call is flushed verbatim, except an unclosed
/// `<tool_call>` tail holding a delegate call, which
/// `parse_tool_calls` would also extract and which is
/// therefore dropped.
#[derive(Default)]
struct DelegateStreamFilter {
    held: String,
    suppress_rest: bool,
}

impl DelegateStreamFilter {
    /// Feed one token piece; returns the text that is safe
    /// to send to the client now (possibly empty).
    fn push(&mut self, piece: &str) -> String {
        if self.suppress_rest {
            return String::new();
        }
        self.held.push_str(piece);
        self.drain_safe(false)
    }

    /// End of the turn: flush whatever was held and never
    /// became delegate markup.
    fn finish(&mut self) -> String {
        if self.suppress_rest {
            self.held.clear();
            return String::new();
        }
        self.drain_safe(true)
    }

    fn drain_safe(&mut self, end: bool) -> String {
        let mut out = String::new();
        loop {
            if self.suppress_rest {
                self.held.clear();
                break;
            }
            if self.held.is_empty() {
                break;
            }
            let first = [
                self.held.find(TOOL_CALL_OPEN),
                self.held.find('{'),
                partial_tag_start(&self.held),
            ]
            .into_iter()
            .flatten()
            .min();
            let Some(first) = first else {
                out.push_str(&self.held);
                self.held.clear();
                break;
            };
            if first > 0 {
                out.push_str(&self.held[..first]);
                self.held.drain(..first);
                continue;
            }
            // The held text starts with something suspicious.
            if self.held.starts_with(TOOL_CALL_OPEN) {
                match self.held.find(TOOL_CALL_CLOSE) {
                    Some(close) => {
                        let block_end = close + TOOL_CALL_CLOSE.len();
                        let inner = self.held[TOOL_CALL_OPEN.len()..close].to_string();
                        if call_name(&inner).as_deref() == Some("delegate") {
                            self.suppress_rest = true;
                            self.held.clear();
                            break;
                        }
                        out.push_str(&self.held[..block_end].to_string());
                        self.held.drain(..block_end);
                    }
                    None => {
                        if end {
                            let inner = self.held[TOOL_CALL_OPEN.len()..].to_string();
                            if contains_delegate_call(&inner) {
                                self.suppress_rest = true;
                                self.held.clear();
                            } else {
                                out.push_str(&self.held);
                                self.held.clear();
                            }
                        }
                        break;
                    }
                }
            } else if self.held.starts_with('{') {
                let rest = self.held[1..].trim_start();
                if !rest.is_empty() && !rest.starts_with('"') && !rest.starts_with('}') {
                    // Cannot open a JSON object, so it cannot
                    // be a bare call. Stream the brace.
                    out.push('{');
                    self.held.drain(..1);
                    continue;
                }
                match matching_brace(&self.held) {
                    Some(object_end) => {
                        let object = self.held[..object_end].to_string();
                        if call_name(&object).as_deref() == Some("delegate") {
                            self.suppress_rest = true;
                            self.held.clear();
                            break;
                        }
                        out.push_str(&object);
                        self.held.drain(..object_end);
                    }
                    None => {
                        if end {
                            out.push_str(&self.held);
                            self.held.clear();
                        }
                        break;
                    }
                }
            } else {
                // A proper prefix of the open tag at the tail:
                // hold it until the next piece decides, or
                // flush it verbatim at the end of the turn.
                if end {
                    out.push_str(&self.held);
                    self.held.clear();
                }
                break;
            }
        }
        out
    }
}

/// Byte index where a suffix of `text` that is still a
/// proper prefix of `<tool_call>` begins, if there is one.
/// The longest such suffix wins, so `<tool_ca` is held whole.
fn partial_tag_start(text: &str) -> Option<usize> {
    let longest = text.len().min(TOOL_CALL_OPEN.len() - 1);
    (1..=longest).rev().find_map(|len| {
        let start = text.len() - len;
        if text.is_char_boundary(start) && text[start..] == TOOL_CALL_OPEN[..len] {
            Some(start)
        } else {
            None
        }
    })
}

/// Index just past the `}` matching the `{` at the start of
/// `text`, honouring JSON strings and escapes, or `None`
/// while the object is still open.
fn matching_brace(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (index, byte) in text.bytes().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(index + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// The `name` of a JSON call object, when the text is one.
/// Mirrors what `parse_tool_calls` accepts as a call name.
fn call_name(text: &str) -> Option<String> {
    let value: Value = serde_json::from_str(text.trim()).ok()?;
    value.get("name")?.as_str().map(str::to_string)
}

/// True when the text holds a delegate call in either form
/// `parse_tool_calls` accepts. Used for the unclosed-tag
/// tail, where the block never completed.
fn contains_delegate_call(text: &str) -> bool {
    parse_tool_calls(text)
        .0
        .iter()
        .any(|call| call.name == "delegate")
}

/// Byte offset of the first stop sequence in `text`, if any.
/// Mirrors the shared drain in `streaming.rs`, which is not
/// reachable from here; keep the two in step.
fn first_stop_pos(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// Length of the longest suffix of `text` that is a proper
/// prefix of some stop sequence: text that could still grow
/// into a stop with the next token. Mirrors `streaming.rs`.
fn held_stop_suffix_len(text: &str, stops: &[String]) -> usize {
    let mut held = 0;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        for (i, _) in text.char_indices() {
            let suffix = &text[i..];
            if suffix.len() < stop.len() && stop.starts_with(suffix) {
                held = held.max(suffix.len());
            }
        }
    }
    held
}

/// Drain one primary turn, streaming answer pieces to the
/// client through the delegate filter as they arrive. Stop
/// sequences are applied to the raw text first, exactly as
/// the shared drain does, then the filter decides what may
/// be sent. No final chunk and no [DONE] are sent here: the
/// delegation caller sends those once the tree settles, and
/// on error it sends the error event instead. A dropped
/// client cancels the generation through the token, like
/// the shared drain.
fn drain_filtered(
    stream: &mut GenerationStream,
    stop_sequences: &[String],
    timeout: Option<Duration>,
    token: &CancellationToken,
    sink: &FilteredSink,
) -> StreamOutcome {
    const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
    const POLL_SLICE: Duration = Duration::from_millis(100);

    let started = std::time::Instant::now();
    let deadline = timeout.and_then(|t| std::time::Instant::now().checked_add(t));
    let mut wait = WaitTimer::new();
    let mut text = String::new();
    // Raw text received but not yet passed to the filter:
    // its tail is held while it could grow into a stop.
    let mut pending = String::new();
    let mut filter = DelegateStreamFilter::default();
    let mut tokens_generated = 0;
    let mut prompt_tokens = None;
    let mut context_settings_mismatches = Vec::new();
    let mut backend = None;
    let mut finished = false;
    let mut cancelled = false;
    let mut finish_reason = None;
    let mut error = None;
    let mut client_gone = false;
    let mut first_token_at: Option<std::time::Instant> = None;
    let mut last_sent = std::time::Instant::now();

    // Send one filtered piece. False means the client is
    // gone: the caller cancels and stops draining.
    let send_piece = |piece: &str| -> bool {
        piece.is_empty()
            || sink
                .tx
                .blocking_send(Ok(crate::streaming::token_chunk(
                    StreamKind::Chat,
                    &sink.model,
                    &sink.id,
                    sink.created,
                    piece,
                )))
                .is_ok()
    };

    loop {
        if token.is_cancelled() {
            cancelled = true;
            break;
        }
        if let Some(d) = deadline {
            if std::time::Instant::now() >= d {
                cancelled = true;
                break;
            }
        }
        if sink.tx.is_closed() {
            token.cancel();
            cancelled = true;
            client_gone = true;
            break;
        }
        let slice = match deadline {
            Some(d) => d
                .saturating_duration_since(std::time::Instant::now())
                .min(POLL_SLICE),
            None => POLL_SLICE,
        };
        wait.begin();
        let polled = stream.poll_timeout(slice);
        wait.end();
        let event = match polled {
            StreamPoll::Event(event) => Some(event),
            StreamPoll::Timeout => {
                if last_sent.elapsed() >= KEEPALIVE_INTERVAL {
                    if sink
                        .tx
                        .blocking_send(Ok(Event::default().comment("keepalive")))
                        .is_err()
                    {
                        token.cancel();
                        cancelled = true;
                        client_gone = true;
                        break;
                    }
                    last_sent = std::time::Instant::now();
                }
                continue;
            }
            StreamPoll::Closed => None,
        };
        let Some(event) = event else {
            break;
        };
        match event {
            GenerationEvent::Token(piece) => {
                if first_token_at.is_none() {
                    first_token_at = Some(std::time::Instant::now());
                }
                tokens_generated += 1;
                text.push_str(&piece);
                pending.push_str(&piece);
                if let Some(pos) = first_stop_pos(&pending, stop_sequences) {
                    let safe = pending[..pos].to_string();
                    pending.clear();
                    let mut emit = filter.push(&safe);
                    emit.push_str(&filter.finish());
                    if !send_piece(&emit) {
                        token.cancel();
                        cancelled = true;
                        client_gone = true;
                        break;
                    }
                    finished = true;
                    finish_reason = Some(FinishReason::Stop);
                    break;
                }
                let held = held_stop_suffix_len(&pending, stop_sequences);
                let send_len = pending.len() - held;
                if send_len > 0 {
                    let safe = pending[..send_len].to_string();
                    pending.drain(..send_len);
                    let emit = filter.push(&safe);
                    if !emit.is_empty() {
                        if !send_piece(&emit) {
                            token.cancel();
                            cancelled = true;
                            client_gone = true;
                            break;
                        }
                        last_sent = std::time::Instant::now();
                    }
                }
            }
            GenerationEvent::PromptTokens { count } => {
                prompt_tokens = Some(count);
            }
            GenerationEvent::ContextSettingsMismatch { mismatches } => {
                context_settings_mismatches = mismatches;
            }
            GenerationEvent::BackendTimings {
                prompt_eval_ms,
                prompt_tokens: backend_prompt_tokens,
                eval_ms,
                eval_tokens,
                sample_ms,
            } => {
                backend = Some(BackendTimings {
                    prompt_eval_ms,
                    prompt_tokens: backend_prompt_tokens,
                    eval_ms,
                    eval_tokens,
                    sample_ms,
                });
            }
            GenerationEvent::Finished {
                tokens_generated: n,
                reason,
            } => {
                tokens_generated = n;
                finished = true;
                finish_reason = Some(reason);
                break;
            }
            GenerationEvent::Error { message } => {
                error = Some(message);
                break;
            }
            GenerationEvent::Cancelled {
                tokens_generated: n,
            } => {
                tokens_generated = n;
                cancelled = true;
                break;
            }
        }
    }
    if !finished && !cancelled && error.is_none() {
        error = Some("generation ended without finishing".to_string());
    }
    // The returned text is cut at the first stop sequence in
    // the whole text, as the shared drain does.
    let mut cut = text.len();
    for stop in stop_sequences {
        if !stop.is_empty() {
            if let Some(pos) = text.find(stop.as_str()) {
                cut = cut.min(pos);
            }
        }
    }
    text.truncate(cut);
    if error.is_none() && !client_gone {
        // Flush the stop-held raw tail through the filter,
        // then the filter's own held text. On error nothing
        // more is sent: partial markup must not follow the
        // error event the caller is about to send.
        let mut emit = String::new();
        if !pending.is_empty() {
            let tail = std::mem::take(&mut pending);
            emit.push_str(&filter.push(&tail));
        }
        emit.push_str(&filter.finish());
        let _ = send_piece(&emit);
    }
    let total = started.elapsed();
    let backend_wait = wait.total();
    let time_to_first_token = first_token_at
        .map(|t| t.duration_since(started))
        .unwrap_or(total);
    StreamOutcome {
        text,
        tokens_generated,
        prompt_tokens,
        context_settings_mismatches,
        finished,
        cancelled,
        finish_reason,
        error,
        timing: GenerationTiming {
            setup: Duration::ZERO,
            time_to_first_token,
            backend_wait,
            falcon_work: total.saturating_sub(backend_wait),
            total,
            tokens_generated,
            prompt_tokens,
            backend,
        },
    }
}

/// Shape a finished generation as the OpenAI response body.
/// Tool calls are parsed out of the assistant text and
/// validated against the offered list; nothing is executed
/// here. Mission and delegation fields are additive and only
/// present for routed requests.
#[allow(clippy::too_many_arguments)]
fn shape_response(
    rt: &Runtime,
    model: &str,
    kind: StreamKind,
    outcome: &StreamOutcome,
    offered_tools: Option<&[String]>,
    id: &str,
    created: u64,
    mission: Option<&str>,
    delegations: Option<Value>,
) -> Response {
    let mut finish_reason = if outcome.finished {
        Value::String(
            outcome
                .finish_reason
                .map(|r| r.as_str())
                .unwrap_or("stop")
                .to_string(),
        )
    } else if outcome.cancelled {
        Value::String("cancelled".to_string())
    } else {
        Value::Null
    };
    let mut message_text = outcome.text.clone();
    let mut tool_calls_json: Option<Value> = None;
    if kind == StreamKind::Chat {
        if let Some(offered) = offered_tools {
            let names: Vec<&str> = offered.iter().map(|n| n.as_str()).collect();
            let (calls, rest) = parse_tool_calls_offered(&outcome.text, &names);
            if !calls.is_empty() || rest != outcome.text.trim() {
                message_text = rest;
            }
            if !calls.is_empty() {
                finish_reason = Value::String("tool_calls".to_string());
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
    }
    let usage = json!({
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.tokens_generated,
        "total_tokens": outcome
            .prompt_tokens
            .map(|p| p + outcome.tokens_generated)
            .unwrap_or(outcome.tokens_generated),
    });
    let mut body = match kind {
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
    // Measured timings for this generation, additive next to
    // usage. Backend numbers are null when the backend
    // reported none; kv_reused_tokens is null when reuse
    // could not be measured for this generation, which is
    // not the same as zero reuse. prompt_tokens_evaluated is
    // the suffix the backend actually decoded, so a client
    // can see the reuse arithmetic itself.
    let backend = outcome.timing.backend;
    body["timings"] = json!({
        "total_ms": outcome.timing.total.as_secs_f64() * 1000.0,
        "time_to_first_token_ms":
            outcome.timing.time_to_first_token.as_secs_f64() * 1000.0,
        "prompt_eval_ms": backend.map(|b| b.prompt_eval_ms),
        "prompt_tokens_evaluated": backend.map(|b| b.prompt_tokens),
        "kv_reused_tokens": outcome.timing.kv_reused_tokens(),
        "kv_reuse_fraction": outcome.timing.kv_reuse_fraction(),
        "eval_ms": backend.map(|b| b.eval_ms),
        "sample_ms": backend.map(|b| b.sample_ms),
    });
    body["context_settings_mismatches"] = json!(
        outcome
            .context_settings_mismatches
            .iter()
            .map(|m| json!({
                "field": m.field,
                "requested": m.requested,
                "applied": m.applied,
            }))
            .collect::<Vec<_>>()
    );
    if let Some(mission) = mission {
        body["mission"] = json!(mission);
    }
    if let Some(delegations) = delegations {
        body["delegations"] = delegations;
    }
    (StatusCode::OK, Json(body)).into_response()
}

/// An SSE error event for a generation that failed, before its
/// first token or mid-stream. The body is the same OpenAI error
/// object the JSON path returns, with the same type and code the
/// HTTP status would have carried, and internal paths redacted
/// the same way.
fn stream_error_event(rt: &Runtime, err: &FalconError) -> Event {
    let api_err = match err {
        FalconError::Internal(text) => {
            ApiError::from_falcon(FalconError::Internal(text.clone()), &rt.redact_paths())
        }
        FalconError::InvalidRequest(text) => ApiError::from_falcon(
            FalconError::InvalidRequest(text.clone()),
            &rt.redact_paths(),
        ),
        other => ApiError::internal(crate::errors::redact_paths(
            &other.to_string(),
            &rt.redact_paths(),
        )),
    };
    Event::default().event("error").data(
        json!({
            "error": {
                "message": api_err.message(),
                "type": api_err.kind(),
                "code": api_err.code(),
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

/// The blocking half of a generation: start the stream, drain
/// it (forwarding SSE chunks when asked), record the tokens,
/// and return the lease on every path out. No lock is held
/// across the drain (O5): the pool synchronises internally,
/// so a different resident model can generate in parallel
/// within the admission budget.
#[allow(clippy::too_many_arguments)]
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
    trace: &Trace,
    filtered: Option<FilteredSink>,
) -> Result<StreamOutcome, FalconError> {
    let started_at = std::time::Instant::now();
    let started_unix = falcon_history::now_unix();
    let data_dir = rt.config.data_dir.clone();
    let outcome = {
        let pool = rt.pool();
        match pool.generate_stream(model, req) {
            Ok(mut stream) => {
                // A filtered sink is the delegated primary
                // turn: token pieces stream to the client as
                // they arrive, minus delegate markup, and no
                // final chunk or [DONE] is sent here. The
                // delegation caller owns those, once, after
                // the whole tree settles. Every other path
                // keeps the shared drain.
                let out = match &filtered {
                    Some(sink) => {
                        drain_filtered(&mut stream, &req.stop_sequences, req.timeout, token, sink)
                    }
                    None => drain_to_sse(
                        &mut stream,
                        &req.stop_sequences,
                        req.timeout,
                        token,
                        tx.as_ref(),
                        kind,
                        model,
                        id,
                        created,
                    ),
                };
                pool.record_generated(model, out.tokens_generated);
                match out.error.clone() {
                    // The backend failed mid-generation, or the
                    // stream closed without finishing. The drain
                    // sent no final chunk, so a streaming client
                    // gets the error event and [DONE] here; a
                    // non-streaming client gets the error status
                    // from the Err below. Partial text is never
                    // presented as a finished reply.
                    Some(message) => {
                        let err = FalconError::Internal(message);
                        if let Some(tx) = tx.as_ref() {
                            let _ = tx.blocking_send(Ok(stream_error_event(rt, &err)));
                            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
                        }
                        Err(err)
                    }
                    None => Ok(out),
                }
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
            if let Some(record_id) = &trace.record_id {
                record.id = record_id.clone();
            }
            record.parent_id = trace.parent_id.clone();
            record.mission = trace.mission.clone();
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
            if crate::errors::is_server_error(e) {
                rt.record_error();
            }
            let message = crate::errors::redact_paths(&e.to_string(), &rt.redact_paths());
            rt.record_diagnostic_error(&message);
            let mut record = falcon_history::RunRecord::new("api", model);
            if let Some(record_id) = &trace.record_id {
                record.id = record_id.clone();
            }
            record.parent_id = trace.parent_id.clone();
            record.mission = trace.mission.clone();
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
) -> Result<Response, Response> {
    completions_inner(rt, body)
        .await
        .map_err(generation_error_response)
}

async fn completions_inner(
    rt: SharedRuntime,
    body: CompletionRequestBody,
) -> Result<Response, ApiError> {
    rt.record_request();
    // Content parts flatten to text here; an image part is
    // a clear 400 before anything is admitted, never a
    // silently dropped part of the prompt.
    let prompt = body.prompt.to_text().map_err(ApiError::bad_request)?;
    let mut req = GenerationRequest {
        prompt,
        ..Default::default()
    };
    req.json_mode = json_mode(body.response_format.as_ref())?;
    sampling(&mut req, &rt.config.api.sampling, &body.sampling)?;
    run_generation(
        rt,
        body.model.clone(),
        req,
        StreamKind::Completion,
        body.stream,
        None,
        GenOptions {
            flash_attn: body.sampling.flash_attn,
            queue_wait: queue_wait(body.sampling.queue_wait_secs, PLAIN_QUEUE_WAIT),
            ..GenOptions::default()
        },
    )
    .await
}

/// Ensure a mission's model is resident at its configured
/// context, loading it (and swapping idle models out when
/// the budget requires) when it is not. Returns the model
/// name. Blocking load work runs on a blocking thread.
async fn ensure_mission_loaded(
    rt: &SharedRuntime,
    mission: &MissionConfig,
) -> Result<String, ApiError> {
    let (model, path) = rt.mission_model(mission);
    let context = mission.effective_context();
    if let Some(loaded) = rt.loaded_named(&model) {
        if loaded.context_tokens == context {
            return Ok(model);
        }
    }
    let rt2 = rt.clone();
    let name = model.clone();
    let loaded = tokio::task::spawn_blocking(move || match &path {
        Some(path) => rt2.load_at(&name, path, context, None),
        None => rt2.load_model(&name, context, None),
    })
    .await
    .map_err(|e| {
        rt.record_error();
        ApiError::internal(format!("mission load task failed: {e}"))
    })?;
    match loaded {
        Ok(_) => Ok(model),
        Err(e) => Err(falcon_failure(rt, e)),
    }
}

/// Budget-plan check before mission work: refuse up front,
/// with the planner's plain-language reason, when a wanted
/// mission model cannot fit even alone. Swap and serialized
/// plans proceed; loading performs the swap.
fn plan_missions(
    rt: &Runtime,
    primary: &str,
    mission: &MissionConfig,
    include_targets: bool,
) -> Result<(), ApiError> {
    let mut want = Vec::new();
    let mut add = |name: &str, cfg: &MissionConfig| {
        let (model, path) = rt.mission_model(cfg);
        let path = path.or_else(|| rt.resolve_model(&model));
        if let Some(path) = path {
            let inputs = estimate_inputs(&path, cfg.effective_context(), None, &rt.hardware);
            want.push(falcon_inference::MissionNeed {
                mission: name.to_string(),
                model,
                ram_bytes: falcon_memory::estimate(&inputs).ram_bytes,
                context_tokens: cfg.effective_context(),
                threads: 0, // filled below once cpu_threads is known
                gpu: false,
                embeddings: cfg.role == falcon_core::config::MissionRole::Embeddings,
            });
        }
    };
    add(primary, mission);
    if include_targets {
        for target in &mission.can_delegate_to {
            if let Some(cfg) = rt.config.missions.get(target) {
                add(target, cfg);
            }
        }
    }
    if want.is_empty() {
        return Ok(());
    }
    let pinned = rt.pinned_models();
    let loaded: Vec<falcon_inference::LoadedInfo> = rt
        .loaded_models()
        .into_iter()
        .map(|m| {
            let inputs = estimate_inputs(&m.path, m.context_tokens, m.gpu_layers, &rt.hardware);
            falcon_inference::LoadedInfo {
                running: pinned.contains(m.scheduler_name()),
                model: m.name.clone(),
                ram_bytes: falcon_memory::estimate(&inputs).ram_bytes,
                loaded_age_secs: m.loaded_at.elapsed().as_secs(),
            }
        })
        .collect();
    let snapshot = MemorySnapshot::from_profile(&rt.hardware);
    let budget = RamBudget::from_snapshot(&snapshot, &rt.config.memory);
    let cpu_threads = rt
        .hardware
        .cpu
        .physical_cores
        .unwrap_or(rt.hardware.cpu.logical_cores) as u32;
    match falcon_inference::plan(&want, &loaded, &budget, &snapshot, cpu_threads) {
        falcon_inference::Plan::Refuse { reason, closest } => {
            let closest = closest
                .map(|c| format!(" Closest that fits: {c}."))
                .unwrap_or_default();
            Err(ApiError::unavailable(format!("{reason}.{closest}")))
        }
        _ => Ok(()),
    }
}

/// Mission sampling defaults over the merged request: a field
/// the client sent always wins, then the mission, then the
/// server defaults already merged by `sampling`.
fn apply_mission_sampling(
    req: &mut GenerationRequest,
    mission: &MissionConfig,
    body: &SamplingBody,
) {
    if body.temperature.is_none() {
        if let Some(t) = mission.temperature {
            req.temperature = t;
        }
    }
    if body.top_p.is_none() {
        if let Some(p) = mission.top_p {
            req.top_p = p;
        }
    }
    if body.max_tokens.is_none() && body.max_completion_tokens.is_none() {
        if let Some(n) = mission.max_tokens {
            req.max_tokens = n;
        }
    }
}

/// One delegation that ran, for the response trace.
#[derive(Clone)]
struct DelegationInfo {
    mission: String,
    model: String,
    tokens: u32,
    duration_ms: u64,
    outcome: String,
}

/// Shared state for one delegated request.
struct DelegateCtx {
    rt: SharedRuntime,
    guard: std::sync::Mutex<DelegationGuard>,
    parent_token: CancellationToken,
    parent_record_id: String,
    base_req: GenerationRequest,
    /// Explicit per-request flash choice, carried so
    /// delegated generations resolve it the same way plain
    /// ones do (request, then load default, then off).
    flash_attn: Option<bool>,
    /// Queue bound for each delegated generation: the
    /// client's explicit `queue_wait_secs`, else the mission
    /// bound. `None` answers at once when busy.
    queue_wait: Option<Duration>,
    user_tools: Option<(Vec<ToolDefinition>, ToolChoice)>,
    delegations: std::sync::Mutex<Vec<DelegationInfo>>,
    status_tx: Option<Sender<Result<Event, Infallible>>>,
    /// Client sink for the primary turn's answer pieces,
    /// set only when the client asked for streaming. The
    /// final answer streams through it token by token once
    /// delegation is decided; specialist turns never see it.
    answer_sink: Option<FilteredSink>,
}

/// The result of one mission turn: final text plus the
/// outcome of its last generation, for usage shaping.
struct Turn {
    text: String,
    outcome: StreamOutcome,
    model: String,
}

/// Run one mission until it answers without delegating, or
/// the guard stops it. Delegate calls are validated before
/// anything runs; a refused call or a failed specialist goes
/// back to the mission as a tool error and it answers itself,
/// so delegation failure never fails the whole request.
/// Recursion is depth-capped by the guard (max 2).
fn mission_turn<'a>(
    ctx: &'a DelegateCtx,
    mission_name: &'a str,
    mission: &'a MissionConfig,
    messages: Vec<ChatMessage>,
    depth: u32,
    priority: MissionPriority,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Turn, String>> + Send + 'a>> {
    Box::pin(async move {
        let mut messages = messages;
        // Bound total turns so a model repeating a malformed
        // delegate call cannot loop forever; the guard bounds
        // well-formed delegations separately.
        for turn in 0..8 {
            let model = ensure_mission_loaded(&ctx.rt, mission)
                .await
                .map_err(|e| e.message().to_string())?;
            let mut req = ctx.base_req.clone();
            req.chat_messages = messages.clone();
            // Specialist sampling comes from its own mission.
            if depth > 0 {
                if let Some(t) = mission.temperature {
                    req.temperature = t;
                }
                if let Some(p) = mission.top_p {
                    req.top_p = p;
                }
                if let Some(n) = mission.max_tokens {
                    req.max_tokens = n;
                }
            }
            {
                let guard = ctx.guard.lock_recover();
                req.max_tokens = guard.tokens_left(req.max_tokens).max(1);
                let left = guard
                    .deadline
                    .saturating_duration_since(std::time::Instant::now());
                req.timeout = Some(match req.timeout {
                    Some(t) => t.min(left),
                    None => left,
                });
            }
            // Offer user tools (primary only) plus the
            // delegate tool when this mission may delegate.
            let mut tools: Vec<ToolDefinition> = Vec::new();
            if depth == 0 {
                if let Some((user_tools, _)) = &ctx.user_tools {
                    tools.extend(user_tools.iter().cloned());
                }
            }
            if !mission.can_delegate_to.is_empty() {
                tools.push(delegate_tool(&mission.can_delegate_to));
            }
            if !tools.is_empty() {
                let choice = ToolChoice::Simple("auto".to_string());
                inject_tools(&mut req.chat_messages, &tools, &choice);
            }
            let trace = Trace {
                parent_id: if depth == 0 && turn == 0 {
                    None
                } else {
                    Some(ctx.parent_record_id.clone())
                },
                mission: Some(mission_name.to_string()),
                record_id: if depth == 0 && turn == 0 {
                    Some(ctx.parent_record_id.clone())
                } else {
                    None
                },
            };
            let opts = GenOptions {
                priority: scheduler_priority(priority),
                queue_wait: ctx.queue_wait,
                trace,
                flash_attn: ctx.flash_attn,
                mission: Some(mission_name.to_string()),
                parent_token: Some(ctx.parent_token.clone()),
            };
            // Only the primary streams its answer pieces to
            // the client. A specialist's text is a tool
            // result for the primary, never client content.
            let sink = if depth == 0 {
                ctx.answer_sink.clone()
            } else {
                None
            };
            let outcome = generate_once(&ctx.rt, &model, req, &opts, sink)
                .await
                .map_err(|e| e.message().to_string())?;
            ctx.guard
                .lock()
                .unwrap()
                .charge_tokens(outcome.tokens_generated);
            let (calls, rest) = parse_tool_calls(&outcome.text);
            let delegate_calls: Vec<_> =
                calls.into_iter().filter(|c| c.name == "delegate").collect();
            if delegate_calls.is_empty() {
                return Ok(Turn {
                    text: outcome.text.clone(),
                    outcome,
                    model,
                });
            }
            // The mission asked to delegate. Each call is
            // validated, run, and answered as a tool result
            // turn; then the mission continues.
            let _ = rest;
            messages.push(ChatMessage::assistant(outcome.text.clone()));
            for call in &delegate_calls {
                let validated = ctx.guard.lock_recover().validate(
                    mission_name,
                    &mission.can_delegate_to,
                    depth,
                    call,
                );
                let result_text = match validated {
                    Err(reason) => format!("error: {reason}"),
                    Ok(delegate) => run_specialist(ctx, &delegate, depth, priority).await,
                };
                messages.push(ChatMessage::user(format!(
                    "Tool result (delegate): {result_text}\n\
                     Use this to answer the original request. \
                     Delegate again only if another subtask needs a specialist."
                )));
            }
            if ctx.parent_token.is_cancelled() {
                return Err("request cancelled".to_string());
            }
        }
        Err("delegation did not settle within 8 turns".to_string())
    })
}

/// Run one validated delegation on its specialist mission.
/// Failure returns an error result for the primary, never an
/// error of the whole request.
async fn run_specialist(
    ctx: &DelegateCtx,
    delegate: &falcon_inference::DelegateCall,
    depth: u32,
    priority: MissionPriority,
) -> String {
    let Some(specialist) = ctx.rt.config.missions.get(&delegate.mission) else {
        return format!("error: mission '{}' is not configured", delegate.mission);
    };
    let (model, _) = ctx.rt.mission_model(specialist);
    if let Some(tx) = &ctx.status_tx {
        let _ = tx
            .send(Ok(crate::streaming::status_event(
                &delegate.mission,
                &model,
                "running",
            )))
            .await;
    }
    let mut messages = Vec::new();
    if let Some(system) = &specialist.system {
        messages.push(ChatMessage::system(system.clone()));
    }
    let mut task = delegate.task.clone();
    if !delegate.context_summary.is_empty() {
        task.push_str("\n\nContext: ");
        task.push_str(&delegate.context_summary);
    }
    messages.push(ChatMessage::user(task));
    let started = std::time::Instant::now();
    // Children run one priority level below the parent.
    let result = mission_turn(
        ctx,
        &delegate.mission,
        specialist,
        messages,
        depth + 1,
        priority.lowered(),
    )
    .await;
    let (text, tokens, outcome_name) = match &result {
        Ok(turn) => (
            turn.text.clone(),
            turn.outcome.tokens_generated,
            "completed",
        ),
        Err(e) => (format!("error: specialist failed: {e}"), 0, "error"),
    };
    ctx.delegations.lock_recover().push(DelegationInfo {
        mission: delegate.mission.clone(),
        model: model.clone(),
        tokens,
        duration_ms: started.elapsed().as_millis() as u64,
        outcome: outcome_name.to_string(),
    });
    if let Some(tx) = &ctx.status_tx {
        let _ = tx
            .send(Ok(crate::streaming::status_event(
                &delegate.mission,
                &model,
                outcome_name,
            )))
            .await;
    }
    text
}

#[allow(clippy::too_many_arguments)]
fn delegate_ctx(
    rt: SharedRuntime,
    parent_token: CancellationToken,
    base_req: GenerationRequest,
    flash_attn: Option<bool>,
    queue_wait: Option<Duration>,
    user_tools: Option<(Vec<ToolDefinition>, ToolChoice)>,
    token_budget: u32,
    wall_clock: Duration,
    status_tx: Option<Sender<Result<Event, Infallible>>>,
    answer_sink: Option<FilteredSink>,
) -> DelegateCtx {
    DelegateCtx {
        rt,
        guard: std::sync::Mutex::new(DelegationGuard::new(
            token_budget,
            wall_clock,
            parent_token.clone(),
        )),
        parent_token,
        parent_record_id: falcon_history::new_id(),
        base_req,
        flash_attn,
        queue_wait,
        user_tools,
        delegations: std::sync::Mutex::new(Vec::new()),
        status_tx,
        answer_sink,
    }
}

/// Delegated chat: the primary mission owns the conversation,
/// specialists answer subtasks, the primary writes the final
/// answer. Streaming emits status events while a specialist
/// runs, and the primary's answer pieces token by token as
/// they are generated, through the delegate holdback filter
/// (`DelegateStreamFilter`): delegate markup is held until
/// it is proven markup and then dropped, so the final
/// answer streams once delegation is decided instead of
/// arriving as one buffered chunk. Errors still arrive as
/// one error event after any pieces already sent, and a
/// client disconnect cancels the whole tree.
#[allow(clippy::too_many_arguments)]
async fn run_delegated_chat(
    rt: SharedRuntime,
    mission_name: String,
    mission: MissionConfig,
    messages: Vec<ChatMessage>,
    base_req: GenerationRequest,
    flash_attn: Option<bool>,
    queue_wait: Option<Duration>,
    user_tools: Option<(Vec<ToolDefinition>, ToolChoice)>,
    stream: bool,
) -> Result<Response, ApiError> {
    let id = rt.next_id("chatcmpl");
    let created = now_unix();
    let (model, _) = rt.mission_model(&mission);
    let parent_token = CancellationToken::new();
    // Shared budgets for the whole tree: tokens scale with
    // the primary cap, wall clock follows the request timeout
    // or ten minutes.
    let token_budget = base_req.max_tokens.saturating_mul(8).clamp(1024, 16384);
    let wall_clock = base_req.timeout.unwrap_or(Duration::from_secs(600));
    if stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
        let rt2 = rt.clone();
        tokio::spawn(async move {
            // A client disconnect drops the receiver. Watch
            // for it and cancel the whole tree, including a
            // specialist turn that is not streaming anything
            // to the client right now. The primary drain also
            // notices on its own; this covers the gaps.
            let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
            {
                let watch_tx = tx.clone();
                let watch_token = parent_token.clone();
                let watch_done = done.clone();
                tokio::spawn(async move {
                    let mut ticks = 0u32;
                    while !watch_done.load(std::sync::atomic::Ordering::SeqCst) {
                        if watch_tx.is_closed() {
                            watch_token.cancel();
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        ticks += 1;
                        // A specialist turn sends nothing to
                        // the client while it runs. A comment
                        // every 15 seconds keeps the connection
                        // visibly alive, as the plain drain
                        // does; SSE parsers ignore comments.
                        // try_send: a full channel means the
                        // client is already hearing from us.
                        if ticks % 600 == 0 {
                            let _ = watch_tx.try_send(Ok(Event::default().comment("keepalive")));
                        }
                    }
                });
            }
            let sink = FilteredSink {
                tx: tx.clone(),
                model: model.clone(),
                id: id.clone(),
                created,
            };
            let ctx = delegate_ctx(
                rt.clone(),
                parent_token.clone(),
                base_req.clone(),
                flash_attn,
                queue_wait,
                user_tools.clone(),
                token_budget,
                wall_clock,
                Some(tx.clone()),
                Some(sink),
            );
            let priority = mission.priority;
            let result = mission_turn(&ctx, &mission_name, &mission, messages, 0, priority).await;
            done.store(true, std::sync::atomic::Ordering::SeqCst);
            match result {
                Ok(turn) => {
                    // The answer pieces already streamed
                    // through the sink, token by token. Only
                    // the final chunk is left, carrying the
                    // real finish reason of the last primary
                    // generation and its usage.
                    let reason = if turn.outcome.finished {
                        turn.outcome
                            .finish_reason
                            .map(|r| r.as_str())
                            .or(Some("stop"))
                    } else if turn.outcome.cancelled {
                        Some("cancelled")
                    } else {
                        None
                    };
                    let _ = tx
                        .send(Ok(crate::streaming::final_chunk(
                            StreamKind::Chat,
                            &model,
                            &id,
                            created,
                            reason,
                            turn.outcome.prompt_tokens,
                            turn.outcome.tokens_generated,
                            &turn.outcome.context_settings_mismatches,
                        )))
                        .await;
                }
                Err(e) => {
                    let err = FalconError::Internal(e);
                    let _ = tx.send(Ok(stream_error_event(&rt2, &err))).await;
                }
            }
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        });
        return Ok(Sse::new(ReceiverStream::new(rx)).into_response());
    }
    let mut guard = CancelOnDrop::new(parent_token.clone());
    let ctx = delegate_ctx(
        rt.clone(),
        parent_token.clone(),
        base_req.clone(),
        flash_attn,
        queue_wait,
        user_tools.clone(),
        token_budget,
        wall_clock,
        None,
        None,
    );
    let priority = mission.priority;
    let turn = mission_turn(&ctx, &mission_name, &mission, messages, 0, priority)
        .await
        .map_err(|e| {
            let err = ApiError::unavailable(e);
            record_failure(&rt, &err);
            err
        })?;
    guard.disarm();
    let delegations: Vec<Value> = ctx
        .delegations
        .lock()
        .unwrap()
        .iter()
        .map(|d| {
            json!({
                "mission": d.mission,
                "model": d.model,
                "tokens": d.tokens,
                "duration_ms": d.duration_ms,
                "outcome": d.outcome,
            })
        })
        .collect();
    let offered: Option<Vec<String>> = user_tools
        .as_ref()
        .map(|(tools, _)| tools.iter().map(|t| t.function.name.clone()).collect());
    let mut outcome = turn.outcome;
    outcome.text = turn.text;
    Ok(shape_response(
        &rt,
        &turn.model,
        StreamKind::Chat,
        &outcome,
        offered.as_deref(),
        &id,
        created,
        Some(&mission_name),
        Some(json!(delegations)),
    ))
}

pub async fn chat_completions(
    State(rt): State<SharedRuntime>,
    ApiJson(body): ApiJson<ChatCompletionRequestBody>,
) -> Result<Response, Response> {
    chat_completions_inner(rt, body)
        .await
        .map_err(generation_error_response)
}

async fn chat_completions_inner(
    rt: SharedRuntime,
    body: ChatCompletionRequestBody,
) -> Result<Response, ApiError> {
    rt.record_request();
    if body.messages.len() > MAX_MESSAGES {
        return Err(out_of_range(
            "messages",
            format!("{} messages", body.messages.len()),
            &format!("at most {MAX_MESSAGES} messages"),
        ));
    }
    let mut messages = Vec::with_capacity(body.messages.len());
    for (index, turn) in body.messages.iter().enumerate() {
        let role = parse_chat_role(&turn.role)?;
        // Text parts flatten in order; an image part is a
        // clear 400 naming the message, before admission.
        let content = turn
            .content
            .to_text(&format!("messages[{index}].content"))
            .map_err(ApiError::bad_request)?;
        messages.push(ChatMessage::new(role, content));
    }
    // Mission routing. Absent mission and delegate means the
    // plain model path below, unchanged.
    let mission = match &body.mission {
        Some(name) => {
            let cfg = rt.config.missions.get(name).ok_or_else(|| {
                let known = rt.config.mission_names();
                ApiError::bad_request(format!(
                    "unknown mission '{name}' (configured missions: {})",
                    if known.is_empty() {
                        "none".to_string()
                    } else {
                        known.join(", ")
                    }
                ))
            })?;
            Some((name.clone(), cfg.clone()))
        }
        None => None,
    };
    if body.delegate && mission.is_none() {
        return Err(ApiError::bad_request(
            "delegate needs a mission: send mission with delegate",
        ));
    }
    if let Some((name, cfg)) = &mission {
        if body.delegate && cfg.can_delegate_to.is_empty() {
            return Err(ApiError::bad_request(format!(
                "mission '{name}' cannot delegate: can_delegate_to is empty in the config"
            )));
        }
        plan_missions(&rt, name, cfg, body.delegate)?;
        if let Some(system) = &cfg.system {
            messages.insert(0, ChatMessage::system(system.clone()));
        }
    } else if body.model.trim().is_empty() {
        return Err(ApiError::bad_request(
            "model is required when mission is not set",
        ));
    }
    let mut req = GenerationRequest {
        chat_messages: messages.clone(),
        ..Default::default()
    };
    req.json_mode = json_mode(body.response_format.as_ref())?;
    sampling(&mut req, &rt.config.api.sampling, &body.sampling)?;
    if let Some((_, cfg)) = &mission {
        apply_mission_sampling(&mut req, cfg, &body.sampling);
    }
    let tools = active_tools(body.tools, body.tool_choice)?;
    if body.delegate {
        if let Some((tools, _)) = &tools {
            if tools.iter().any(|t| t.function.name == "delegate") {
                return Err(ApiError::bad_request(
                    "tool name 'delegate' is reserved when delegate is true",
                ));
            }
        }
        let (name, cfg) = mission.unwrap();
        return run_delegated_chat(
            rt,
            name,
            cfg,
            messages,
            req,
            body.sampling.flash_attn,
            queue_wait(body.sampling.queue_wait_secs, QUEUE_WAIT),
            tools,
            body.stream,
        )
        .await;
    }
    let mut offered_tools = None;
    if let Some((tools, choice)) = tools {
        if body.stream {
            return Err(ApiError::bad_request(
                "tool calling is not supported with streaming; send stream: false",
            ));
        }
        offered_tools = Some(
            tools
                .iter()
                .filter(|t| choice.named().is_none_or(|only| t.function.name == only))
                .map(|t| t.function.name.clone())
                .collect(),
        );
        inject_tools(&mut req.chat_messages, &tools, &choice);
    }
    match mission {
        Some((name, cfg)) => {
            let model = ensure_mission_loaded(&rt, &cfg).await?;
            let opts = GenOptions {
                priority: scheduler_priority(cfg.priority),
                queue_wait: queue_wait(body.sampling.queue_wait_secs, QUEUE_WAIT),
                trace: Trace {
                    parent_id: None,
                    mission: Some(name.clone()),
                    record_id: None,
                },
                flash_attn: body.sampling.flash_attn,
                mission: Some(name),
                parent_token: None,
            };
            run_generation(
                rt,
                model,
                req,
                StreamKind::Chat,
                body.stream,
                offered_tools,
                opts,
            )
            .await
        }
        None => {
            run_generation(
                rt,
                body.model.clone(),
                req,
                StreamKind::Chat,
                body.stream,
                offered_tools,
                GenOptions {
                    flash_attn: body.sampling.flash_attn,
                    queue_wait: queue_wait(body.sampling.queue_wait_secs, PLAIN_QUEUE_WAIT),
                    ..GenOptions::default()
                },
            )
            .await
        }
    }
}

/// `POST /v1/embeddings`: one L2-normalised vector per input
/// text, OpenAI shape. The call goes through scheduler
/// admission like a generation: embedding creates a second
/// context on the loaded model (dropped after the call), so the
/// lease reserves that context for the call's duration and is
/// returned on every path out. A busy model answers 409 instead
/// of queueing behind a generation, at Low priority so an
/// embedding cannot jump queued chat or mission work in the
/// gap while the model frees. Input work is bounded by
/// the engine (input count, per-text and total token limits);
/// over-limit input is a 400. Uses the loaded model; any other
/// name, or no loaded model, is a 409 like the completion
/// endpoints.
pub async fn embeddings(
    State(rt): State<SharedRuntime>,
    ApiJson(body): ApiJson<crate::types::EmbeddingRequestBody>,
) -> Result<Json<Value>, Response> {
    embeddings_inner(rt, body)
        .await
        .map_err(generation_error_response)
}

async fn embeddings_inner(
    rt: SharedRuntime,
    body: crate::types::EmbeddingRequestBody,
) -> Result<Json<Value>, ApiError> {
    rt.record_request();
    if let Some(format) = &body.encoding_format {
        if format != "float" {
            return Err(ApiError::bad_request(format!(
                "unsupported encoding_format '{format}': only 'float' is supported"
            )));
        }
    }
    // Bound dimensions before admission and the embed itself;
    // the exact match against the model's length is checked
    // on the result below.
    if let Some(dimensions) = body.dimensions {
        if !(1..=MAX_DIMENSIONS).contains(&dimensions) {
            return Err(out_of_range(
                "dimensions",
                dimensions,
                &format!("1 to {MAX_DIMENSIONS}"),
            ));
        }
    }
    let loaded = rt.loaded_named(&body.model).ok_or_else(|| {
        let names = rt.loaded_names();
        if names.is_empty() {
            ApiError::conflict("no model is loaded; load one first with POST /models/load")
        } else {
            ApiError::conflict(format!(
                "model '{}' is not loaded; loaded models: {}",
                body.model,
                names.join(", ")
            ))
        }
    })?;
    let texts = body.input.into_vec();
    if texts.is_empty() {
        return Err(ApiError::bad_request("input must not be empty"));
    }
    if texts.len() > falcon_inference::MAX_EMBED_INPUTS {
        return Err(ApiError::bad_request(format!(
            "too many input texts: {} given, at most {} per request",
            texts.len(),
            falcon_inference::MAX_EMBED_INPUTS
        )));
    }
    if texts.iter().any(|t| t.trim().is_empty()) {
        return Err(ApiError::bad_request("input texts must not be empty"));
    }
    let inputs = embed_estimate_inputs(
        &loaded.path,
        loaded.context_tokens,
        loaded.gpu_layers,
        &rt.hardware,
    );
    let (admitted_id, lease) = admit(
        &rt,
        &body.model,
        loaded.backend.clone(),
        inputs,
        Priority::Low,
        None,
    )
    .await?;
    let token = rt.workload_token(admitted_id).unwrap_or_default();
    // A client disconnect drops this future while it waits
    // below; the guard then cancels the token. The embed call
    // itself takes no token (the engine and backend embed
    // signatures have none), so a disconnect cannot interrupt
    // an embed already running; it is checked after the
    // engine lock is taken, before the embed starts, which
    // covers the wait behind a running generation. An embed
    // that has started is bounded by the input limits and
    // returns the lease when it finishes.
    let mut guard = CancelOnDrop::new(token.clone());
    let model_name = body.model.clone();
    let embed_model = model_name.clone();
    let rt2 = rt.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let model_name = embed_model;
        // `None` means cancelled before the embed started.
        let result = {
            let pool = rt2.pool();
            if token.is_cancelled() {
                None
            } else {
                Some(pool.embed(&model_name, &texts))
            }
        };
        // The lease (and its second-context reservation) is
        // returned on every path out, success or failure.
        let outcome = match &result {
            Some(Ok(_)) => WorkloadOutcome::Completed,
            Some(Err(e)) => WorkloadOutcome::Failed(e.to_string()),
            None => WorkloadOutcome::Cancelled,
        };
        rt2.complete_lease(lease, outcome);
        result
    })
    .await;
    guard.disarm();
    let result = joined.map_err(|e| {
        rt.record_error();
        ApiError::internal(format!("embedding task failed: {e}"))
    })?;
    let result = match result {
        Some(Ok(result)) => result,
        Some(Err(e)) => return Err(falcon_failure(&rt, e)),
        // Cancelled before it started (a disconnect, or the
        // scheduler): not a server fault, so no error is
        // recorded for it.
        None => {
            return Err(ApiError::unavailable(
                "embedding cancelled before it started",
            ));
        }
    };
    if let Some(dimensions) = body.dimensions {
        let actual = result.vectors.first().map(|v| v.len() as u32).unwrap_or(0);
        if dimensions != actual {
            return Err(ApiError::bad_request(format!(
                "dimensions {dimensions} does not match this model's embedding length ({actual})"
            )));
        }
    }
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

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::Arc;

    use axum::Router;
    use axum::body::{Body, to_bytes};
    use axum::http::{Method, Request, StatusCode};
    use falcon_backends::{BackendRegistry, MockBackend};
    use falcon_core::config::FalconConfig;
    use serde_json::Value;
    use tower::ServiceExt;

    use super::*;

    const TOKEN: &str = "test-admin-token-for-bounds";

    fn test_router() -> (Router, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let mut config = FalconConfig::default();
        config.model_dir = dir.path().to_path_buf();
        // Run history stays in the temp dir, never the real
        // data dir.
        config.data_dir = dir.path().to_path_buf();
        config.api.admin_token = Some(TOKEN.to_string());
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let runtime = Arc::new(Runtime::with_backends(config, registry).unwrap());
        (crate::routes::router(runtime), dir)
    }

    fn model_file(dir: &std::path::Path, name: &str) {
        let path = dir.join(format!("{name}.gguf"));
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(b"GGUF").unwrap();
    }

    /// A minimal GGUF header carrying a context_length, so the
    /// model cap can be tested without a real model file.
    fn capped_model_file(dir: &std::path::Path, name: &str, context_length: u32) {
        fn kv_string(bytes: &mut Vec<u8>, key: &str, value: &str) {
            bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
            bytes.extend_from_slice(key.as_bytes());
            bytes.extend_from_slice(&8u32.to_le_bytes()); // string
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensors
        bytes.extend_from_slice(&2u64.to_le_bytes()); // metadata entries
        kv_string(&mut bytes, "general.architecture", "llama");
        let key = "llama.context_length";
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key.as_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes()); // u32
        bytes.extend_from_slice(&context_length.to_le_bytes());
        std::fs::write(dir.join(format!("{name}.gguf")), bytes).unwrap();
    }

    async fn call(
        router: &Router,
        method: Method,
        uri: &str,
        body: &str,
        auth: bool,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json");
        if auth {
            builder = builder.header("authorization", format!("Bearer {TOKEN}"));
        }
        let req = builder.body(Body::from(body.to_string())).unwrap();
        let resp = router.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    fn message(value: &Value) -> &str {
        value["error"]["message"].as_str().unwrap_or("")
    }

    async fn load_alpha(router: &Router) {
        let (status, value) = call(
            router,
            Method::POST,
            "/models/load",
            r#"{"model":"alpha","context_tokens":2048}"#,
            true,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "load failed: {value}");
    }

    async fn normal_completion(router: &Router) {
        let (status, value) = call(
            router,
            Method::POST,
            "/v1/completions",
            r#"{"model":"alpha","prompt":"hi","max_tokens":4,
                "repeat_penalty":1.1,"timeout_secs":60}"#,
            false,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "normal completion failed: {value}");
    }

    #[tokio::test]
    async fn absurd_sampling_numbers_are_400_and_server_stays_healthy() {
        let (router, dir) = test_router();
        model_file(dir.path(), "alpha");
        load_alpha(&router).await;
        // (body, field named in the error; empty means the
        // value overflows JSON float parsing itself, which is
        // also a 400 before any handler code runs)
        let cases: &[(&str, &str)] = &[
            (r#"{"timeout_secs":18446744073709551615}"#, "timeout_secs"),
            (r#"{"timeout_secs":3601}"#, "timeout_secs"),
            (r#"{"timeout_secs":0}"#, "timeout_secs"),
            (r#"{"repeat_penalty":1e999}"#, ""),
            (r#"{"repeat_penalty":1e30}"#, "repeat_penalty"),
            (r#"{"repeat_penalty":10.5}"#, "repeat_penalty"),
            (r#"{"repeat_penalty":0}"#, "repeat_penalty"),
            (r#"{"repeat_penalty":-1}"#, "repeat_penalty"),
            (r#"{"max_tokens":4294967295}"#, "max_tokens"),
            (r#"{"max_tokens":0}"#, "max_tokens"),
            (
                r#"{"max_completion_tokens":4294967295}"#,
                "max_completion_tokens",
            ),
            (r#"{"temperature":1e999}"#, ""),
            (r#"{"temperature":2.5}"#, "temperature"),
            (r#"{"top_k":101}"#, "top_k"),
            (r#"{"top_k":-1}"#, "top_k"),
            (r#"{"top_p":0}"#, "top_p"),
            (r#"{"top_p":1.5}"#, "top_p"),
            (r#"{"min_p":2}"#, "min_p"),
            (r#"{"presence_penalty":3}"#, "presence_penalty"),
            (r#"{"frequency_penalty":-3}"#, "frequency_penalty"),
            (r#"{"top_logprobs":21}"#, "top_logprobs"),
            (r#"{"logit_bias":{"1":1000}}"#, "logit_bias"),
            (r#"{"n":2}"#, "n"),
        ];
        for (extra, field) in cases {
            let body = format!(
                r#"{{"model":"alpha","prompt":"hi",{}}}"#,
                &extra[1..extra.len() - 1]
            );
            let (status, value) =
                call(&router, Method::POST, "/v1/completions", &body, false).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {value}");
            if !field.is_empty() {
                assert!(
                    message(&value).contains(field),
                    "{body} error does not name {field}: {value}"
                );
            }
        }
        // The chat endpoint shares the sampling body.
        let (status, value) = call(
            &router,
            Method::POST,
            "/v1/chat/completions",
            r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}],
                "timeout_secs":18446744073709551615}"#,
            false,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert!(message(&value).contains("timeout_secs"), "{value}");
        // Boundary values are accepted, and the server is
        // healthy after every rejection above: no poisoned
        // mutex, no leaked lease blocking the next request.
        let (status, value) = call(
            &router,
            Method::POST,
            "/v1/completions",
            r#"{"model":"alpha","prompt":"hi","max_tokens":4,
                "repeat_penalty":10,"timeout_secs":3600}"#,
            false,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "boundary values failed: {value}");
        normal_completion(&router).await;
        let (status, _) = call(&router, Method::GET, "/health", "", false).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn absurd_load_numbers_are_400_and_server_stays_healthy() {
        let (router, dir) = test_router();
        model_file(dir.path(), "alpha");
        for body in [
            r#"{"model":"alpha","context_tokens":4294967295}"#,
            r#"{"model":"alpha","context_tokens":1048577}"#,
            r#"{"model":"alpha","context_tokens":0}"#,
            r#"{"model":"alpha","gpu_layers":4294967295}"#,
        ] {
            let (status, value) = call(&router, Method::POST, "/models/load", body, true).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {value}");
        }
        load_alpha(&router).await;
        // An absurd reload is refused and the loaded model is
        // untouched.
        let (status, value) = call(
            &router,
            Method::POST,
            "/models/load",
            r#"{"model":"alpha","context_tokens":4294967295}"#,
            true,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert!(message(&value).contains("context_tokens"), "{value}");
        normal_completion(&router).await;
    }

    #[tokio::test]
    async fn context_is_capped_by_the_model_context_length() {
        let (router, dir) = test_router();
        capped_model_file(dir.path(), "capped", 4096);
        let (status, value) = call(
            &router,
            Method::POST,
            "/models/load",
            r#"{"model":"capped","context_tokens":8192}"#,
            true,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert!(message(&value).contains("context_length"), "{value}");
        assert!(message(&value).contains("4096"), "{value}");
        // At the model's own limit the load succeeds.
        let (status, value) = call(
            &router,
            Method::POST,
            "/models/load",
            r#"{"model":"capped","context_tokens":4096}"#,
            true,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        let (status, _) = call(&router, Method::GET, "/health", "", false).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn absurd_expires_days_are_400_and_server_stays_healthy() {
        let (router, _dir) = test_router();
        for days in ["9223372036854775807", "3651", "0", "-3"] {
            let body = format!(r#"{{"name":"k","expires_days":{days}}}"#);
            let (status, value) = call(&router, Method::POST, "/v1/keys", &body, true).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {value}");
            assert!(message(&value).contains("expires_days"), "{value}");
        }
        // No key was created by the rejections and the server
        // still answers. A valid create writes to the key
        // store, so it is covered by the boundary check below
        // plus the apikeys tests, not here.
        let (status, _) = call(&router, Method::GET, "/health", "", false).await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = call(&router, Method::GET, "/v1/keys", "", true).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn absurd_dimensions_are_400_and_server_stays_healthy() {
        let (router, dir) = test_router();
        model_file(dir.path(), "alpha");
        load_alpha(&router).await;
        for dimensions in ["4294967295", "65537", "0"] {
            let body = format!(r#"{{"model":"alpha","input":"hi","dimensions":{dimensions}}}"#);
            let (status, value) = call(&router, Method::POST, "/v1/embeddings", &body, false).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {value}");
            assert!(message(&value).contains("dimensions"), "{value}");
        }
        // The mock model's real length still works.
        let (status, value) = call(
            &router,
            Method::POST,
            "/v1/embeddings",
            r#"{"model":"alpha","input":"hi","dimensions":8}"#,
            false,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        normal_completion(&router).await;
    }

    #[test]
    fn dropping_the_handler_future_cancels_the_token() {
        // The disconnect path: the guard lives in the handler
        // future while it waits on the blocking task, so
        // dropping that future (what axum does when the client
        // goes away) must fire the cancellation token.
        let token = CancellationToken::new();
        let guard = CancelOnDrop::new(token.clone());
        let future = async move {
            let _guard = guard;
            std::future::pending::<()>().await;
        };
        assert!(!token.is_cancelled());
        drop(future);
        assert!(token.is_cancelled());
    }

    #[test]
    fn a_disarmed_guard_does_not_cancel() {
        // Normal completion disarms the guard first, so a
        // finished request is not marked cancelled afterwards.
        let token = CancellationToken::new();
        let mut guard = CancelOnDrop::new(token.clone());
        guard.disarm();
        drop(guard);
        assert!(!token.is_cancelled());
    }

    #[test]
    fn bearer_scheme_is_case_insensitive() {
        for header in ["Bearer abc", "bearer abc", "BEARER abc", "BeArEr abc"] {
            let mut headers = HeaderMap::new();
            headers.insert(axum::http::header::AUTHORIZATION, header.parse().unwrap());
            assert_eq!(bearer_token(&headers), "abc", "{header}");
        }
        for header in ["Basic abc", "Bearer", "abc", ""] {
            let mut headers = HeaderMap::new();
            headers.insert(axum::http::header::AUTHORIZATION, header.parse().unwrap());
            assert_eq!(bearer_token(&headers), "", "{header}");
        }
        assert_eq!(bearer_token(&HeaderMap::new()), "");
    }

    #[tokio::test]
    async fn admin_401_carries_the_bearer_challenge() {
        let (router, dir) = test_router();
        model_file(dir.path(), "alpha");
        let req = Request::builder()
            .method(Method::POST)
            .uri("/models/load")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"alpha"}"#))
            .unwrap();
        let resp = router.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer")
        );
        // The right token loads the model, and a success
        // carries no challenge. (A lowercase scheme is
        // accepted by `bearer_token` above; end to end it
        // also needs the router guard to parse it the same
        // way.)
        let req = Request::builder()
            .method(Method::POST)
            .uri("/models/load")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {TOKEN}"))
            .body(Body::from(r#"{"model":"alpha","context_tokens":2048}"#))
            .unwrap();
        let resp = router.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers()
                .get(axum::http::header::WWW_AUTHENTICATE)
                .is_none()
        );
    }

    #[tokio::test]
    async fn unbounded_lists_are_400_naming_the_field() {
        let (router, _dir) = test_router();
        // No model is loaded: the caps are checked before
        // admission, so an over-cap list is a 400 and an
        // at-cap list falls through to the 409 for no model.
        let messages = |n: usize| {
            let turns: Vec<Value> = (0..n)
                .map(|_| json!({"role": "user", "content": "hi"}))
                .collect();
            json!({"model": "alpha", "messages": turns}).to_string()
        };
        let (status, value) = call(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &messages(MAX_MESSAGES + 1),
            false,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert!(message(&value).contains("messages"), "{value}");
        let (status, _) = call(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &messages(MAX_MESSAGES),
            false,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);

        let stop = |n: usize, len: usize| {
            let sequences: Vec<String> = (0..n).map(|_| "x".repeat(len)).collect();
            json!({"model": "alpha", "prompt": "hi", "stop": sequences}).to_string()
        };
        for body in [
            stop(MAX_STOP_SEQUENCES + 1, 1),
            stop(1, MAX_STOP_SEQUENCE_BYTES + 1),
        ] {
            let (status, value) =
                call(&router, Method::POST, "/v1/completions", &body, false).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
            assert!(message(&value).contains("stop"), "{value}");
        }
        let (status, _) = call(
            &router,
            Method::POST,
            "/v1/completions",
            &stop(MAX_STOP_SEQUENCES, MAX_STOP_SEQUENCE_BYTES),
            false,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);

        let tools = |n: usize| {
            let list: Vec<Value> = (0..n)
                .map(|i| {
                    json!({"type": "function",
                           "function": {"name": format!("tool_{i}")}})
                })
                .collect();
            json!({"model": "alpha",
                   "messages": [{"role": "user", "content": "hi"}],
                   "tools": list})
            .to_string()
        };
        let (status, value) = call(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &tools(MAX_TOOLS + 1),
            false,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert!(message(&value).contains("tools"), "{value}");
        let (status, _) = call(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &tools(MAX_TOOLS),
            false,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);

        let bias: serde_json::Map<String, Value> = (0..=MAX_LOGIT_BIAS_ENTRIES)
            .map(|i| (i.to_string(), json!(1)))
            .collect();
        let body = json!({"model": "alpha", "prompt": "hi",
                          "logit_bias": bias})
        .to_string();
        let (status, value) = call(&router, Method::POST, "/v1/completions", &body, false).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
        assert!(message(&value).contains("logit_bias"), "{value}");
    }

    #[tokio::test]
    async fn body_over_the_cap_is_413_and_a_large_prompt_still_fits() {
        let (router, _dir) = test_router();
        // Over the 8 MiB cap: refused by the extractor, with
        // the limit named, before any handler code runs.
        let body = json!({"model": "alpha",
                          "prompt": "x".repeat(MAX_BODY_BYTES)})
        .to_string();
        let (status, value) = call(&router, Method::POST, "/v1/completions", &body, false).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{value}");
        assert!(message(&value).contains("too large"), "{value}");
        // A 3 MiB prompt is over axum's old 2 MiB default but
        // well under the cap: it reaches the handler and gets
        // the ordinary no-model 409, so large prompts work.
        let body = json!({"model": "alpha",
                          "prompt": "x".repeat(3 * 1024 * 1024)})
        .to_string();
        let (status, _) = call(&router, Method::POST, "/v1/completions", &body, false).await;
        assert_eq!(status, StatusCode::CONFLICT);
    }

    /// Feed pieces through a fresh filter and collect what a
    /// client would receive, finish flush included.
    fn filtered(pieces: &[&str]) -> String {
        let mut filter = DelegateStreamFilter::default();
        let mut out = String::new();
        for piece in pieces {
            out.push_str(&filter.push(piece));
        }
        out.push_str(&filter.finish());
        out
    }

    #[test]
    fn delegate_filter_streams_plain_prose_piece_by_piece() {
        let mut filter = DelegateStreamFilter::default();
        // Each piece is sendable at once: nothing is held
        // back waiting for the end of the turn.
        assert_eq!(filter.push("final "), "final ");
        assert_eq!(filter.push("answer "), "answer ");
        assert_eq!(filter.push("here"), "here");
        assert_eq!(filter.finish(), "");
        // A lone angle bracket that turns out not to be the
        // tag is held for one piece, then released.
        assert_eq!(filtered(&["a <", " b"]), "a < b");
        assert_eq!(filtered(&["x <tool", "box> y"]), "x <toolbox> y");
    }

    #[test]
    fn delegate_filter_never_streams_delegate_markup() {
        // Tagged form, split across pieces at every seam.
        let out = filtered(&[
            "<tool_",
            "call>{\"name\": \"delegate\", \"arguments\": ",
            "{\"mission\": \"code\", \"task\": \"x\"}}</tool_call>",
            "trailing prose",
        ]);
        assert_eq!(out, "");
        // Bare JSON form.
        let out = filtered(&[
            "{\"name\": \"delegate\", ",
            "\"arguments\": {\"mission\": \"code\"}}",
            "trailing prose",
        ]);
        assert_eq!(out, "");
        // Prose before the call already streamed and stays;
        // the markup and the rest of the turn do not.
        let out = filtered(&[
            "Let me check. ",
            "<tool_call>{\"name\": \"delegate\", \"arguments\": {}}</tool_call>",
            "more prose",
        ]);
        assert_eq!(out, "Let me check. ");
        // An unclosed tag holding a delegate call is dropped
        // at the end of the turn, not flushed.
        let out = filtered(&["<tool_call>{\"name\": \"delegate\", \"arguments\": {}}"]);
        assert_eq!(out, "");
    }

    #[test]
    fn delegate_filter_passes_non_delegate_markup_and_json() {
        // A user tool call keeps the old verbatim behaviour.
        let block = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>";
        assert_eq!(filtered(&[block]), block);
        // A JSON object in the answer is held only until it
        // closes, then emitted whole.
        let mut filter = DelegateStreamFilter::default();
        assert_eq!(filter.push("config: {\"name\": \"falcon\", "), "config: ");
        assert_eq!(
            filter.push("\"debug\": true} done"),
            "{\"name\": \"falcon\", \"debug\": true} done"
        );
        // Braces that cannot open a JSON object stream at
        // once, and nested braces inside strings do not end
        // the object early.
        assert_eq!(
            filtered(&["fn main() { println!(\"hi\"); }"]),
            "fn main() { println!(\"hi\"); }"
        );
        assert_eq!(
            filtered(&["{\"name\": \"x\", \"arguments\": {\"q\": \"} not end\"}}"]),
            "{\"name\": \"x\", \"arguments\": {\"q\": \"} not end\"}}"
        );
        // An object that never closes flushes verbatim at
        // the end of the turn instead of being lost.
        assert_eq!(
            filtered(&["{\"name\": \"falcon\""]),
            "{\"name\": \"falcon\""
        );
    }

    #[tokio::test]
    async fn filtered_drain_streams_pieces_and_suppresses_delegate_turn() {
        // One primary turn that delegates, then the synthesis
        // turn: the client sees the synthesis pieces, never
        // the markup, and no final chunk or [DONE] from the
        // drain itself.
        let (sse_tx, mut sse_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
        let sink = FilteredSink {
            tx: sse_tx,
            model: "alpha".to_string(),
            id: "chatcmpl-test".to_string(),
            created: 1,
        };
        let run_turn = |pieces: Vec<&'static str>, sink: FilteredSink| {
            tokio::task::spawn_blocking(move || {
                let (tx, rx) = std::sync::mpsc::channel();
                for piece in pieces {
                    tx.send(GenerationEvent::Token(piece.to_string())).unwrap();
                }
                tx.send(GenerationEvent::Finished {
                    tokens_generated: 3,
                    reason: FinishReason::Stop,
                })
                .unwrap();
                drop(tx);
                let mut stream = GenerationStream::new(rx);
                let token = CancellationToken::new();
                drain_filtered(&mut stream, &[], None, &token, &sink)
            })
        };
        let out = run_turn(
            vec![
                "<tool_call>{\"name\": \"delegate\", ",
                "\"arguments\": {\"mission\": \"code\"}}</tool_call>",
            ],
            sink.clone(),
        )
        .await
        .unwrap();
        assert!(out.finished);
        // The full raw text is still the outcome, for the
        // delegation router to parse.
        assert!(out.text.contains("delegate"), "{}", out.text);
        let out = run_turn(vec!["final ", "answer ", "here"], sink)
            .await
            .unwrap();
        assert!(out.finished);
        assert_eq!(out.text, "final answer here");

        let mut wire = String::new();
        while let Ok(event) = sse_rx.try_recv() {
            wire.push_str(&format!("{:?}", event.unwrap()));
        }
        assert!(wire.contains("final "), "{wire}");
        assert!(wire.contains("answer "), "{wire}");
        assert!(wire.contains("here"), "{wire}");
        assert!(!wire.contains("tool_call"), "{wire}");
        assert!(!wire.contains("delegate"), "{wire}");
        assert!(!wire.contains("[DONE]"), "{wire}");
    }

    #[test]
    fn logprobs_and_logit_bias_defaults_pass_non_defaults_refuse() {
        let body = |extra: &str| -> SamplingBody {
            serde_json::from_str(&format!("{{{extra}}}")).unwrap()
        };
        // Defaults and omissions pass.
        for extra in [
            "",
            "\"logprobs\": false",
            "\"logprobs\": 0",
            "\"top_logprobs\": 0",
            "\"logit_bias\": {}",
            "\"logit_bias\": {\"1\": 0, \"2\": 0.0}",
            "\"user\": \"u-1\", \"store\": true, \"service_tier\": \"auto\"",
        ] {
            assert!(validate_sampling_body(&body(extra)).is_ok(), "{extra}");
        }
        // Non-defaults refuse, naming the field.
        for (extra, field) in [
            ("\"logprobs\": true", "logprobs"),
            ("\"logprobs\": 5", "logprobs"),
            ("\"logprobs\": \"yes\"", "logprobs"),
            ("\"top_logprobs\": 1", "top_logprobs"),
            ("\"top_logprobs\": 21", "top_logprobs"),
            ("\"logit_bias\": {\"1\": 1}", "logit_bias"),
            ("\"logit_bias\": {\"1\": -100}", "logit_bias"),
            ("\"logit_bias\": {\"1\": 1000}", "logit_bias"),
        ] {
            let err = validate_sampling_body(&body(extra)).unwrap_err();
            assert!(
                err.message().contains(field),
                "{extra} -> {}",
                err.message()
            );
            assert_eq!(err.status(), StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn logprobs_refusal_is_a_400_streaming_and_not() {
        let (router, dir) = test_router();
        model_file(dir.path(), "alpha");
        load_alpha(&router).await;
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}],
                    "logprobs":true,"top_logprobs":3}"#,
            ),
            (
                "/v1/chat/completions",
                r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}],
                    "stream":true,"logprobs":true}"#,
            ),
            (
                "/v1/completions",
                r#"{"model":"alpha","prompt":"hi","logit_bias":{"1":5}}"#,
            ),
            (
                "/v1/completions",
                r#"{"model":"alpha","prompt":"hi","stream":true,
                    "logit_bias":{"1":5}}"#,
            ),
        ] {
            let (status, value) = call(&router, Method::POST, uri, payload, false).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{payload} -> {value}");
        }
        // The defaults still generate, streaming included in
        // the validation path above; a plain default request
        // proves the server is healthy after the refusals.
        let (status, value) = call(
            &router,
            Method::POST,
            "/v1/chat/completions",
            r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}],
                "logprobs":false,"top_logprobs":0,"logit_bias":{"1":0},
                "max_tokens":4}"#,
            false,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        // Response timings ride along, with unknown KV reuse
        // as null on the mock backend, never a fake zero.
        assert!(value["timings"]["total_ms"].is_number(), "{value}");
        assert!(value["timings"]["kv_reused_tokens"].is_null(), "{value}");
        assert!(value["timings"]["prompt_eval_ms"].is_null(), "{value}");
    }

    #[test]
    fn bound_boundaries() {
        assert!(validate_expires_days(None).is_ok());
        assert!(validate_expires_days(Some(1)).is_ok());
        assert!(validate_expires_days(Some(MAX_EXPIRES_DAYS)).is_ok());
        assert!(validate_expires_days(Some(MAX_EXPIRES_DAYS + 1)).is_err());
        assert!(validate_context_tokens(1, None).is_ok());
        assert!(validate_context_tokens(MAX_CONTEXT_TOKENS, None).is_ok());
        assert!(validate_context_tokens(MAX_CONTEXT_TOKENS + 1, None).is_err());
        assert!(validate_context_tokens(4096, Some(4096)).is_ok());
        assert!(validate_context_tokens(4097, Some(4096)).is_err());
        // A zero or missing header value means unknown: only
        // the absolute cap applies.
        assert!(validate_context_tokens(4096, Some(0)).is_ok());
    }
}
