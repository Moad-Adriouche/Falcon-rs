//! Request bodies for the API. All fields are validated by the
//! handlers (and again by `falcon-inference` before a backend
//! sees them); unknown fields are rejected, so a typo fails
//! loudly instead of being silently ignored. The common OpenAI
//! fields are named explicitly below, so a standard client is
//! not rejected for sending them; each one says whether it is
//! honoured, accepted and ignored, or refused at a
//! non-default value because it cannot be honoured yet.

use serde::Deserialize;

use falcon_inference::{ToolChoice, ToolDefinition};

/// Bounds for client-supplied numbers, enforced by the handlers
/// with a 400 naming the bound. Every numeric request field has
/// one: an unbounded value must never reach code that adds it
/// to an `Instant` (a panic there poisons the engine mutex and
/// leaks the scheduler lease), multiplies it into a timestamp
/// or a memory estimate, or hands it to a sampler. The bounds
/// are generous next to real use; they exist to stop absurd
/// values, not to second-guess plausible ones.

/// Longest generation timeout a client may ask for: one hour.
/// `Instant::now() + timeout` must stay far from overflow.
pub(crate) const MAX_TIMEOUT_SECS: u64 = 3600;
/// Longest queue wait a client may ask for. This matches the
/// mission queue bound: no request may hold a handler in the
/// admission queue for longer than that, however busy the
/// model stays.
pub(crate) const MAX_QUEUE_WAIT_SECS: u64 = 300;
/// Longest API key lifetime: ten years. Omit for no expiry.
pub(crate) const MAX_EXPIRES_DAYS: i64 = 3650;
/// Largest repeat penalty. Typical values are 1.0 to 1.3;
/// infinity and huge finite values are rejected.
pub(crate) const MAX_REPEAT_PENALTY: f32 = 10.0;
/// Absolute context cap, applied when the model's own
/// `context_length` is unknown. When the GGUF header carries
/// one, the tighter of the two wins.
pub(crate) const MAX_CONTEXT_TOKENS: u32 = 1_048_576;
/// Largest `max_tokens`: no generation can use more than the
/// largest context the server will load.
pub(crate) const MAX_MAX_TOKENS: u32 = MAX_CONTEXT_TOKENS;
/// Largest GPU layer request. Values above the model's layer
/// count mean "all layers" (the llama.cpp 999 convention), so
/// this only rejects absurd counts.
pub(crate) const MAX_GPU_LAYERS: u32 = 10_000;
/// Largest embedding `dimensions` value. It must still match
/// the model's real length exactly.
pub(crate) const MAX_DIMENSIONS: u32 = 65_536;
/// Largest `top_logprobs` (the OpenAI limit). Values above
/// zero are refused (see `SamplingBody::logprobs`); the bound
/// is checked first so an absurd value names the bound.
pub(crate) const MAX_TOP_LOGPROBS: u32 = 20;
/// Largest request body the JSON extractor will read: 8 MiB.
/// Generous next to a long prompt or a long chat history (a
/// full 128k-token prompt is well under 1 MiB of text), small
/// enough that one request cannot make the server buffer an
/// unbounded body before any field is validated. Enforced by
/// the extractor in `handlers.rs`; there is no body-limit
/// layer on the router.
pub(crate) const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
/// Most messages in one chat request. Real histories are far
/// shorter; the cap stops a list the template renderer and
/// the tokeniser would otherwise walk without bound.
pub(crate) const MAX_MESSAGES: usize = 512;
/// Most stop sequences in one request (OpenAI allows 4; this
/// is deliberately looser). Every token is matched against
/// every stop, so the count is a per-token cost.
pub(crate) const MAX_STOP_SEQUENCES: usize = 32;
/// Longest single stop sequence, in bytes. A stop is a short
/// marker, not a paragraph; the held-back tail in the stream
/// drain is bounded by this too.
pub(crate) const MAX_STOP_SEQUENCE_BYTES: usize = 1024;
/// Most tools in one chat request. Each tool is rendered
/// into the prompt, so an unbounded list is an unbounded
/// prompt built from a small request.
pub(crate) const MAX_TOOLS: usize = 128;
/// Most `logit_bias` entries. Non-zero biases are refused
/// (see `SamplingBody::logit_bias`), but entries are still
/// walked and bounded first, so no field is an unbounded
/// numeric input.
pub(crate) const MAX_LOGIT_BIAS_ENTRIES: usize = 512;
/// Most content parts in one message or prompt. Each part is
/// walked for validation, so the count is bounded like every
/// other client-supplied list.
pub(crate) const MAX_CONTENT_PARTS: usize = 64;

/// KV cache element types a load may request, the values
/// llama.cpp accepts for its context `type_k` / `type_v`.
/// Validated here so a typo is a 400 naming the allowed set,
/// never a silently ignored string.
pub(crate) const CACHE_TYPES: [&str; 9] = [
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1",
];

/// Validate one `cache_type_k` / `cache_type_v` value and
/// return it normalised to lower case, so stored and echoed
/// values are canonical whatever case the client sent.
pub(crate) fn validate_cache_type(
    field: &str,
    value: Option<&str>,
) -> Result<Option<String>, String> {
    match value {
        None => Ok(None),
        Some(text) => {
            let normalised = text.trim().to_ascii_lowercase();
            if CACHE_TYPES.contains(&normalised.as_str()) {
                Ok(Some(normalised))
            } else {
                Err(format!(
                    "{field} {text:?} is not a supported KV cache type (allowed: {})",
                    CACHE_TYPES.join(", ")
                ))
            }
        }
    }
}

/// `response_format` for the completion endpoints: only
/// `{"type": "json_object"}` is supported. Anything else is a
/// 400; `json_schema` needs schema-to-grammar conversion the
/// binding does not expose without its `common` feature.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponseFormatBody {
    #[serde(rename = "type")]
    pub kind: String,
}

/// Sampling settings shared by the completion endpoints. Every
/// field is optional; omitted fields use the server defaults
/// (`[api.sampling]`), then the engine defaults.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingBody {
    /// Generation cap, 1 to `MAX_MAX_TOKENS`.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// OpenAI's newer name for `max_tokens`. Honoured the same;
    /// `max_tokens` wins when both are sent.
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    /// Sampling temperature, finite, 0.0 to 2.0.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-k filtering, 0 to 100. 0 disables it.
    #[serde(default)]
    pub top_k: Option<i32>,
    /// Top-p filtering, finite, (0.0, 1.0].
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Repeat penalty, finite, (0.0, `MAX_REPEAT_PENALTY`].
    /// 1.0 disables it.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// Min-p filtering, [0.0, 1.0]. 0 disables it.
    #[serde(default)]
    pub min_p: Option<f32>,
    /// Sampler seed: the same seed, model and prompt repeat the
    /// run. Greedy decoding (temperature 0) ignores it. Any
    /// u64 is a valid seed, so the type is the bound.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Presence penalty, -2.0 to 2.0. Mapped to the sampler's
    /// own presence penalty, not approximated.
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Frequency penalty, -2.0 to 2.0. Mapped to the sampler's
    /// own frequency penalty, not approximated.
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// One stop sequence, or a list of them.
    #[serde(default)]
    pub stop: Option<StopSequences>,
    /// Wall-clock limit for the generation, in seconds:
    /// 1 to `MAX_TIMEOUT_SECS`.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// How long this request may wait in the admission queue
    /// when the model is busy, in seconds: 0 to
    /// `MAX_QUEUE_WAIT_SECS`. This is a Falcon extension, like
    /// `timeout_secs` and `flash_attn`. Omitted means the
    /// server default for the request kind (a short bound for
    /// plain work, a longer one for mission work); 0 opts out
    /// of queueing and answers 409 at once when the model is
    /// busy. The wait is separate from `timeout_secs`, which
    /// still bounds the generation itself once admitted.
    #[serde(default)]
    pub queue_wait_secs: Option<u64>,
    /// Ask the backend for flash attention for this request.
    /// Threaded to `GenerationRequest::flash_attn`, which the
    /// llama.cpp backend applies when it creates the context
    /// (first generation after a load; a later change only
    /// warns there and keeps the existing context). Omitted
    /// means the value requested at load time, else off. An
    /// explicit value here wins over the load-time one.
    #[serde(default)]
    pub flash_attn: Option<bool>,
    // Common OpenAI fields below. `n` is checked (only 1 is
    // supported). logprobs, top_logprobs and logit_bias are
    // checked too: a non-default value is a clear 400, because
    // no per-token logprob or logit bias reaches the sampler
    // today and silently ignoring the request would break
    // client expectations without telling the client. The
    // defaults (logprobs false or 0, top_logprobs 0, an empty
    // or all-zero logit_bias) are accepted, so standard
    // clients that always send the fields keep working. The
    // rest are accepted and ignored, because rejecting them
    // breaks standard clients for no gain: user, metadata,
    // store and service_tier are bookkeeping on OpenAI's
    // side, parallel_tool_calls has no effect because tool
    // calls here are prompt-based, reasoning_effort has no
    // local equivalent.
    /// Number of choices. Only 1 is supported; anything else
    /// is a 400 rather than a silently single choice.
    #[serde(default)]
    pub n: Option<u32>,
    /// `false` or `0` (the defaults) are accepted. `true` or
    /// a positive count is a 400: logprobs are not returned.
    #[serde(default)]
    pub logprobs: Option<serde_json::Value>,
    /// 0 is accepted; above 0 is a 400, and above
    /// `MAX_TOP_LOGPROBS` names the bound.
    #[serde(default)]
    pub top_logprobs: Option<u32>,
    /// An empty object, or entries that are all zero, are
    /// accepted. Any non-zero bias is a 400: logit_bias is
    /// not applied to the sampler.
    #[serde(default)]
    pub logit_bias: Option<serde_json::Value>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub service_tier: Option<String>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

/// A stop sequence given as one string or a list.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSequences {
    One(String),
    Many(Vec<String>),
}

impl StopSequences {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopSequences::One(s) => vec![s],
            StopSequences::Many(v) => v,
        }
    }
}

/// One part of a content-part array, the OpenAI chat shape:
/// `{"type": "text", "text": "..."}` or
/// `{"type": "image_url", "image_url": {"url": "..."}}`.
/// Fields are optional at parse time so validation can name
/// exactly what is missing or wrong in a 400, instead of a
/// generic deserialisation error.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrlPart>,
}

/// The `image_url` object of an image content part. `detail`
/// is OpenAI's resolution hint: "auto", "low" or "high".
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageUrlPart {
    pub url: String,
    #[serde(default)]
    pub detail: Option<String>,
}

/// Flatten content parts to plain text, validating every
/// part. Text parts concatenate in order with no separator
/// added, so `["Hello ", "world"]` is `"Hello world"`.
/// Image parts are validated (shape, URL scheme, detail)
/// and then rejected: no vision backend exists yet, and an
/// image must never be silently dropped while the text
/// around it is answered as if the image was seen. `field`
/// names the request field in error messages ("content" or
/// "prompt").
fn parts_to_text(parts: &[ContentPart], field: &str) -> Result<String, String> {
    if parts.is_empty() {
        return Err(format!(
            "{field} parts must not be empty: send at least one text part, or a plain string"
        ));
    }
    if parts.len() > MAX_CONTENT_PARTS {
        return Err(format!(
            "{field} has {} parts, out of range (at most {MAX_CONTENT_PARTS} parts)",
            parts.len()
        ));
    }
    let mut text = String::new();
    for (index, part) in parts.iter().enumerate() {
        match part.kind.as_str() {
            "text" => {
                if part.image_url.is_some() {
                    return Err(format!(
                        "{field} part {index} has type \"text\" but also carries image_url"
                    ));
                }
                let piece = part.text.as_deref().ok_or_else(|| {
                    format!("{field} part {index} has type \"text\" but no text field")
                })?;
                text.push_str(piece);
            }
            "image_url" => {
                if part.text.is_some() {
                    return Err(format!(
                        "{field} part {index} has type \"image_url\" but also carries text"
                    ));
                }
                let image = part.image_url.as_ref().ok_or_else(|| {
                    format!("{field} part {index} has type \"image_url\" but no image_url object")
                })?;
                let url = image.url.trim();
                if url.is_empty() {
                    return Err(format!(
                        "{field} part {index} image_url.url must not be empty"
                    ));
                }
                // Only the schemes an OpenAI client sends: a
                // remote URL or an inline data URL. Anything
                // else (file:, ftp:, a bare path) is refused
                // here, before any future vision backend
                // could be tricked into fetching it.
                if !(url.starts_with("http://")
                    || url.starts_with("https://")
                    || url.starts_with("data:image/"))
                {
                    return Err(format!(
                        "{field} part {index} image_url.url must start with http://, https:// or data:image/"
                    ));
                }
                if let Some(detail) = &image.detail {
                    if !matches!(detail.as_str(), "auto" | "low" | "high") {
                        return Err(format!(
                            "{field} part {index} image_url.detail {detail:?} is not supported (allowed: auto, low, high)"
                        ));
                    }
                }
                return Err(format!(
                    "{field} part {index} is an image_url part: image input is not supported yet because no vision backend is available; remove the image part and send text only"
                ));
            }
            other => {
                return Err(format!(
                    "{field} part {index} has unsupported type {other:?}: only \"text\" parts are supported (\"image_url\" parts are rejected until a vision backend exists)"
                ));
            }
        }
    }
    Ok(text)
}

/// Chat message content: a plain string (the original shape,
/// unchanged byte for byte) or an array of content parts.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// The plain text of this content, or a message naming
    /// why it cannot be served (see `parts_to_text`).
    pub fn to_text(&self, field: &str) -> Result<String, String> {
        match self {
            MessageContent::Text(text) => Ok(text.clone()),
            MessageContent::Parts(parts) => parts_to_text(parts, field),
        }
    }
}

/// Completion prompt: a plain string (the original shape,
/// unchanged byte for byte), an array of content parts
/// (same validation as chat content), or a one-element
/// array of strings, which some OpenAI clients send. A
/// longer string array is several prompts; only one choice
/// is generated here, so it is a 400 rather than a silent
/// join. Token-id arrays are not accepted.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum PromptBody {
    Text(String),
    Parts(Vec<ContentPart>),
    Prompts(Vec<String>),
}

impl PromptBody {
    /// The plain prompt text, or a message naming why it
    /// cannot be served.
    pub fn to_text(&self) -> Result<String, String> {
        match self {
            PromptBody::Text(text) => Ok(text.clone()),
            PromptBody::Parts(parts) => parts_to_text(parts, "prompt"),
            PromptBody::Prompts(prompts) => match prompts.len() {
                0 => Err("prompt array must not be empty: send one prompt string".to_string()),
                1 => Ok(prompts[0].clone()),
                n => Err(format!(
                    "prompt array has {n} prompts: only one prompt is supported, send a single string"
                )),
            },
        }
    }
}

/// `POST /v1/completions` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionRequestBody {
    /// Model name (file stem), as listed by `GET /v1/models`.
    pub model: String,
    /// Prompt text, or content parts. Required: an empty
    /// prompt is a 400.
    pub prompt: PromptBody,
    #[serde(default)]
    pub stream: bool,
    /// JSON mode: `{"type": "json_object"}` constrains sampling
    /// to valid JSON. Only that type is accepted.
    #[serde(default)]
    pub response_format: Option<ResponseFormatBody>,
    #[serde(flatten)]
    pub sampling: SamplingBody,
}

/// One turn of a conversation, `POST /v1/chat/completions`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessageBody {
    pub role: String,
    /// Plain string, or an array of content parts. Text
    /// parts are served; image_url parts are a clear 400
    /// until a vision backend exists, never dropped.
    pub content: MessageContent,
    /// Sender name (OpenAI). Accepted; the chat template renders
    /// role and content only.
    #[serde(default)]
    pub name: Option<String>,
    /// Tool calls on an assistant turn, or the id a tool turn
    /// answers. Accepted so histories round-trip; rendering
    /// uses role and content only.
    #[serde(default)]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// `POST /v1/chat/completions` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequestBody {
    /// Model name (file stem), as listed by `GET /v1/models`.
    /// Optional when `mission` names the model instead; with
    /// neither, the request is a 400. When both are sent the
    /// mission wins, since it also carries sampling defaults.
    #[serde(default)]
    pub model: String,
    /// Mission name from `[missions.<name>]` in the config.
    /// Routes the request to that mission's model (loading it
    /// first, swapping if the budget requires), applies its
    /// system prompt and sampling defaults, and queues
    /// instead of answering 409 when the model is busy.
    /// Absent means today's plain model behaviour.
    #[serde(default)]
    pub mission: Option<String>,
    /// Let the mission delegate subtasks to the missions in
    /// its `can_delegate_to` list. Only with `mission`, and
    /// only when that list is non-empty.
    #[serde(default)]
    pub delegate: bool,
    pub messages: Vec<ChatMessageBody>,
    #[serde(default)]
    pub stream: bool,
    /// JSON mode, as on `/v1/completions`.
    #[serde(default)]
    pub response_format: Option<ResponseFormatBody>,
    /// Function tools the model may call. Prompt-based only: the
    /// tools are rendered into the conversation and the reply is
    /// parsed back into calls. Nothing is executed.
    #[serde(default)]
    pub tools: Option<Vec<ToolDefinition>>,
    /// "auto", "none", or a named function choice. Defaults to
    /// "auto" when tools are given.
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,
    #[serde(flatten)]
    pub sampling: SamplingBody,
}

/// `POST /v1/keys` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateKeyRequestBody {
    /// Human-readable name for the key.
    pub name: String,
    /// Days until the key expires, 1 to `MAX_EXPIRES_DAYS`.
    /// Omitted means no expiry.
    #[serde(default)]
    pub expires_days: Option<i64>,
    /// Key scope: "admin" (default) or "chat" (generation and
    /// read endpoints only).
    #[serde(default)]
    pub scope: Option<String>,
}

/// One input text, or a list of them, for `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    One(String),
    Many(Vec<String>),
}

impl EmbeddingInput {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            EmbeddingInput::One(s) => vec![s],
            EmbeddingInput::Many(v) => v,
        }
    }
}

/// `POST /v1/embeddings` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingRequestBody {
    /// Model name (file stem), as listed by `GET /v1/models`.
    pub model: String,
    /// One text, or a list of texts.
    pub input: EmbeddingInput,
    /// Only "float" is supported; "base64" is a 400.
    #[serde(default)]
    pub encoding_format: Option<String>,
    /// Requested vector length, 1 to `MAX_DIMENSIONS`.
    /// Checked against the model's real length: a mismatch is
    /// a 400, never a truncated or padded vector.
    #[serde(default)]
    pub dimensions: Option<u32>,
    /// Accepted and ignored (OpenAI bookkeeping).
    #[serde(default)]
    pub user: Option<String>,
}

/// `POST /models/load` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadRequestBody {
    /// Model name (file stem), as listed by `GET /v1/models`.
    pub model: String,
    /// Context window in tokens, 1 to `MAX_CONTEXT_TOKENS`
    /// and no more than the model's own `context_length` when
    /// the GGUF header carries one. Default 4096.
    #[serde(default)]
    pub context_tokens: Option<u32>,
    /// Layers to offload to the GPU, 0 to `MAX_GPU_LAYERS`.
    /// 0 forces CPU-only; above the model's layer count means
    /// all layers.
    #[serde(default)]
    pub gpu_layers: Option<u32>,
    /// KV cache element type for keys, one of `CACHE_TYPES`
    /// (for example "q8_0" to halve the KV cache). Validated
    /// and stored with the loaded model, and echoed in the
    /// load response, `GET /runtime` and
    /// `GET /v1/models/{id}`. Threaded to context creation
    /// on the first generation after load
    /// (`GenerationRequest::cache_type_k`); a later change
    /// needs a reload, mismatches warn and are ignored.
    /// Responses carry `cache_type_applied: true`.
    #[serde(default)]
    pub cache_type_k: Option<String>,
    /// KV cache element type for values, as `cache_type_k`.
    #[serde(default)]
    pub cache_type_v: Option<String>,
    /// Ask for flash attention as this model's default.
    /// Generations
    /// for the model thread it to
    /// `GenerationRequest::flash_attn` unless the request
    /// sends its own `flash_attn`. The backend applies it
    /// when it creates the context and warns, continuing
    /// without it, when the architecture cannot honour it.
    #[serde(default)]
    pub flash_attn: Option<bool>,
}

/// `POST /models/unload` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnloadRequestBody {
    /// Model name (file stem).
    pub model: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_sequence_accepts_a_string_or_a_list() {
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","stop":"END"}"#).unwrap();
        assert_eq!(
            body.sampling.stop.unwrap().into_vec(),
            vec!["END".to_string()]
        );
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","stop":["a","b"]}"#).unwrap();
        assert_eq!(
            body.sampling.stop.unwrap().into_vec(),
            vec!["a".to_string(), "b".to_string()]
        );
    }

    #[test]
    fn seed_and_min_p_deserialize() {
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","seed":42,"min_p":0.05}"#).unwrap();
        assert_eq!(body.sampling.seed, Some(42));
        assert_eq!(body.sampling.min_p, Some(0.05));
    }

    #[test]
    fn common_openai_fields_are_accepted() {
        // Parsing accepts the fields so validation can name
        // them in a 400; logprobs true with top_logprobs 3
        // parses here and is refused by the handlers, which
        // the handler tests cover.
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi","name":"bob"}],
            "presence_penalty":0.5,"frequency_penalty":-0.5,"logprobs":true,
            "top_logprobs":3,"n":1,"user":"u-1","seed":7,
            "max_completion_tokens":16,"parallel_tool_calls":false}"#,
        )
        .unwrap();
        assert_eq!(body.sampling.presence_penalty, Some(0.5));
        assert_eq!(body.sampling.frequency_penalty, Some(-0.5));
        assert_eq!(body.sampling.n, Some(1));
        assert_eq!(body.sampling.max_completion_tokens, Some(16));
        assert_eq!(body.messages[0].name.as_deref(), Some("bob"));
        let body: EmbeddingRequestBody = serde_json::from_str(
            r#"{"model":"m","input":"hi","encoding_format":"float","user":"u-1"}"#,
        )
        .unwrap();
        assert_eq!(body.encoding_format.as_deref(), Some("float"));
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let parsed: Result<CompletionRequestBody, _> =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","temprature":0.5}"#);
        assert!(parsed.is_err());
    }

    #[test]
    fn missing_prompt_is_rejected() {
        let parsed: Result<CompletionRequestBody, _> = serde_json::from_str(r#"{"model":"m"}"#);
        assert!(parsed.is_err());
    }

    #[test]
    fn response_format_json_object_is_accepted() {
        let body: CompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","prompt":"hi","response_format":{"type":"json_object"}}"#,
        )
        .unwrap();
        assert_eq!(body.response_format.unwrap().kind, "json_object");
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#,
        )
        .unwrap();
        assert_eq!(body.response_format.unwrap().kind, "json_object");
    }

    #[test]
    fn chat_tools_and_choice_deserialize() {
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"get_weather","description":"d",
            "parameters":{"type":"object"}}}],
            "tool_choice":{"type":"function","function":{"name":"get_weather"}}}"#,
        )
        .unwrap();
        let tools = body.tools.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "get_weather");
        assert_eq!(tools[0].function.description.as_deref(), Some("d"));
        assert!(body.tool_choice.is_some());
    }

    #[test]
    fn chat_mission_fields_deserialize_and_default() {
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"mission":"chat","delegate":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(body.mission.as_deref(), Some("chat"));
        assert!(body.delegate);
        assert_eq!(body.model, "");
        let body: ChatCompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#)
                .unwrap();
        assert_eq!(body.mission, None);
        assert!(!body.delegate);
    }

    #[test]
    fn string_content_and_prompt_are_byte_identical() {
        // The original shapes must keep working exactly: no
        // trimming, no separator, unicode untouched.
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"  hi\nthere  "}]}"#,
        )
        .unwrap();
        assert_eq!(
            body.messages[0].content.to_text("content").unwrap(),
            "  hi\nthere  "
        );
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":"  hi\nthere  "}"#).unwrap();
        assert_eq!(body.prompt.to_text().unwrap(), "  hi\nthere  ");
    }

    #[test]
    fn text_parts_concatenate_in_order() {
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":[
                {"type":"text","text":"Hello "},
                {"type":"text","text":"world"}]}]}"#,
        )
        .unwrap();
        assert_eq!(
            body.messages[0].content.to_text("content").unwrap(),
            "Hello world"
        );
        let body: CompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","prompt":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}"#,
        )
        .unwrap();
        assert_eq!(body.prompt.to_text().unwrap(), "ab");
    }

    #[test]
    fn image_parts_are_validated_then_rejected_clearly() {
        for (content, needle) in [
            (
                r#"[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"https://example.com/x.png","detail":"low"}}]"#,
                "image input is not supported yet",
            ),
            (
                r#"[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]"#,
                "image input is not supported yet",
            ),
            (
                r#"[{"type":"image_url","image_url":{"url":"file:///etc/passwd"}}]"#,
                "must start with http://",
            ),
            (
                r#"[{"type":"image_url","image_url":{"url":"https://example.com/x.png","detail":"ultra"}}]"#,
                "detail",
            ),
            (r#"[{"type":"image_url"}]"#, "no image_url object"),
            (r#"[{"type":"text"}]"#, "no text field"),
            (r#"[{"type":"input_audio"}]"#, "unsupported type"),
            (r#"[]"#, "must not be empty"),
        ] {
            let body: ChatCompletionRequestBody = serde_json::from_str(&format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":{content}}}]}}"#
            ))
            .unwrap();
            let err = body.messages[0].content.to_text("content").unwrap_err();
            assert!(err.contains(needle), "{content}: {err}");
        }
    }

    #[test]
    fn prompt_string_array_rules() {
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":["only"]}"#).unwrap();
        assert_eq!(body.prompt.to_text().unwrap(), "only");
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":["a","b"]}"#).unwrap();
        assert!(
            body.prompt
                .to_text()
                .unwrap_err()
                .contains("only one prompt")
        );
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":[]}"#).unwrap();
        assert!(body.prompt.to_text().is_err());
    }

    #[test]
    fn cache_types_validate_and_normalise() {
        assert_eq!(validate_cache_type("cache_type_k", None).unwrap(), None);
        assert_eq!(
            validate_cache_type("cache_type_k", Some("Q8_0"))
                .unwrap()
                .as_deref(),
            Some("q8_0")
        );
        let err = validate_cache_type("cache_type_v", Some("q3_k")).unwrap_err();
        assert!(err.contains("cache_type_v"), "{err}");
        assert!(err.contains("q8_0"), "{err}");
    }

    #[test]
    fn load_and_sampling_flash_and_cache_fields_deserialize() {
        let body: LoadRequestBody = serde_json::from_str(
            r#"{"model":"m","cache_type_k":"q8_0","cache_type_v":"f16","flash_attn":true}"#,
        )
        .unwrap();
        assert_eq!(body.cache_type_k.as_deref(), Some("q8_0"));
        assert_eq!(body.cache_type_v.as_deref(), Some("f16"));
        assert_eq!(body.flash_attn, Some(true));
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","flash_attn":false}"#).unwrap();
        assert_eq!(body.sampling.flash_attn, Some(false));
        // Omitted stays omitted, so load-time defaults can win.
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":"hi"}"#).unwrap();
        assert_eq!(body.sampling.flash_attn, None);
    }

    #[test]
    fn queue_wait_secs_deserializes_and_defaults_to_omitted() {
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","queue_wait_secs":0}"#).unwrap();
        assert_eq!(body.sampling.queue_wait_secs, Some(0));
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
            "queue_wait_secs":45}"#,
        )
        .unwrap();
        assert_eq!(body.sampling.queue_wait_secs, Some(45));
        // Omitted stays omitted, so the handler can apply the
        // plain or mission default for the request kind.
        let body: CompletionRequestBody =
            serde_json::from_str(r#"{"model":"m","prompt":"hi"}"#).unwrap();
        assert_eq!(body.sampling.queue_wait_secs, None);
    }

    #[test]
    fn chat_tool_choice_string_forms_deserialize() {
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"none"}"#,
        )
        .unwrap();
        assert!(body.tool_choice.unwrap().is_none());
    }
}
