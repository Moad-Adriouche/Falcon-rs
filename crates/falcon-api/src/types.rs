//! Request bodies for the API. All fields are validated by the
//! handlers (and again by `falcon-inference` before a backend
//! sees them); unknown fields are rejected, so a typo fails
//! loudly instead of being silently ignored.

use serde::Deserialize;

use falcon_inference::{ToolChoice, ToolDefinition};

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
/// field is optional; omitted fields use the engine defaults.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingBody {
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// One stop sequence, or a list of them.
    #[serde(default)]
    pub stop: Option<StopSequences>,
    /// Wall-clock limit for the generation, in seconds.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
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

/// `POST /v1/completions` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionRequestBody {
    /// Model name (file stem), as listed by `GET /v1/models`.
    pub model: String,
    /// Prompt text. Required: an empty prompt is a 400.
    pub prompt: String,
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
    pub content: String,
}

/// `POST /v1/chat/completions` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequestBody {
    /// Model name (file stem), as listed by `GET /v1/models`.
    pub model: String,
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
    /// Days until the key expires. Omitted means no expiry.
    #[serde(default)]
    pub expires_days: Option<i64>,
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
}

/// `POST /models/load` body.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadRequestBody {
    /// Model name (file stem), as listed by `GET /v1/models`.
    pub model: String,
    /// Context window in tokens. Default 4096.
    #[serde(default)]
    pub context_tokens: Option<u32>,
    /// Layers to offload to the GPU. 0 forces CPU-only.
    #[serde(default)]
    pub gpu_layers: Option<u32>,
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
    fn chat_tool_choice_string_forms_deserialize() {
        let body: ChatCompletionRequestBody = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"none"}"#,
        )
        .unwrap();
        assert!(body.tool_choice.unwrap().is_none());
    }
}
