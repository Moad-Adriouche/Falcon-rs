//! Request bodies for the API. All fields are validated by the
//! handlers (and again by `falcon-inference` before a backend
//! sees them); unknown fields are rejected, so a typo fails
//! loudly instead of being silently ignored.

use serde::Deserialize;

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
    #[serde(flatten)]
    pub sampling: SamplingBody,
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
}
