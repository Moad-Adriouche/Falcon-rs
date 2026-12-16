//! Prompt-based tool calling, shared by the API and the CLI.
//!
//! There is no tool executor anywhere in FALCON: the model is
//! told about the tools in plain text, and its reply is parsed
//! back into structured calls. The caller decides what to do
//! with the calls; nothing here runs them.

use falcon_backends::{ChatMessage, ChatRole};
use serde::Deserialize;

/// One function tool, in the OpenAI shape.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionDefinition,
}

/// The function itself: name, what it does, its arguments.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

/// Which tools the model may call. `auto` means any listed tool,
/// `none` means none, a named choice restricts it to one tool.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Named {
        #[serde(rename = "type")]
        kind: String,
        function: NamedFunction,
    },
    Simple(String),
}

/// The named function in a `{"type": "function", ...}` choice.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedFunction {
    pub name: String,
}

impl ToolChoice {
    /// True when the choice forbids every tool call.
    pub fn is_none(&self) -> bool {
        matches!(self, ToolChoice::Simple(s) if s == "none")
    }

    /// The one tool a named choice allows, if the choice names one.
    pub fn named(&self) -> Option<&str> {
        match self {
            ToolChoice::Named { function, .. } => Some(&function.name),
            ToolChoice::Simple(_) => None,
        }
    }
}

/// One parsed call: which function, with which arguments.
/// `arguments` keeps the raw JSON so the caller can pass it on
/// as-is; it is always an object.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: serde_json::Value,
}

impl ToolCall {
    /// The arguments as a compact JSON string, as OpenAI returns
    /// them in `function.arguments`.
    pub fn arguments_json(&self) -> String {
        serde_json::to_string(&self.arguments).unwrap_or_else(|_| "{}".to_string())
    }
}

/// Render the instruction that tells the model about the tools.
/// When `choice` names one tool, only that tool is listed.
pub fn render_tool_instruction(tools: &[ToolDefinition], choice: &ToolChoice) -> String {
    let mut out = String::from(
        "You have access to the following tools. To call one, reply with only a JSON object \
         in one of these two forms:\n\
         <tool_call>{\"name\": \"<tool name>\", \"arguments\": {<arguments as JSON>}}</tool_call>\n\
         or a bare JSON object {\"name\": \"<tool name>\", \"arguments\": {<arguments as JSON>}}.\n\
         Call a tool when the user asks for something a tool can do; otherwise answer normally \
         in plain text. Do not run any tool yourself and do not invent results: only emit the call.\n\n\
         Available tools:\n",
    );
    for tool in tools {
        if let Some(only) = choice.named() {
            if tool.function.name != only {
                continue;
            }
        }
        out.push_str(&format!("- {}: ", tool.function.name));
        match &tool.function.description {
            Some(d) => out.push_str(d),
            None => out.push_str("(no description)"),
        }
        if let Some(params) = &tool.function.parameters {
            out.push_str(&format!("\n  Parameters (JSON schema): {params}"));
        }
        out.push('\n');
    }
    if let Some(only) = choice.named() {
        out.push_str(&format!(
            "\nYou must call the tool \"{only}\" to answer this request.\n"
        ));
    }
    out
}

/// Put the tool instruction into the conversation: appended to
/// the existing system message when there is one, else a new
/// system message first. The instruction must reach the model
/// before the user turns, so it never goes after them.
pub fn inject_tools(
    messages: &mut Vec<ChatMessage>,
    tools: &[ToolDefinition],
    choice: &ToolChoice,
) {
    let instruction = render_tool_instruction(tools, choice);
    if let Some(first) = messages.first_mut() {
        if first.role == ChatRole::System {
            first.content.push_str("\n\n");
            first.content.push_str(&instruction);
            return;
        }
    }
    messages.insert(0, ChatMessage::system(instruction));
}

/// Parse tool calls out of assistant text. Two forms are
/// accepted: `<tool_call>{...}</tool_call>` blocks, and a bare
/// JSON object `{"name": ..., "arguments": ...}`. A block whose
/// JSON does not parse is skipped, never fatal: the model may
/// have written prose around a broken call. Returns the calls in
/// the order they appear, and the text with the call markup
/// removed.
///
/// This form accepts a call to any name. Callers that offered
/// the model a specific tool list should use
/// [`parse_tool_calls_offered`] instead, so a hallucinated
/// tool name never reaches the client as a call it can run.
pub fn parse_tool_calls(text: &str) -> (Vec<ToolCall>, String) {
    parse_tool_calls_inner(text, None)
}

/// Parse tool calls, keeping only calls to a tool in `offered`.
///
/// A call naming a tool that was not offered is dropped, not
/// returned and not an error: the model invented it, and the
/// client has no such function to run. Its markup is removed
/// from the returned text like a kept call's, so the text is
/// the prose around the calls either way. When every call is
/// dropped the result is an empty list, and the caller reports
/// the generation's own finish reason (`stop` or `length`),
/// never `tool_calls`: from the client's side the model simply
/// answered without calling anything it was offered.
pub fn parse_tool_calls_offered(text: &str, offered: &[&str]) -> (Vec<ToolCall>, String) {
    parse_tool_calls_inner(text, Some(offered))
}

/// True when `call` may be returned: always, when no offered
/// list is given; only for an offered name otherwise.
fn call_is_offered(call: &ToolCall, offered: Option<&[&str]>) -> bool {
    match offered {
        None => true,
        Some(names) => names.contains(&call.name.as_str()),
    }
}

fn parse_tool_calls_inner(text: &str, offered: Option<&[&str]>) -> (Vec<ToolCall>, String) {
    let mut calls = Vec::new();
    let mut remaining = text.to_string();
    // Tagged blocks first: each one is removed from the text as
    // it is parsed, so the bare-JSON pass below never sees the
    // same call twice.
    loop {
        let Some(start) = remaining.find("<tool_call>") else {
            break;
        };
        let Some(end) = remaining[start..].find("</tool_call>") else {
            // Unclosed tag: the model stopped mid-call. Take a
            // complete call out of the tail when there is one,
            // then drop the bare tag itself: it is markup, not
            // prose. Each pass removes at least the tag, so the
            // loop always makes progress.
            let tag_end = start + "<tool_call>".len();
            let tail = remaining[tag_end..].to_string();
            match find_bare_call(&tail) {
                Some((call, cs, ce)) => {
                    if call_is_offered(&call, offered) {
                        calls.push(call);
                    }
                    let mut kept = remaining[..start].to_string();
                    kept.push_str(&tail[..cs]);
                    kept.push_str(&tail[ce..]);
                    remaining = kept;
                }
                None => {
                    remaining.replace_range(start..tag_end, "");
                }
            }
            continue;
        };
        let end = start + end + "</tool_call>".len();
        let inner = &remaining[start + "<tool_call>".len()..end - "</tool_call>".len()];
        if let Some(call) = parse_call_json(inner.trim()) {
            if call_is_offered(&call, offered) {
                calls.push(call);
            }
        }
        remaining.replace_range(start..end, "");
    }
    // A bare JSON object with a "name" key. Only the first kept
    // one counts: a reply holds at most one bare call, and
    // anything after it is prose, not a second call. A dropped
    // call (a name that was not offered) is removed and the
    // search continues, so a hallucinated call in front of a
    // real one does not hide the real one. Each pass removes
    // the object it found, so the loop always makes progress.
    while let Some(call) = find_bare_call(&remaining) {
        let kept = call_is_offered(&call.0, offered);
        if kept {
            calls.push(call.0);
        }
        remaining.replace_range(call.1..call.2, "");
        if kept {
            break;
        }
    }
    (calls, remaining.trim().to_string())
}

/// Parse one call object: `{"name": "...", "arguments": {...}}`.
/// `arguments` may be an object or a JSON string holding one.
fn parse_call_json(raw: &str) -> Option<ToolCall> {
    let value: serde_json::Value = serde_json::from_str(raw).ok()?;
    let name = value.get("name")?.as_str()?;
    if name.is_empty() {
        return None;
    }
    let arguments = match value.get("arguments") {
        Some(serde_json::Value::Object(_)) => value.get("arguments").unwrap().clone(),
        Some(serde_json::Value::String(s)) => {
            serde_json::from_str(s).unwrap_or(serde_json::Value::Object(Default::default()))
        }
        _ => serde_json::Value::Object(Default::default()),
    };
    Some(ToolCall {
        name: name.to_string(),
        arguments,
    })
}

/// Find a bare JSON call object in the text: the first `{...}`
/// that parses and has a string "name" field. Returns the call
/// and its byte range, so the caller can remove it.
fn find_bare_call(text: &str) -> Option<(ToolCall, usize, usize)> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'{' {
            i += 1;
            continue;
        }
        // Walk to the matching close brace, skipping strings.
        let mut depth = 0;
        let mut in_string = false;
        let mut escaped = false;
        let mut j = i;
        while j < bytes.len() {
            let b = bytes[j];
            if in_string {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_string = false;
                }
            } else if b == b'"' {
                in_string = true;
            } else if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            j += 1;
        }
        if depth == 0 && j < bytes.len() {
            if let Some(call) = parse_call_json(&text[i..=j]) {
                return Some((call, i, j + 1));
            }
            i = j + 1;
        } else {
            break;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather_tool() -> ToolDefinition {
        serde_json::from_str(
            r#"{"type": "function", "function": {"name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}"#,
        )
        .unwrap()
    }

    fn two_tools() -> Vec<ToolDefinition> {
        vec![
            weather_tool(),
            serde_json::from_str(
                r#"{"type": "function", "function": {"name": "get_time",
                "description": "Current time in a city."}}"#,
            )
            .unwrap(),
        ]
    }

    #[test]
    fn tagged_call_parses() {
        let (calls, rest) = parse_tool_calls(
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"#,
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Paris");
        assert_eq!(calls[0].arguments_json(), r#"{"city":"Paris"}"#);
        assert_eq!(rest, "");
    }

    #[test]
    fn bare_json_call_parses() {
        let (calls, rest) =
            parse_tool_calls(r#"{"name": "get_weather", "arguments": {"city": "Rabat"}}"#);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Rabat");
        assert_eq!(rest, "");
    }

    #[test]
    fn prose_around_a_call_is_kept_without_the_markup() {
        let (calls, rest) = parse_tool_calls(
            "Let me check that.\n<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>\nDone.",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(rest, "Let me check that.\n\nDone.");
    }

    #[test]
    fn string_arguments_are_parsed_as_json() {
        let (calls, _) =
            parse_tool_calls(r#"{"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}"#);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["city"], "Paris");
    }

    #[test]
    fn malformed_call_json_is_skipped_not_fatal() {
        let (calls, rest) = parse_tool_calls(
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": }}</tool_call>"#,
        );
        assert!(calls.is_empty());
        assert_eq!(rest, "");
    }

    #[test]
    fn bare_object_without_a_name_is_not_a_call() {
        let (calls, rest) = parse_tool_calls(r#"{"city": "Paris", "temp": 21}"#);
        assert!(calls.is_empty());
        assert_eq!(rest, r#"{"city": "Paris", "temp": 21}"#);
    }

    #[test]
    fn plain_text_has_no_calls() {
        let (calls, rest) = parse_tool_calls("Paris is the capital of France.");
        assert!(calls.is_empty());
        assert_eq!(rest, "Paris is the capital of France.");
    }

    #[test]
    fn two_tagged_calls_both_parse_in_order() {
        let (calls, _) = parse_tool_calls(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call> \
             <tool_call>{\"name\": \"get_time\", \"arguments\": {}}</tool_call>",
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[1].name, "get_time");
    }

    #[test]
    fn unclosed_tag_with_a_call_inside_still_parses() {
        let (calls, rest) = parse_tool_calls(
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}"#,
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(rest, "");
    }

    #[test]
    fn lone_trailing_tag_is_dropped_not_kept_as_content() {
        let (calls, rest) = parse_tool_calls(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call><tool_call>",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(rest, "");
    }

    #[test]
    fn unclosed_tag_before_prose_drops_only_the_tag() {
        let (calls, rest) = parse_tool_calls("I will check. <tool_call>hmm");
        assert!(calls.is_empty());
        assert_eq!(rest, "I will check. hmm");
    }

    #[test]
    fn instruction_lists_tools_and_the_call_format() {
        let text = render_tool_instruction(&two_tools(), &ToolChoice::Simple("auto".to_string()));
        assert!(text.contains("get_weather"));
        assert!(text.contains("get_time"));
        assert!(text.contains("Current weather for a city."));
        assert!(text.contains("<tool_call>"));
    }

    #[test]
    fn named_choice_lists_only_that_tool() {
        let choice = ToolChoice::Named {
            kind: "function".to_string(),
            function: NamedFunction {
                name: "get_time".to_string(),
            },
        };
        let text = render_tool_instruction(&two_tools(), &choice);
        assert!(!text.contains("get_weather"));
        assert!(text.contains("get_time"));
        assert!(text.contains("must call the tool \"get_time\""));
    }

    #[test]
    fn inject_appends_to_the_system_message_when_present() {
        let mut messages = vec![
            ChatMessage::system("Be helpful."),
            ChatMessage::user("Weather in Paris?"),
        ];
        inject_tools(
            &mut messages,
            &two_tools(),
            &ToolChoice::Simple("auto".to_string()),
        );
        assert_eq!(messages.len(), 2);
        assert!(messages[0].content.starts_with("Be helpful."));
        assert!(messages[0].content.contains("get_weather"));
        assert_eq!(messages[1].content, "Weather in Paris?");
    }

    #[test]
    fn inject_inserts_a_system_message_when_there_is_none() {
        let mut messages = vec![ChatMessage::user("Weather in Paris?")];
        inject_tools(
            &mut messages,
            &two_tools(),
            &ToolChoice::Simple("auto".to_string()),
        );
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, ChatRole::System);
        assert!(messages[0].content.contains("get_weather"));
    }

    #[test]
    fn tool_choice_none_is_detected() {
        let choice: ToolChoice = serde_json::from_str(r#""none""#).unwrap();
        assert!(choice.is_none());
        let choice: ToolChoice = serde_json::from_str(r#""auto""#).unwrap();
        assert!(!choice.is_none());
        let choice: ToolChoice =
            serde_json::from_str(r#"{"type": "function", "function": {"name": "get_weather"}}"#)
                .unwrap();
        assert_eq!(choice.named(), Some("get_weather"));
    }

    #[test]
    fn offered_parse_keeps_only_offered_tools() {
        let text = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call> \
                    <tool_call>{\"name\": \"delete_everything\", \"arguments\": {}}</tool_call>";
        let (calls, rest) = parse_tool_calls_offered(text, &["get_weather", "get_time"]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        // The dropped call's markup is gone from the text too.
        assert_eq!(rest, "");
    }

    #[test]
    fn offered_parse_drops_a_hallucinated_bare_call() {
        let (calls, rest) = parse_tool_calls_offered(
            "Sure. {\"name\": \"send_email\", \"arguments\": {\"to\": \"x\"}}",
            &["get_weather"],
        );
        assert!(calls.is_empty());
        assert_eq!(rest, "Sure.");
    }

    #[test]
    fn offered_parse_finds_a_real_call_after_a_hallucinated_one() {
        let (calls, _) = parse_tool_calls_offered(
            "{\"name\": \"send_email\", \"arguments\": {}} \
             {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}",
            &["get_weather"],
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
    }

    #[test]
    fn offered_parse_with_no_offered_tools_drops_everything() {
        let (calls, rest) = parse_tool_calls_offered(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>",
            &[],
        );
        assert!(calls.is_empty());
        assert_eq!(rest, "");
    }

    #[test]
    fn plain_parse_still_accepts_any_name() {
        // The unvalidated wrapper keeps its old behaviour for
        // callers with no offered list to check against.
        let (calls, _) =
            parse_tool_calls("<tool_call>{\"name\": \"anything\", \"arguments\": {}}</tool_call>");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "anything");
    }

    #[test]
    fn tool_definition_rejects_unknown_fields() {
        let parsed: Result<ToolDefinition, _> =
            serde_json::from_str(r#"{"type": "function", "function": {"name": "x", "typo": 1}}"#);
        assert!(parsed.is_err());
    }
}
