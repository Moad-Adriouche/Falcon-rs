//! Deterministic parser fuzzing for the API request bodies
//! (v0.0.9 pool 7, extending the v0.0.8 GGUF and tool-call
//! fuzzers). Request JSON is client input: mutated and
//! generated bodies must either deserialize into shapes the
//! handlers can validate, with content parts flattening to
//! exactly the text they carry, or fail deserialization.
//! Never a panic. Handler-level range checks are covered by
//! the HTTP tests in api.rs; this file owns the parse layer
//! and the content-part flattening in types.rs.
//!
//! Fixed seeds, bounded counts, small inputs, no server, no
//! model, no network: deserialization and `to_text` only.

use falcon_api::types::{
    ChatCompletionRequestBody, CompletionRequestBody, EmbeddingRequestBody, MessageContent,
    PromptBody,
};
use serde_json::{Map, Value, json};

fn next(state: &mut u64) -> u64 {
    // Deterministic xorshift: the same corpus runs everywhere.
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn pick<'a, T>(state: &mut u64, pool: &'a [T]) -> &'a T {
    &pool[(next(state) as usize) % pool.len()]
}

fn mutate(state: &mut u64, seed: &str, alphabet: &[char]) -> String {
    let mut text: Vec<char> = seed.chars().collect();
    for _ in 0..12 {
        if text.is_empty() {
            break;
        }
        let at = (next(state) as usize) % text.len();
        match next(state) % 4 {
            0 => text[at] = *pick(state, alphabet),
            1 => {
                if text.len() < 2048 {
                    text.insert(at, *pick(state, alphabet));
                }
            }
            2 => {
                text.remove(at);
            }
            _ => text.truncate(at + 1),
        }
    }
    text.into_iter().collect()
}

/// Parse one document as every request body shape and run the
/// flattening helpers on whatever parsed. Any panic in the
/// parse layer or in `to_text` fails the case.
fn check_parse(text: &str, case: usize) {
    let owned = text.to_string();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Ok(body) = serde_json::from_str::<ChatCompletionRequestBody>(&owned) {
            for message in &body.messages {
                let _ = message.content.to_text("content");
            }
            if let Some(stop) = &body.sampling.stop {
                let _ = stop.clone().into_vec();
            }
            if let Some(tools) = &body.tools {
                // Tool names come from the input, so their
                // total size is bounded by the input size.
                assert!(
                    tools
                        .iter()
                        .all(|tool| tool.function.name.len() <= owned.len())
                );
            }
        }
        if let Ok(body) = serde_json::from_str::<CompletionRequestBody>(&owned) {
            let _ = body.prompt.to_text();
            if let Some(stop) = &body.sampling.stop {
                let _ = stop.clone().into_vec();
            }
        }
        if let Ok(body) = serde_json::from_str::<EmbeddingRequestBody>(&owned) {
            let _ = body.input.clone().into_vec();
        }
        if let Ok(content) = serde_json::from_str::<MessageContent>(&owned) {
            let _ = content.to_text("content");
        }
        if let Ok(prompt) = serde_json::from_str::<PromptBody>(&owned) {
            let _ = prompt.to_text();
        }
    }));
    assert!(
        result.is_ok(),
        "API body parser panicked on case {case}: {text}"
    );
}

const SEEDS: &[&str] = &[
    r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    r#"{"model":"m","messages":[{"role":"system","content":[{"type":"text","text":"be brief "},{"type":"text","text":"please"}]},{"role":"user","content":"hi"}],"temperature":0.7,"top_p":0.9,"max_tokens":64,"stop":["END","STOP"],"seed":42}"#,
    r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo=","detail":"low"}}]}]}"#,
    r#"{"model":"m","messages":[{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},{"role":"tool","content":"sunny","tool_call_id":"c1"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"tool_choice":{"type":"function","function":{"name":"get_weather"}}}"#,
    r#"{"model":"m","prompt":"once upon a time","stream":true,"response_format":{"type":"json_object"},"n":1,"logprobs":true,"top_logprobs":3,"logit_bias":{"42":-5},"user":"u-1"}"#,
    r#"{"model":"m","prompt":[{"type":"text","text":"part one "},{"type":"text","text":"part two"}]}"#,
    r#"{"model":"m","prompt":["only prompt"]}"#,
    r#"{"model":"m","input":["alpha","beta"],"encoding_format":"float","dimensions":384}"#,
    r#"{"model":"m","input":"single"}"#,
    // Invalid shapes the mutations should keep refusing.
    r#"{"model":"m","messages":[{"role":"user","content":[{"type":"audio","text":"hi"}]}]}"#,
    r#"{"model":"m","messages":[{"role":"user","content":[]}]}"#,
    r#"{"model":"m","prompt":["one","two"]}"#,
    r#"{"model":"m","prompt":42}"#,
    r#"{"model":"m","messages":"hi"}"#,
    r#"{"model":"m","messages":[{"role":"user"}]}"#,
    r#"{"model":"m","prompt":"hi","temprature":0.5}"#,
    r#"{"model":"m","prompt":"hi","temperature":"warm"}"#,
    r#"{"model":"m","input":[1,2,3]}"#,
    r#"{"messages":[{"role":"user","content":"hi"}],"mission":"chat","delegate":true}"#,
];

#[test]
fn api_body_parser_never_panics_on_mutated_corpus() {
    let alphabet: Vec<char> = "{}[]\"\\:,0123456789.eE+-truefalsn \n\té🙂"
        .chars()
        .collect();
    let mut state = 0x4150_495f_4a53_4f4e_u64;
    for case in 0..2048 {
        let text = mutate(&mut state, SEEDS[case % SEEDS.len()], &alphabet);
        check_parse(&text, case);
    }
    for (case, seed) in SEEDS.iter().enumerate() {
        check_parse(seed, 10_000 + case);
    }
}

#[test]
fn content_parts_flatten_exactly_and_never_panic() {
    let kinds = ["text", "image_url", "audio", "input_text", "", "TEXT", "é"];
    let texts: Vec<Value> = [
        json!(""),
        json!("hello "),
        json!("world"),
        json!("é🙂"),
        json!(null),
        json!(42),
        json!(["nested"]),
        json!({"deep": true}),
    ]
    .into_iter()
    .collect();
    let urls = [
        "https://example.invalid/pic.png",
        "http://127.0.0.1/pic.png",
        "data:image/png;base64,iVBORw0KGgo=",
        "data:text/plain;base64,aGk=",
        "file:///etc/passwd",
        "ftp://example.invalid/pic.png",
        "",
        "  https://example.invalid/pic.png  ",
        "pic.png",
    ];
    let details: Vec<Value> = [
        json!("auto"),
        json!("low"),
        json!("high"),
        json!("ultra"),
        json!(null),
        json!(3),
    ]
    .into_iter()
    .collect();

    let mut state = 0x5041_5254_535f_4639_u64;
    for case in 0..1024 {
        // Every fourth case is a clean text-part array, where
        // flattening must return the exact concatenation.
        if case % 4 == 0 {
            let count = 1 + (next(&mut state) as usize) % 8;
            let pieces: Vec<String> = (0..count)
                .map(|i| format!("piece{i}-{} ", "x".repeat(i)))
                .collect();
            let parts: Vec<Value> = pieces
                .iter()
                .map(|piece| json!({"type": "text", "text": piece}))
                .collect();
            let body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": parts}],
            })
            .to_string();
            let parsed: ChatCompletionRequestBody =
                serde_json::from_str(&body).expect("clean text parts parse");
            assert_eq!(
                parsed.messages[0].content.to_text("content").unwrap(),
                pieces.concat(),
                "text parts concatenate with no separator"
            );
            continue;
        }

        let count = (next(&mut state) as usize) % 70;
        let mut parts: Vec<Value> = Vec::new();
        for _ in 0..count {
            let mut part = Map::new();
            part.insert("type".to_string(), json!(pick(&mut state, &kinds)));
            if next(&mut state) % 2 == 0 {
                part.insert("text".to_string(), pick(&mut state, &texts).clone());
            }
            if next(&mut state) % 2 == 0 {
                let mut image = Map::new();
                image.insert("url".to_string(), json!(pick(&mut state, &urls)));
                if next(&mut state) % 2 == 0 {
                    image.insert("detail".to_string(), pick(&mut state, &details).clone());
                }
                part.insert("image_url".to_string(), Value::Object(image));
            }
            if next(&mut state) % 8 == 0 {
                part.insert("extra".to_string(), json!(true));
            }
            parts.push(Value::Object(part));
        }
        let chat = json!({
            "model": "m",
            "messages": [{"role": "user", "content": parts}],
        })
        .to_string();
        check_parse(&chat, 20_000 + case);
        let completion = json!({"model": "m", "prompt": parts}).to_string();
        check_parse(&completion, 21_000 + case);
    }
}

#[test]
fn content_part_boundaries_are_exact() {
    let chat_with_parts = |count: usize| {
        let parts: Vec<Value> = (0..count)
            .map(|_| json!({"type": "text", "text": "x"}))
            .collect();
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": parts}],
        })
        .to_string();
        let parsed: ChatCompletionRequestBody = serde_json::from_str(&body).unwrap();
        parsed.messages[0].content.to_text("content")
    };
    assert_eq!(chat_with_parts(64).unwrap().len(), 64);
    assert!(chat_with_parts(65).is_err(), "part count cap");
    assert!(chat_with_parts(0).is_err(), "empty parts refused");

    let prompt_text = |prompt: Value| {
        let body = json!({"model": "m", "prompt": prompt}).to_string();
        let parsed: CompletionRequestBody = serde_json::from_str(&body).unwrap();
        parsed.prompt.to_text()
    };
    assert_eq!(prompt_text(json!("hi")).unwrap(), "hi");
    assert_eq!(prompt_text(json!(["only"])).unwrap(), "only");
    assert!(prompt_text(json!([])).is_err());
    assert!(prompt_text(json!(["a", "b"])).is_err());
    assert_eq!(
        prompt_text(json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])).unwrap(),
        "ab"
    );

    // Shape errors that must stay errors whatever vision
    // support lands: mixed fields, missing fields, unknown
    // kinds, refused URL schemes and detail values.
    let bad_parts: Vec<Value> = vec![
        json!([{"type": "text"}]),
        json!([{"type": "text", "text": "hi", "image_url": {"url": "https://example.invalid/a.png"}}]),
        json!([{"type": "image_url"}]),
        json!([{"type": "image_url", "text": "hi", "image_url": {"url": "https://example.invalid/a.png"}}]),
        json!([{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]),
        json!([{"type": "image_url", "image_url": {"url": ""}}]),
        json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "ultra"}}]),
        json!([{"type": "audio", "text": "hi"}]),
        json!([{"type": "", "text": "hi"}]),
    ];
    for parts in bad_parts {
        assert!(prompt_text(parts.clone()).is_err(), "{parts}");
    }
}

#[test]
fn api_body_parser_never_panics_on_generated_sampling() {
    let fields = [
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_k",
        "top_p",
        "repeat_penalty",
        "min_p",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "timeout_secs",
        "queue_wait_secs",
        "flash_attn",
        "n",
        "logprobs",
        "top_logprobs",
        "logit_bias",
        "user",
        "metadata",
        "store",
        "service_tier",
        "parallel_tool_calls",
        "reasoning_effort",
        "stream",
        "unknown_field",
    ];
    let values: Vec<Value> = [
        json!(0),
        json!(1),
        json!(-1),
        json!(u64::MAX),
        json!(0.0),
        json!(-0.0),
        json!(2.0),
        json!(1e308),
        json!(true),
        json!(false),
        json!(null),
        json!("END"),
        json!(["a", "b"]),
        json!({"42": -5}),
        json!([1, 2, 3]),
    ]
    .into_iter()
    .collect();

    let mut state = 0x5341_4d50_4c45_4639_u64;
    for case in 0..1024 {
        let mut object = Map::new();
        object.insert("model".to_string(), json!("m"));
        object.insert("prompt".to_string(), json!("hi"));
        for field in fields {
            if next(&mut state) % 3 == 0 {
                object.insert(field.to_string(), pick(&mut state, &values).clone());
            }
        }
        let text = Value::Object(object).to_string();
        check_parse(&text, 30_000 + case);
    }
}

#[test]
fn api_body_parser_survives_hostile_shapes() {
    let cases: Vec<String> = vec![
        String::new(),
        "null".to_string(),
        "[]".to_string(),
        "{\"model\":\"m\",\"prompt\":\"hi\"} trailing".to_string(),
        "{\"model\":\"m\",\"prompt\":\"hi\",\"prompt\":\"bye\"}".to_string(),
        "{\"model\":\"m\",\"prompt\":\"\\ud800\"}".to_string(),
        "\u{feff}{\"model\":\"m\",\"prompt\":\"hi\"}".to_string(),
        // Deep nesting inside the free-form Value fields:
        // serde_json reports its recursion limit as an error.
        format!(
            "{{\"model\":\"m\",\"prompt\":\"hi\",\"metadata\":{}}}",
            "[".repeat(256) + &"]".repeat(256)
        ),
        format!(
            "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
            "a".repeat(65536)
        ),
        format!(
            "{{\"model\":\"m\",\"prompt\":\"hi\",\"stop\":[{}]}}",
            vec!["\"s\""; 256].join(",")
        ),
        "{\"model\":\"m\",\"prompt\":\"hi\",\"temperature\":1e999}".to_string(),
        "{\"model\":\"m\",\"prompt\":\"hi\",\"temperature\":NaN}".to_string(),
        "{\"model\":123,\"prompt\":\"hi\"}".to_string(),
    ];
    for (case, text) in cases.iter().enumerate() {
        check_parse(text, 40_000 + case);
    }
    // The long content case parses and flattens at full length.
    let long = format!(
        "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
        "a".repeat(65536)
    );
    let parsed: ChatCompletionRequestBody = serde_json::from_str(&long).unwrap();
    assert_eq!(
        parsed.messages[0].content.to_text("content").unwrap().len(),
        65536
    );
}
