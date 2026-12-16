//! Deterministic parser fuzzing for the control action schema
//! (v0.0.9 pool 7, extending the v0.0.8 GGUF and tool-call
//! fuzzers). The action JSON is model output, so it is untrusted
//! input: every mutated or generated case must either parse into
//! an action that satisfies every schema bound and round-trips
//! through serialization, or fail with an error. Never a panic,
//! never an out-of-bounds action.
//!
//! The corpus and the xorshift seeds are fixed, so the same
//! cases run everywhere. Case counts are bounded and every
//! input is small, so the whole file runs in well under a
//! second. No OS calls, no live data.

use falcon_control::*;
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

/// Char-level mutations of a seed: replace, insert, delete,
/// truncate. The result stays bounded in length.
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
                if text.len() < 1024 {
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

/// Every invariant a parsed action must satisfy, whatever the
/// input looked like. This is the schema contract restated
/// independently of `validate`, so a bound dropped there is
/// caught here.
fn check_action(action: &Action) {
    action.validate().expect("parsed action validates");
    assert!(
        [
            "move",
            "click",
            "double_click",
            "scroll",
            "type",
            "key",
            "wait",
            "done",
            "ask_user"
        ]
        .contains(&action.kind()),
        "unknown kind {}",
        action.kind()
    );
    let hash = action.hash();
    assert_eq!(hash.len(), 64, "hash is sha256 hex");
    assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
    assert!(!action.describe_for_approval().is_empty());
    assert!(!action.redacted().is_empty());

    let check_target = |target: &Target| match target {
        Target::Point(point) => {
            assert!((0..=MAX_COORDINATE).contains(&point.x), "x in range");
            assert!((0..=MAX_COORDINATE).contains(&point.y), "y in range");
        }
        Target::Element { element_id } => {
            let len = element_id.chars().count();
            assert!(
                (1..=MAX_ELEMENT_ID_CHARS).contains(&len),
                "element id length"
            );
            assert!(
                !element_id
                    .chars()
                    .any(|c| c.is_control() || c.is_whitespace()),
                "element id has no whitespace or controls"
            );
        }
    };
    match action {
        Action::Move { target }
        | Action::Click { target, .. }
        | Action::DoubleClick { target, .. } => check_target(target),
        Action::Scroll { target, dx, dy } => {
            check_target(target);
            assert!(*dx != 0 || *dy != 0, "scroll delta non-zero");
            assert!(dx.unsigned_abs() <= MAX_SCROLL_NOTCHES as u32, "dx bounded");
            assert!(dy.unsigned_abs() <= MAX_SCROLL_NOTCHES as u32, "dy bounded");
        }
        Action::Type { text } => {
            let len = text.chars().count();
            assert!((1..=MAX_TYPE_CHARS).contains(&len), "typed text length");
            // The history form is a length, never the text.
            assert_eq!(action.redacted(), format!("type {len} characters"));
        }
        Action::Key { keys } => {
            assert!(validate_chord(keys).is_ok(), "chord is on the allowlist");
        }
        Action::Wait { millis } => assert!(*millis <= MAX_WAIT_MS, "wait bounded"),
        Action::Done { summary } => {
            if let Some(text) = summary {
                assert!(text.chars().count() <= MAX_SUMMARY_CHARS, "summary bounded");
            }
        }
        Action::AskUser { question } => {
            let len = question.chars().count();
            assert!((1..=MAX_QUESTION_CHARS).contains(&len), "question length");
        }
    }

    // A parsed action serializes to JSON that parses back to
    // the same action: the approval hash binds to a form the
    // parser itself accepts.
    let text = serde_json::to_string(action).expect("action serializes");
    let again = parse_action(&text).expect("serialized action re-parses");
    assert_eq!(&again, action, "round trip through {text}");
}

fn check_parse(text: &str, case: usize) {
    let owned = text.to_string();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| parse_action(&owned)));
    let parsed = result.unwrap_or_else(|_| panic!("parse_action panicked on case {case}: {text}"));
    if let Ok(action) = parsed {
        check_action(&action);
    }
}

const SEEDS: &[&str] = &[
    r#"{"action":"move","target":{"x":1,"y":2}}"#,
    r#"{"action":"click","target":{"element_id":"btn-ok"},"button":"right"}"#,
    r#"{"action":"double_click","target":{"x":16384,"y":0},"button":"middle"}"#,
    r#"{"action":"scroll","target":{"x":10,"y":20},"dx":-100,"dy":100}"#,
    r#"{"action":"type","text":"hello\tworld\n"}"#,
    r#"{"action":"key","keys":["ctrl","c"]}"#,
    r#"{"action":"wait","millis":10000}"#,
    r#"{"action":"done","summary":"saved"}"#,
    r#"{"action":"ask_user","question":"which file?"}"#,
    // Invalid shapes the mutations should keep refusing.
    r#"{"action":"run_shell","command":"ls"}"#,
    r#"{"action":"click","target":{"x":1,"y":2},"force":true}"#,
    r#"{"action":"scroll","target":{"x":1,"y":2},"dx":0,"dy":0}"#,
    r#"{"action":"type","text":""}"#,
    r#"{"action":"key","keys":["super","l"]}"#,
    r#"{"action":"wait","millis":18446744073709551615}"#,
    r#"{"action":"move","target":{"x":-1,"y":999999}}"#,
    r#"{"action":"move","target":{"x":1.5,"y":"2"}}"#,
    r#"{"action":null,"target":null}"#,
    r#"[{"action":"done"}]"#,
    r#"{"action":"done","action":"wait","millis":5}"#,
];

#[test]
fn action_parser_never_panics_on_mutated_corpus() {
    let alphabet: Vec<char> = "{}[]\"\\:,0123456789.eE+-truefalsn \n\té🙂"
        .chars()
        .collect();
    let mut state = 0x434f_4e54_524f_4c39_u64;
    for case in 0..2048 {
        let text = mutate(&mut state, SEEDS[case % SEEDS.len()], &alphabet);
        check_parse(&text, case);
    }
    // The seeds themselves, unmutated.
    for (case, seed) in SEEDS.iter().enumerate() {
        check_parse(seed, 10_000 + case);
    }
}

#[test]
fn action_parser_never_panics_on_generated_objects() {
    let names = [
        "move",
        "click",
        "double_click",
        "scroll",
        "type",
        "key",
        "wait",
        "done",
        "ask_user",
        "drag",
        "run_shell",
        "Move",
        "",
        " click",
    ];
    let numbers: Vec<Value> = [
        json!(0),
        json!(1),
        json!(-1),
        json!(100),
        json!(-100),
        json!(101),
        json!(16384),
        json!(16385),
        json!(10000),
        json!(10001),
        json!(i32::MIN),
        json!(i32::MAX),
        json!(u64::MAX),
        json!(1.5),
        json!(-0.0),
        json!("5"),
        json!(null),
        json!(true),
        json!([1, 2]),
        json!({"x": 1}),
    ]
    .into_iter()
    .collect();
    let strings: Vec<Value> = [
        json!(""),
        json!("hello"),
        json!("btn-ok"),
        json!("has space"),
        json!("tab\there"),
        json!("ctrl"),
        json!("é🙂"),
        json!("x".repeat(513)),
        json!(null),
        json!(42),
        json!(["ctrl", "c"]),
        json!({"element_id": "ok"}),
    ]
    .into_iter()
    .collect();

    let mut state = 0x4745_4e5f_4143_5439_u64;
    for case in 0..1024 {
        let mut object = Map::new();
        object.insert("action".to_string(), json!(pick(&mut state, &names)));
        // A random subset of every field any action uses, plus
        // hallucinated extras, with values from both pools.
        for field in [
            "target", "button", "dx", "dy", "text", "keys", "millis", "summary", "question",
            "force", "command",
        ] {
            if next(&mut state) % 2 == 0 {
                let value = if next(&mut state) % 2 == 0 {
                    pick(&mut state, &numbers).clone()
                } else {
                    pick(&mut state, &strings).clone()
                };
                object.insert(field.to_string(), value);
            }
        }
        // Half the cases get a well-shaped target so the deeper
        // field checks are reached instead of failing early.
        if case % 2 == 0 {
            let target = match next(&mut state) % 3 {
                0 => json!({"x": pick(&mut state, &numbers), "y": pick(&mut state, &numbers)}),
                1 => json!({"element_id": pick(&mut state, &strings)}),
                _ => json!({"x": 1, "y": 2, "element_id": "both"}),
            };
            object.insert("target".to_string(), target);
        }
        let text = Value::Object(object).to_string();
        check_parse(&text, 20_000 + case);
    }
}

#[test]
fn action_schema_boundaries_are_exact() {
    // Coordinates: the ceiling parses, one past it refuses.
    assert!(parse_action(r#"{"action":"move","target":{"x":16384,"y":16384}}"#).is_ok());
    assert!(parse_action(r#"{"action":"move","target":{"x":16385,"y":0}}"#).is_err());
    assert!(parse_action(r#"{"action":"move","target":{"x":0,"y":-1}}"#).is_err());

    // Scroll: the notch ceiling in both directions, zero, and
    // the i32 extremes. The extremes must be a plain refusal:
    // validate once used i32::abs, which panics on i32::MIN in
    // debug builds and wraps to a negative that passes the
    // bound in release builds.
    for (dx, dy, ok) in [
        (100, 0, true),
        (-100, 0, true),
        (0, 100, true),
        (0, -100, true),
        (101, 0, false),
        (0, -101, false),
        (0, 0, false),
        (i32::MAX, 1, false),
        (i32::MIN, 1, false),
        (1, i32::MIN, false),
        (i32::MIN, i32::MIN, false),
    ] {
        let text = format!(r#"{{"action":"scroll","target":{{"x":1,"y":2}},"dx":{dx},"dy":{dy}}}"#);
        assert_eq!(parse_action(&text).is_ok(), ok, "{text}");
    }

    // Wait, typed text, element id, question and summary caps.
    assert!(parse_action(r#"{"action":"wait","millis":10000}"#).is_ok());
    assert!(parse_action(r#"{"action":"wait","millis":10001}"#).is_err());
    let type_ok = format!(r#"{{"action":"type","text":"{}"}}"#, "a".repeat(512));
    let type_long = format!(r#"{{"action":"type","text":"{}"}}"#, "a".repeat(513));
    assert!(parse_action(&type_ok).is_ok());
    assert!(parse_action(&type_long).is_err());
    // The cap counts characters, not bytes.
    let type_unicode = format!(r#"{{"action":"type","text":"{}"}}"#, "é".repeat(512));
    assert!(parse_action(&type_unicode).is_ok());
    assert!(parse_action("{\"action\":\"type\",\"text\":\"a\\u0007b\"}").is_err());

    let element_ok = format!(
        r#"{{"action":"click","target":{{"element_id":"{}"}}}}"#,
        "e".repeat(128)
    );
    let element_long = format!(
        r#"{{"action":"click","target":{{"element_id":"{}"}}}}"#,
        "e".repeat(129)
    );
    assert!(parse_action(&element_ok).is_ok());
    assert!(parse_action(&element_long).is_err());

    let question_ok = format!(
        r#"{{"action":"ask_user","question":"{}"}}"#,
        "q".repeat(500)
    );
    let question_long = format!(
        r#"{{"action":"ask_user","question":"{}"}}"#,
        "q".repeat(501)
    );
    assert!(parse_action(&question_ok).is_ok());
    assert!(parse_action(&question_long).is_err());
    let summary_long = format!(r#"{{"action":"done","summary":"{}"}}"#, "s".repeat(501));
    assert!(parse_action(&summary_long).is_err());
}

#[test]
fn action_parser_survives_hostile_shapes() {
    let cases: Vec<String> = vec![
        String::new(),
        " ".to_string(),
        "null".to_string(),
        "42".to_string(),
        "\"done\"".to_string(),
        "{\"action\":\"done\"} trailing".to_string(),
        "{\"action\":\"done\",}".to_string(),
        "{\"action\":\"done\"".to_string(),
        // Deep nesting: serde_json has a recursion limit and
        // must report it as an error, not overflow the stack.
        "[".repeat(256),
        format!("{{\"action\":\"done\",\"summary\":{}}}", "[".repeat(200)),
        format!("{{\"action\":\"type\",\"text\":\"{}\"}}", "a".repeat(8192)),
        format!(
            "{{\"action\":\"key\",\"keys\":[{}]}}",
            "\"ctrl\",".repeat(256) + "\"c\""
        ),
        "{\"action\":\"type\",\"text\":\"\\ud800\"}".to_string(),
        "\u{feff}{\"action\":\"done\"}".to_string(),
        "{\"action\":\"click\",\"target\":{\"x\":1,\"y\":2},\"button\":\"LEFT\"}".to_string(),
        "{\"action\":\"click\",\"target\":{\"x\":1,\"y\":2,\"z\":3}}".to_string(),
    ];
    for (case, text) in cases.iter().enumerate() {
        check_parse(text, 30_000 + case);
    }
    // A plain done with trailing whitespace is the one hostile
    // shape that stays valid JSON.
    assert!(parse_action("{\"action\":\"done\"} \n").is_ok());
}

#[test]
fn chord_normalization_is_idempotent_under_fuzz() {
    let pool = [
        "ctrl",
        "CTRL",
        "control",
        "alt",
        "shift",
        "super",
        "meta",
        "c",
        "x",
        "enter",
        "return",
        "escape",
        "esc",
        "tab",
        "page-up",
        "page down",
        "pgup",
        "",
        "  ",
        "f1",
        "delete",
        "é",
        "ctrl+c",
    ];
    let mut state = 0x4348_4f52_445f_4639_u64;
    for case in 0..512 {
        let len = (next(&mut state) as usize) % 7;
        let keys: Vec<String> = (0..len)
            .map(|_| pick(&mut state, &pool).to_string())
            .collect();
        let owned = keys.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (
                normalize_chord(&owned),
                validate_chord(&owned),
                chord_submits(&owned),
            )
        }));
        let (normalized, validated, submits) =
            result.unwrap_or_else(|_| panic!("chord helpers panicked on case {case}: {keys:?}"));
        assert_eq!(
            normalize_chord(&normalized),
            normalized,
            "normalize is idempotent for {keys:?}"
        );
        if let Ok(chord) = validated {
            assert_eq!(chord, normalized);
            assert!((1..=2).contains(&chord.len()), "allowed chord shape");
        }
        if submits {
            assert_eq!(normalized, vec!["enter".to_string()]);
        }
    }
}
