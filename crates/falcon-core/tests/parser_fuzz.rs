//! Deterministic parser fuzzing for the TOML config
//! (v0.0.9 pool 7, extending the v0.0.8 GGUF and tool-call
//! fuzzers). The config file is user-edited and hand-copied
//! between machines, so mutated and generated documents must
//! either parse into a config that passes validation and every
//! range the validator promises, or fail with an error naming
//! the problem. Never a panic.
//!
//! The MCP registry JSON shape is covered at the bottom of
//! this file: the registry type lives in falcon-core now, so
//! its real load path is reachable. Registry cases write to
//! one throwaway temp file, never a live registry.
//!
//! Fixed seeds, bounded counts, small inputs, no network:
//! config cases are `from_toml` on in-memory text only, so no
//! live config is ever read.

use falcon_core::config::{FalconConfig, is_loopback_host};
use falcon_core::mcp::{McpRegistry, validate_name};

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

/// Every invariant a parsed config must satisfy. This restates
/// the validator contract independently, so a range check
/// dropped there is caught here.
fn check_config(config: &FalconConfig) {
    config.validate(None).expect("parsed config validates");
    assert!(!config.model_dir.as_os_str().is_empty());
    assert!(!config.data_dir.as_os_str().is_empty());
    assert_ne!(config.api.port, 0, "port in 1..=65535");
    assert!(!config.api.host.trim().is_empty(), "host set");
    if !is_loopback_host(&config.api.host) {
        let token = config.api.admin_token.as_deref().unwrap_or("");
        assert!(!token.trim().is_empty(), "network bind needs a token");
    }
    let sampling = &config.api.sampling;
    if let Some(t) = sampling.temperature {
        assert!((0.0..=2.0).contains(&t), "temperature range");
    }
    if let Some(k) = sampling.top_k {
        assert!((0..=100).contains(&k), "top_k range");
    }
    if let Some(p) = sampling.top_p {
        assert!(p > 0.0 && p <= 1.0, "top_p range");
    }
    if let Some(p) = sampling.min_p {
        assert!((0.0..=1.0).contains(&p), "min_p range");
    }
    if let Some(r) = sampling.repeat_penalty {
        assert!(r > 0.0 && r <= 10.0, "repeat_penalty range");
    }
    if let Some(n) = sampling.max_tokens {
        assert!((1..=1_048_576).contains(&n), "max_tokens range");
    }
    if let Some(n) = sampling.batch_threads {
        assert!(n > 0, "batch_threads positive");
    }
    assert!(config.memory.os_headroom_bytes > 0, "headroom positive");
    // The 10 percent floor holds even at the u64 ceiling.
    assert!(config.memory.os_headroom_for(u64::MAX) >= u64::MAX / 10);
    assert!(config.memory.os_headroom_for(0) >= config.memory.os_headroom_bytes);
    assert!(
        ["trace", "debug", "info", "warn", "error"]
            .contains(&config.logging.level.to_ascii_lowercase().as_str()),
        "log level known"
    );

    let names = config.mission_names();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted, "mission names sorted");
    for name in &names {
        let mission = config.mission(name).expect("listed mission resolves");
        assert!(!mission.model.trim().is_empty(), "mission model set");
        assert!(mission.effective_context() > 0);
        assert!(mission.effective_max_tokens() > 0);
        assert!((0.0..=2.0).contains(&mission.effective_temperature()));
        let top_p = mission.effective_top_p();
        assert!(top_p > 0.0 && top_p <= 1.0);
        for target in &mission.can_delegate_to {
            assert_ne!(target, name, "no self delegation");
            assert!(names.contains(&target.as_str()), "delegate target exists");
        }
    }
    assert!(config.mission("no-such-mission-xyz").is_err());
}

fn check_parse(text: &str, case: usize) {
    let owned = text.to_string();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        FalconConfig::from_toml(&owned, None)
    }));
    let parsed = result.unwrap_or_else(|_| panic!("config parser panicked on case {case}: {text}"));
    if let Ok(config) = parsed {
        check_config(&config);
    }
}

const SEEDS: &[&str] = &[
    "",
    "[api]\nport = 9090\n",
    "model_dir = \"/tmp/models\"\ndata_dir = \"~/falcon-data\"\n",
    "[api]\nhost = \"0.0.0.0\"\nport = 8080\nadmin_token = \"secret\"\n\
     [api.sampling]\ntemperature = 0.2\ntop_k = 40\ntop_p = 0.95\nseed = 42\n",
    "[memory]\nmax_ram_bytes = 8589934592\nos_headroom_bytes = 1073741824\n\
     [gpu]\ndefault_layers = 0\n[telemetry]\nenabled = false\n\
     [logging]\nlevel = \"debug\"\n",
    "[missions.chat]\nmodel = \"qwen\"\nrole = \"chat\"\ncan_delegate_to = [\"code\"]\n\
     [missions.code]\nmodel = \"coder\"\nrole = \"coder\"\ncontext = 8192\n\
     temperature = 0.1\ntop_p = 0.9\nmax_tokens = 512\npriority = \"high\"\n",
    "api = { port = 1234, sampling = { temperature = 1.0 } }\n",
    "api.port = 4321\nlogging.level = \"warn\"\n",
    // Invalid shapes the mutations should keep refusing.
    "[api]\nprot = 9090\n",
    "[api]\nport = 0\n",
    "[api]\nport = 65536\n",
    "[api]\nhost = \"0.0.0.0\"\n",
    "[api.sampling]\ntemperature = nan\n",
    "[api.sampling]\ntop_p = inf\n",
    "[missions.code]\nmodel = \"\"\n",
    "[missions.code]\nmodel = \"qwen\"\ncan_delegate_to = [\"code\"]\n",
    "[missions.code]\nmodel = \"qwen\"\nrole = \"admin\"\n",
    "this is [not toml",
    "[api]\nport = \"9090\"\n",
    "[memory]\nos_headroom_bytes = -1\n",
];

#[test]
fn config_parser_never_panics_on_mutated_corpus() {
    let alphabet: Vec<char> = "[]{}=\"'.,#0123456789eE+-_ \n\ttruefalsnaninfé"
        .chars()
        .collect();
    let mut state = 0x434f_4e46_4947_4639_u64;
    for case in 0..2048 {
        let text = mutate(&mut state, SEEDS[case % SEEDS.len()], &alphabet);
        check_parse(&text, case);
    }
    for (case, seed) in SEEDS.iter().enumerate() {
        check_parse(seed, 10_000 + case);
    }
}

#[test]
fn config_parser_never_panics_on_generated_documents() {
    // Sections with their real keys, plus typo keys that must
    // be named and refused. Values span TOML types and the
    // numeric extremes, including the nan and inf literals.
    let sections: &[(&str, &[&str])] = &[
        ("api", &["host", "port", "admin_token", "prot"]),
        (
            "api.sampling",
            &[
                "temperature",
                "top_k",
                "top_p",
                "min_p",
                "repeat_penalty",
                "seed",
                "max_tokens",
                "batch_threads",
                "temprature",
            ],
        ),
        (
            "memory",
            &[
                "max_ram_bytes",
                "max_vram_bytes",
                "os_headroom_bytes",
                "max_ram",
            ],
        ),
        ("gpu", &["default_layers", "layers"]),
        ("telemetry", &["enabled", "enabeld"]),
        ("logging", &["level", "levl"]),
        (
            "missions.chat",
            &[
                "model",
                "system",
                "context",
                "temperature",
                "top_p",
                "max_tokens",
                "role",
                "can_delegate_to",
                "priority",
                "contex",
            ],
        ),
        ("missions.code", &["model", "role", "can_delegate_to"]),
        ("unknown_section", &["port", "level"]),
    ];
    let values = [
        "0",
        "1",
        "-1",
        "65535",
        "65536",
        "9223372036854775807",
        "-9223372036854775808",
        "0.0",
        "-0.0",
        "0.7",
        "2.0",
        "2.5",
        "1e10",
        "1e999",
        "nan",
        "inf",
        "-inf",
        "true",
        "false",
        "\"qwen\"",
        "\"127.0.0.1\"",
        "\"0.0.0.0\"",
        "\"debug\"",
        "\"loud\"",
        "\"chat\"",
        "\"\"",
        "\"~/models\"",
        "[\"code\"]",
        "[\"chat\", \"code\"]",
        "[]",
        "[1, 2, 3]",
        "1979-05-27T07:32:00Z",
        "{ nested = true }",
    ];

    let mut state = 0x4745_4e5f_4346_4739_u64;
    for case in 0..1024 {
        let mut text = String::new();
        if next(&mut state) % 3 == 0 {
            text.push_str(&format!("model_dir = {}\n", pick(&mut state, &values)));
        }
        if next(&mut state) % 4 == 0 {
            text.push_str(&format!("data_dir = {}\n", pick(&mut state, &values)));
        }
        for (section, keys) in sections {
            if next(&mut state) % 2 == 0 {
                continue;
            }
            text.push_str(&format!("[{section}]\n"));
            let lines = (next(&mut state) as usize) % 4;
            for _ in 0..lines {
                text.push_str(&format!(
                    "{} = {}\n",
                    pick(&mut state, keys),
                    pick(&mut state, &values)
                ));
            }
        }
        check_parse(&text, 20_000 + case);
    }
}

#[test]
fn config_boundaries_are_exact() {
    let ok = |text: &str| FalconConfig::from_toml(text, None).is_ok();
    assert!(ok("[api]\nport = 1\n"));
    assert!(ok("[api]\nport = 65535\n"));
    assert!(!ok("[api]\nport = 0\n"));
    assert!(!ok("[api]\nport = 65536\n"));
    assert!(!ok("[api]\nport = -1\n"));

    // Sampling ranges, edges included, nan and inf refused:
    // a float literal that is not a number must never become
    // a sampler setting.
    for (line, valid) in [
        ("temperature = 0.0", true),
        ("temperature = 2.0", true),
        ("temperature = 2.0001", false),
        ("temperature = -0.1", false),
        ("temperature = nan", false),
        ("temperature = inf", false),
        ("top_k = 0", true),
        ("top_k = 100", true),
        ("top_k = 101", false),
        ("top_k = -1", false),
        ("top_p = 1.0", true),
        ("top_p = 0.0", false),
        ("top_p = nan", false),
        ("min_p = 0.0", true),
        ("min_p = 1.0", true),
        ("min_p = 1.1", false),
        ("repeat_penalty = 10.0", true),
        ("repeat_penalty = 0.0", false),
        ("repeat_penalty = inf", false),
        ("max_tokens = 1", true),
        ("max_tokens = 1048576", true),
        ("max_tokens = 1048577", false),
        ("max_tokens = 0", false),
        ("batch_threads = 1", true),
        ("batch_threads = 0", false),
        // The u64 seed field takes the full u64 range.
        ("seed = 9223372036854775807", true),
        ("seed = 18446744073709551615", true),
        ("seed = 18446744073709551616", false),
        ("seed = -1", false),
    ] {
        assert_eq!(ok(&format!("[api.sampling]\n{line}\n")), valid, "{line}");
    }

    // Duplicate keys and tables are TOML errors, not last-wins.
    assert!(!ok("[api]\nport = 1\nport = 2\n"));
    assert!(!ok("[api]\nport = 1\n[api]\nport = 2\n"));
    // A mission delegating in a cycle is a runtime guardrail
    // concern; the config layer only promises existence and no
    // self-delegation, so this parses. Pinned so a change is
    // a decision, not an accident.
    assert!(ok(
        "[missions.a]\nmodel = \"m\"\ncan_delegate_to = [\"b\"]\n\
         [missions.b]\nmodel = \"m\"\ncan_delegate_to = [\"a\"]\n"
    ));
}

#[test]
fn config_parser_survives_hostile_shapes() {
    let mut cases: Vec<String> = vec![
        "\u{feff}[api]\nport = 9090\n".to_string(),
        "[api]\nport = 9090 # comment\n".to_string(),
        format!("model_dir = \"{}\"\n", "a".repeat(8192)),
        format!(
            "[missions.x]\nmodel = \"m\"\nsystem = \"{}\"\n",
            "s".repeat(8192)
        ),
        // Nested arrays and inline tables: the parser must
        // report a type or shape error, not overflow.
        format!("model_dir = {}1{}\n", "[".repeat(64), "]".repeat(64)),
        format!("api = {}port = 1{}\n", "{ a = ".repeat(32), " }".repeat(32)),
        "[missions.\"weird name\"]\nmodel = \"m\"\n".to_string(),
        "[missions.é]\nmodel = \"m\"\n".to_string(),
        "model_dir = '''\nmultiline\n'''\n".to_string(),
        "[api]\nhost = \"[::1]\"\n".to_string(),
        "[api]\nhost = \"::ffff:127.0.0.1\"\n".to_string(),
    ];
    // Many missions and a long delegate list stay bounded work.
    let mut many = String::new();
    for i in 0..128 {
        many.push_str(&format!("[missions.m{i}]\nmodel = \"m\"\n"));
    }
    cases.push(many);
    let delegates: Vec<String> = (0..256).map(|i| format!("\"m{i}\"")).collect();
    cases.push(format!(
        "[missions.chat]\nmodel = \"m\"\ncan_delegate_to = [{}]\n",
        delegates.join(", ")
    ));
    for (case, text) in cases.iter().enumerate() {
        check_parse(text, 30_000 + case);
    }
}

#[test]
fn loopback_host_check_never_panics_and_is_exact() {
    for (host, expected) in [
        ("127.0.0.1", true),
        ("127.5.6.7", true),
        ("::1", true),
        ("[::1]", true),
        ("localhost", true),
        ("LOCALHOST", true),
        (" localhost ", true),
        ("0.0.0.0", false),
        ("::", false),
        ("192.168.1.10", false),
        ("example.com", false),
        ("", false),
        ("[", false),
        ("]", false),
        ("127.0.0.1.5", false),
        ("::ffff:127.0.0.1", false),
    ] {
        assert_eq!(is_loopback_host(host), expected, "{host}");
    }
    let alphabet: Vec<char> = "0123456789abcdef:.[ ]localhst-".chars().collect();
    let mut state = 0x4c4f_4f50_4241_4339_u64;
    for case in 0..512 {
        let host = mutate(&mut state, "127.0.0.1", &alphabet);
        let owned = host.clone();
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| is_loopback_host(&owned)));
        let first = result.unwrap_or_else(|_| panic!("is_loopback_host panicked on case {case}"));
        assert_eq!(first, is_loopback_host(&host), "deterministic for {host}");
    }
}

// ---------------------------------------------------------------------
// MCP registry JSON shape
// ---------------------------------------------------------------------

/// Every invariant a loaded registry must satisfy: names on
/// the allowlist charset, stdio transport only, list sorted
/// by name with no duplicates, and views that carry env key
/// names only, never values.
fn check_registry(registry: &McpRegistry) {
    let servers = registry.list();
    assert_eq!(registry.is_empty(), servers.is_empty());
    let mut names: Vec<&str> = servers.iter().map(|s| s.name.as_str()).collect();
    let listed = names.clone();
    names.sort_unstable();
    names.dedup();
    assert_eq!(listed, names, "servers sorted, no duplicates");
    for server in &servers {
        assert!(validate_name(&server.name).is_ok(), "name valid");
        assert_eq!(server.transport, "stdio", "transport supported");
        assert_eq!(registry.get(&server.name), Some(*server));
    }
    let views = registry.views();
    assert_eq!(views.len(), servers.len());
    for (view, server) in views.iter().zip(servers.iter()) {
        let keys: Vec<String> = server.env.keys().cloned().collect();
        assert_eq!(view.env_keys, keys, "view carries env keys only");
        let text = serde_json::to_string(view).expect("view serializes");
        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(
            parsed.get("env").is_none(),
            "serialized view has no env values: {text}"
        );
    }
}

fn check_registry_text(path: &std::path::Path, text: &str, case: usize) {
    std::fs::write(path, text).expect("write registry case");
    let owned = path.to_path_buf();
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| McpRegistry::load(&owned)));
    let loaded =
        result.unwrap_or_else(|_| panic!("MCP registry parser panicked on case {case}: {text}"));
    if let Ok(registry) = loaded {
        check_registry(&registry);
    }
}

const REGISTRY_SEEDS: &[&str] = &[
    r#"{"servers":[]}"#,
    r#"{}"#,
    r#"{"servers":[{"name":"fake","command":"python3","args":["-u","server.py"],"env":{"FALCON_MCP_TEST":"1"},"transport":"stdio","enabled":true}]}"#,
    r#"{"servers":[{"name":"a","command":"/bin/true","transport":"stdio","enabled":false},{"name":"b-2_c","command":"node","args":[],"env":{},"transport":"stdio","enabled":true}]}"#,
    // Invalid shapes the mutations should keep refusing.
    r#"{"servers":[{"name":"Bad Name","command":"x","transport":"stdio","enabled":true}]}"#,
    r#"{"servers":[{"name":"","command":"x","transport":"stdio","enabled":true}]}"#,
    r#"{"servers":[{"name":"a","command":"x","transport":"http","enabled":true}]}"#,
    r#"{"servers":[{"name":"a","command":"x","transport":"stdio","enabled":true},{"name":"a","command":"y","transport":"stdio","enabled":true}]}"#,
    r#"{"servers":[{"name":"a","transport":"stdio","enabled":true}]}"#,
    r#"{"servers":"not a list"}"#,
    r#"[]"#,
    r#"{"servers":[{"name":"a","command":"x","args":"-u","transport":"stdio","enabled":true}]}"#,
    r#"{"servers":[{"name":"a","command":"x","env":{"K":42},"transport":"stdio","enabled":"yes"}]}"#,
];

#[test]
fn mcp_registry_parser_never_panics_on_mutated_corpus() {
    let dir = tempfile::tempdir().expect("throwaway dir");
    let path = dir.path().join("mcp_servers.json");
    let alphabet: Vec<char> = "{}[]\"\\:,0123456789truefalsn._- \n\té".chars().collect();
    let mut state = 0x4d43_505f_5245_4739_u64;
    for case in 0..1024 {
        let text = mutate(
            &mut state,
            REGISTRY_SEEDS[case % REGISTRY_SEEDS.len()],
            &alphabet,
        );
        check_registry_text(&path, &text, case);
    }
    for (case, seed) in REGISTRY_SEEDS.iter().enumerate() {
        check_registry_text(&path, seed, 10_000 + case);
    }
    // A missing file is an empty registry, not an error.
    let missing = McpRegistry::load(&dir.path().join("missing.json")).unwrap();
    assert!(missing.is_empty());
}

#[test]
fn mcp_registry_parser_never_panics_on_generated_documents() {
    let dir = tempfile::tempdir().expect("throwaway dir");
    let path = dir.path().join("mcp_servers.json");
    let names = [
        "fake",
        "a",
        "b-2_c",
        "Bad",
        "has space",
        "",
        "é",
        "a/b",
        "..",
    ];
    let commands = ["python3", "/bin/true", "", "x; rm -rf /", "é"];
    let transports = ["stdio", "http", "STDIO", "", "sse"];
    let mut state = 0x4745_4e5f_4d43_5039_u64;
    for case in 0..512 {
        let count = (next(&mut state) as usize) % 5;
        let mut servers: Vec<serde_json::Value> = Vec::new();
        for _ in 0..count {
            let mut server = serde_json::Map::new();
            server.insert(
                "name".to_string(),
                serde_json::json!(pick(&mut state, &names)),
            );
            if next(&mut state) % 8 != 0 {
                server.insert(
                    "command".to_string(),
                    serde_json::json!(pick(&mut state, &commands)),
                );
            }
            if next(&mut state) % 2 == 0 {
                server.insert("args".to_string(), serde_json::json!(["-u", "server.py"]));
            }
            if next(&mut state) % 2 == 0 {
                server.insert(
                    "env".to_string(),
                    serde_json::json!({"KEY_ONE": "value-one", "KEY_TWO": "value-two"}),
                );
            }
            server.insert(
                "transport".to_string(),
                serde_json::json!(pick(&mut state, &transports)),
            );
            server.insert(
                "enabled".to_string(),
                serde_json::json!(next(&mut state) % 2 == 0),
            );
            if next(&mut state) % 8 == 0 {
                // Unknown fields are ignored today (no
                // deny_unknown_fields on the stored shape).
                // No-panic case only; refusing them is a
                // format decision, not a parser safety one.
                server.insert("surprise".to_string(), serde_json::json!(true));
            }
            servers.push(serde_json::Value::Object(server));
        }
        let text = serde_json::json!({ "servers": servers }).to_string();
        check_registry_text(&path, &text, 20_000 + case);
    }
}

#[test]
fn mcp_server_name_validation_is_exact() {
    let alphabet: Vec<char> = "abcXYZ019-_ .é/".chars().collect();
    let mut state = 0x4e41_4d45_5f46_5a39_u64;
    for case in 0..512 {
        let len = (next(&mut state) as usize) % 12;
        let name: String = (0..len).map(|_| *pick(&mut state, &alphabet)).collect();
        let expected = !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
        assert_eq!(
            validate_name(&name).is_ok(),
            expected,
            "case {case}: {name:?}"
        );
    }
}
