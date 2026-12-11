//! Wave 1: shell completions, config management, model list
//! filters, update check. Runs the built `falcon` binary with a
//! temp HOME and temp config/model dirs, so no real config,
//! registry or model is ever touched.

mod common;

use common::falcon;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Output;

use tempfile::TempDir;

/// Run falcon with a temp HOME (isolates the default config
/// path and the registry) and return stdout/stderr/status.
fn run(home: &Path, args: &[&str]) -> Output {
    falcon()
        .env("HOME", home)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run falcon {args:?}: {e}"))
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).expect("falcon output is UTF-8")
}

fn stderr(out: &Output) -> String {
    String::from_utf8(out.stderr.clone()).expect("falcon output is UTF-8")
}

fn home_dir() -> TempDir {
    tempfile::tempdir().expect("temp HOME")
}

/// A config file pointing model_dir at `model_dir`.
fn write_config(dir: &Path, model_dir: &Path) -> PathBuf {
    let path = dir.join("config.toml");
    fs::write(&path, format!("model_dir = \"{}\"\n", model_dir.display())).unwrap();
    path
}

/// Minimal GGUF v3 file in memory: zero tensors, only the
/// metadata keys given. Same layout as the `synthetic_gguf`
/// fixture in falcon-models.
enum MetaVal<'a> {
    Str(&'a str),
    U32(u32),
}

fn synthetic_gguf(metadata: &[(&str, MetaVal<'_>)]) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(b"GGUF");
    data.extend_from_slice(&3u32.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());
    data.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        data.extend_from_slice(&(key.len() as u64).to_le_bytes());
        data.extend_from_slice(key.as_bytes());
        match value {
            MetaVal::Str(s) => {
                data.extend_from_slice(&8u32.to_le_bytes());
                data.extend_from_slice(&(s.len() as u64).to_le_bytes());
                data.extend_from_slice(s.as_bytes());
            }
            MetaVal::U32(n) => {
                data.extend_from_slice(&4u32.to_le_bytes());
                data.extend_from_slice(&n.to_le_bytes());
            }
        }
    }
    while data.len() % 32 != 0 {
        data.push(0);
    }
    data
}

fn model_file(dir: &Path, name: &str, arch: &str, file_type: u32) -> PathBuf {
    let path = dir.join(name);
    fs::write(
        &path,
        synthetic_gguf(&[
            ("general.architecture", MetaVal::Str(arch)),
            ("general.file_type", MetaVal::U32(file_type)),
        ]),
    )
    .unwrap();
    path
}

#[test]
fn completions_for_every_shell() {
    let home = home_dir();
    for shell in ["bash", "zsh", "fish", "powershell", "elvish"] {
        let out = run(home.path(), &["completions", shell]);
        assert!(out.status.success(), "{shell}: {}", stderr(&out));
        let text = stdout(&out);
        assert!(!text.is_empty(), "{shell}: empty completion script");
        assert!(
            text.contains("falcon"),
            "{shell}: script does not mention falcon"
        );
        // Real subcommands made it into the script.
        assert!(text.contains("doctor"), "{shell}: script lacks 'doctor'");
        assert!(
            text.contains("completions"),
            "{shell}: script lacks 'completions'"
        );
    }
}

#[test]
fn completions_rejects_an_unknown_shell() {
    let home = home_dir();
    let out = run(home.path(), &["completions", "tcsh"]);
    assert!(!out.status.success());
}

#[test]
fn help_lists_the_new_commands() {
    let home = home_dir();
    let help = stdout(&run(home.path(), &["--help"]));
    for name in ["completions", "config", "check-updates"] {
        assert!(help.contains(name), "--help does not list '{name}'");
    }
    let list_help = stdout(&run(home.path(), &["list", "--help"]));
    for flag in ["--state", "--quant", "--arch"] {
        assert!(list_help.contains(flag), "list --help lacks '{flag}'");
    }
    let config_help = stdout(&run(home.path(), &["config", "--help"]));
    for sub in ["list", "get", "set", "reset"] {
        assert!(config_help.contains(sub), "config --help lacks '{sub}'");
    }
}

#[test]
fn config_set_get_list_round_trip() {
    let home = home_dir();
    let dir = tempfile::tempdir().unwrap();
    let models = dir.path().join("models");
    fs::create_dir_all(&models).unwrap();
    let config = write_config(dir.path(), &models);
    let cfg = config.to_str().unwrap();

    // Defaults first.
    let out = run(home.path(), &["--config", cfg, "config", "list"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("api.port = 8080"), "list:\n{text}");
    assert!(text.contains("logging.level = info"), "list:\n{text}");
    assert!(text.contains(&format!("config: {}", config.display())));

    // Set a port, read it back.
    let out = run(
        home.path(),
        &["--config", cfg, "config", "set", "api.port", "9090"],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("set api.port = 9090"));
    let out = run(home.path(), &["--config", cfg, "config", "get", "api.port"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(stdout(&out).trim(), "9090");

    // Other types round-trip too.
    let out = run(
        home.path(),
        &["--config", cfg, "config", "set", "gpu.default_layers", "12"],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let out = run(
        home.path(),
        &["--config", cfg, "config", "get", "gpu.default_layers"],
    );
    assert_eq!(stdout(&out).trim(), "12");
    let out = run(
        home.path(),
        &[
            "--config",
            cfg,
            "config",
            "set",
            "memory.max_ram_bytes",
            "8589934592",
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let out = run(
        home.path(),
        &["--config", cfg, "config", "get", "memory.max_ram_bytes"],
    );
    assert_eq!(stdout(&out).trim(), "8589934592");
    // Unset clears an optional key.
    let out = run(
        home.path(),
        &[
            "--config",
            cfg,
            "config",
            "set",
            "gpu.default_layers",
            "unset",
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let out = run(
        home.path(),
        &["--config", cfg, "config", "get", "gpu.default_layers"],
    );
    assert_eq!(stdout(&out).trim(), "unset (CPU-only)");

    // The file on disk is valid TOML with the new values.
    let text = fs::read_to_string(&config).unwrap();
    assert!(text.contains("port = 9090"), "config file:\n{text}");
}

#[test]
fn config_set_rejects_bad_keys_and_values_without_writing() {
    let home = home_dir();
    let dir = tempfile::tempdir().unwrap();
    let models = dir.path().join("models");
    fs::create_dir_all(&models).unwrap();
    let config = write_config(dir.path(), &models);
    let cfg = config.to_str().unwrap();
    let before = fs::read_to_string(&config).unwrap();

    for (key, value) in [
        ("nope", "1"),
        ("api.port", "abc"),
        ("api.port", "70000"),
        ("api.port", "0"),
        ("logging.level", "loud"),
        ("telemetry.enabled", "yes"),
        ("memory.max_ram_bytes", "abc"),
    ] {
        let out = run(home.path(), &["--config", cfg, "config", "set", key, value]);
        assert!(
            !out.status.success(),
            "set {key}={value} unexpectedly worked"
        );
        let err = stderr(&out);
        assert!(
            err.contains("error:"),
            "set {key}={value} gave no error message: {err}"
        );
    }
    // A failed set never touches the file.
    assert_eq!(fs::read_to_string(&config).unwrap(), before);

    // Get also rejects an unknown key.
    let out = run(home.path(), &["--config", cfg, "config", "get", "nope"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("unknown config key"));
}

#[test]
fn config_reset_deletes_the_file_and_restores_defaults() {
    let home = home_dir();
    // Use the default config path under the temp HOME: set a
    // value, reset, and the file must be gone.
    let out = run(home.path(), &["config", "set", "api.port", "9090"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let default_path = home
        .path()
        .join(".config")
        .join("falcon")
        .join("config.toml");
    assert!(
        default_path.exists(),
        "set did not write the default config file"
    );
    let out = run(home.path(), &["config", "reset"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("deleted"));
    assert!(!default_path.exists(), "reset left the config file behind");
    let out = run(home.path(), &["config", "list"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("defaults (no config file found)"),
        "list:\n{text}"
    );
    assert!(text.contains("api.port = 8080"), "list:\n{text}");
    // A second reset says there is nothing to do.
    let out = run(home.path(), &["config", "reset"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("already using defaults"));
}

#[test]
fn list_filters_by_state_quant_and_arch() {
    let home = home_dir();
    let dir = tempfile::tempdir().unwrap();
    let models = dir.path().join("models");
    fs::create_dir_all(&models).unwrap();
    // Two models: different quant, different arch.
    model_file(&models, "alpha.gguf", "llama", 15); // Q4_K_M
    model_file(&models, "beta.gguf", "qwen2", 18); // Q6_K
    let config = write_config(dir.path(), &models);
    let cfg = config.to_str().unwrap();

    let list = |args: &[&str]| -> Output {
        let mut full = vec!["--config", cfg];
        full.extend_from_slice(args);
        run(home.path(), &full)
    };

    let out = list(&["list"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("alpha"), "list:\n{text}");
    assert!(text.contains("beta"), "list:\n{text}");

    // Quant filter: only the Q4_K_M model, header names the filter.
    let out = list(&["list", "--quant", "Q4_K_M"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("filters: quant=Q4_K_M"), "list:\n{text}");
    assert!(text.contains("alpha"), "list:\n{text}");
    assert!(!text.contains("beta"), "list:\n{text}");
    // Quant matching is case-insensitive.
    let out = list(&["list", "--quant", "q6_k"]);
    let text = stdout(&out);
    assert!(
        text.contains("beta") && !text.contains("alpha"),
        "list:\n{text}"
    );

    // Arch filter, via the long form too.
    let out = list(&["models", "list", "--arch", "qwen2"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("beta") && !text.contains("alpha"),
        "list:\n{text}"
    );

    // State filter: fresh discovery leaves both Discovered.
    let out = list(&["list", "--state", "discovered"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("alpha") && text.contains("beta"),
        "list:\n{text}"
    );
    let out = list(&["list", "--state", "registered"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("no models found"),
        "list:\n{}",
        stdout(&out)
    );

    // An unknown state is a clear error, not an empty list.
    let out = list(&["list", "--state", "bogus"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("unknown model state"));
}

#[test]
fn check_updates_reports_the_installed_version_and_never_fakes_up_to_date() {
    let home = home_dir();
    let out = run(home.path(), &["check-updates"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("falcon 0.1.0 (installed)"),
        "check-updates:\n{text}"
    );
    // The repo is private, so the release check cannot
    // determine anything. No models are registered under the
    // temp HOME, and the model section says that plainly.
    assert!(text.contains("cannot determine"), "check-updates:\n{text}");
    assert!(
        text.contains("model updates: no models registered"),
        "check-updates:\n{text}"
    );
    assert!(!text.contains("up to date"), "check-updates:\n{text}");
}

#[test]
fn serve_help_lists_sampling_flags() {
    let home = home_dir();
    let out = run(home.path(), &["serve", "--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let help = stdout(&out);
    for flag in [
        "--temperature",
        "--top-k",
        "--top-p",
        "--min-p",
        "--repeat-penalty",
        "--seed",
        "--max-tokens",
    ] {
        assert!(help.contains(flag), "serve --help lacks '{flag}':\n{help}");
    }
}

/// One-shot stub answering a HEAD request with a size header,
/// the shape Hugging Face sends. Returns the base URL.
fn stub_hf_size_server(size: u64) -> String {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let response = format!(
                "HTTP/1.1 200 OK\r\nx-linked-size: {size}\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{addr}")
}

#[test]
fn check_updates_uses_the_recorded_pull_source() {
    let home = home_dir();
    let data_dir = home.path().join(".local/share/falcon");
    let models = data_dir.join("models");
    fs::create_dir_all(&models).unwrap();
    // alpha has a recorded source; beta is a plain local file.
    let alpha = model_file(&models, "alpha.gguf", "llama", 15);
    model_file(&models, "beta.gguf", "llama", 15);
    let size = fs::metadata(&alpha).unwrap().len();
    fs::write(
        data_dir.join("registry.toml"),
        format!(
            "[[models]]\nname = \"alpha\"\npath = \"{}\"\nformat = \"gguf\"\nsource = \"owner/repo/alpha.gguf\"\n",
            alpha.display()
        ),
    )
    .unwrap();
    let hf = stub_hf_size_server(size);
    let out = falcon()
        .env("HOME", home.path())
        .env("FALCON_HF_BASE_URL", &hf)
        // Keep the GitHub check off the real network.
        .env("FALCON_GITHUB_API_BASE_URL", "http://127.0.0.1:1")
        .args(["check-updates"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("alpha: source owner/repo/alpha.gguf"),
        "check-updates:\n{text}"
    );
    assert!(
        text.contains("matches the local file"),
        "check-updates:\n{text}"
    );
    assert!(
        text.contains("beta: no recorded source"),
        "check-updates:\n{text}"
    );
    assert!(!text.contains("up to date"), "check-updates:\n{text}");
}
