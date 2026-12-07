//! `falcon bench`: load a model once, run the same prompt N times,
//! and report prompt-processing and generation speed per rep.
//!
//! The numbers reuse the existing timing split (D-13): per rep,
//! prompt tok/s comes from the backend's own prompt-eval counters
//! when it reports them, else from the FALCON-measured prompt
//! count over time to first token; generation tok/s comes from
//! the backend's token-eval counters when reported, else from
//! tokens over (total minus time to first token). A backend that
//! reports no prompt count (the mock) leaves prompt tok/s unknown
//! instead of guessed. Sampling is fixed greedy, so runs of the
//! same model and prompt are comparable.

use std::io::Read;
use std::path::PathBuf;
use std::time::Duration;

use falcon_backends::{GenerationRequest, ModelFormat, ModelSpec};
use falcon_core::{FalconError, Result};
use falcon_hardware::HardwareProfile;
use falcon_inference::InferenceEngine;

/// The fixed default prompt. Fixed so runs are comparable; the
/// same prompt `docs/PERFORMANCE.md` uses for its fixed bench
/// setup.
pub const DEFAULT_PROMPT: &str = "The capital of France is";

/// Build profile the report was measured with. Debug versus
/// release must be stated on every bench result.
pub fn profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
}

/// What to benchmark.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchConfig {
    pub model: PathBuf,
    pub prompt: String,
    pub context: u32,
    pub max_tokens: u32,
    pub repetitions: u32,
    /// One unmeasured warmup repetition before the measured reps.
    pub warmup: bool,
    pub gpu_layers: Option<u32>,
}

/// One measured repetition.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchRep {
    pub rep: u32,
    /// Prompt tokens the backend counted. `None` when the backend
    /// reports no count: unknown, never guessed.
    pub prompt_tokens: Option<u32>,
    pub tokens_generated: u32,
    /// Prompt-processing speed, tok/s. `None` when the prompt
    /// count is unknown.
    pub prompt_tok_s: Option<f64>,
    /// Generation speed, tok/s. `None` when no token was
    /// generated or no generation time passed.
    pub gen_tok_s: Option<f64>,
    pub ttft_ms: f64,
    pub total_ms: f64,
    /// FALCON's share of the drain, percent (D-13 split).
    pub falcon_overhead_pct: f64,
    pub finished: bool,
}

/// Means across reps. A rate averages only over the reps that
/// measured it; when no rep measured it, the mean is `None`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BenchAverages {
    pub prompt_tok_s: Option<f64>,
    pub gen_tok_s: Option<f64>,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub tokens_generated: f64,
}

pub fn averages(reps: &[BenchRep]) -> BenchAverages {
    if reps.is_empty() {
        return BenchAverages::default();
    }
    let n = reps.len() as f64;
    // Mean of the known values only; unknown stays unknown.
    let mean_known = |pick: fn(&BenchRep) -> Option<f64>| -> Option<f64> {
        let known: Vec<f64> = reps.iter().filter_map(pick).collect();
        if known.is_empty() {
            None
        } else {
            Some(known.iter().sum::<f64>() / known.len() as f64)
        }
    };
    BenchAverages {
        prompt_tok_s: mean_known(|r| r.prompt_tok_s),
        gen_tok_s: mean_known(|r| r.gen_tok_s),
        ttft_ms: reps.iter().map(|r| r.ttft_ms).sum::<f64>() / n,
        total_ms: reps.iter().map(|r| r.total_ms).sum::<f64>() / n,
        tokens_generated: reps
            .iter()
            .map(|r| f64::from(r.tokens_generated))
            .sum::<f64>()
            / n,
    }
}

/// The full bench result: setup plus one row per repetition.
#[derive(Debug, Clone)]
pub struct BenchReport {
    pub model: PathBuf,
    pub model_name: String,
    pub quantization: Option<String>,
    pub backend: String,
    pub profile: &'static str,
    pub context_tokens: u32,
    pub max_tokens: u32,
    pub repetitions: u32,
    pub warmup: bool,
    pub prompt: String,
    pub load_ms: f64,
    pub reps: Vec<BenchRep>,
    pub averages: BenchAverages,
}

impl BenchReport {
    /// Machine-readable report. Durations in milliseconds, rates
    /// in tok/s, unknown values as null.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "model": self.model.display().to_string(),
            "model_name": self.model_name,
            "quantization": self.quantization,
            "backend": self.backend,
            "profile": self.profile,
            "context_tokens": self.context_tokens,
            "max_tokens": self.max_tokens,
            "repetitions": self.repetitions,
            "warmup": self.warmup,
            "prompt": self.prompt,
            "load_ms": self.load_ms,
            "reps": self.reps.iter().map(|r| serde_json::json!({
                "rep": r.rep,
                "prompt_tokens": r.prompt_tokens,
                "tokens_generated": r.tokens_generated,
                "prompt_tok_s": r.prompt_tok_s,
                "gen_tok_s": r.gen_tok_s,
                "ttft_ms": r.ttft_ms,
                "total_ms": r.total_ms,
                "falcon_overhead_pct": r.falcon_overhead_pct,
                "finished": r.finished,
            })).collect::<Vec<_>>(),
            "averages": {
                "prompt_tok_s": self.averages.prompt_tok_s,
                "gen_tok_s": self.averages.gen_tok_s,
                "ttft_ms": self.averages.ttft_ms,
                "total_ms": self.averages.total_ms,
                "tokens_generated": self.averages.tokens_generated,
            },
        })
    }

    /// The text table: one row per rep plus an averages row.
    pub fn render_table(&self) -> String {
        let mut out = String::new();
        let quant = self.quantization.as_deref().unwrap_or("unknown quant");
        out.push_str(&format!(
            "bench: {} ({}) via {}, {} reps{} ({}), context {}\n",
            self.model_name,
            quant,
            self.backend,
            self.repetitions,
            if self.warmup { " + warmup" } else { "" },
            self.profile,
            self.context_tokens
        ));
        out.push_str("rep  pp tok/s  tg tok/s  TTFT      total     tokens\n");
        for rep in &self.reps {
            out.push_str(&format!(
                "{:>3}  {:>8}  {:>8}  {:>8}  {:>8}  {:>6}\n",
                rep.rep,
                fmt_rate(rep.prompt_tok_s),
                fmt_rate(rep.gen_tok_s),
                fmt_ms(rep.ttft_ms),
                fmt_ms(rep.total_ms),
                rep.tokens_generated
            ));
        }
        out.push_str(&format!(
            "avg  {:>8}  {:>8}  {:>8}  {:>8}  {:>6.1}\n",
            fmt_rate(self.averages.prompt_tok_s),
            fmt_rate(self.averages.gen_tok_s),
            fmt_ms(self.averages.ttft_ms),
            fmt_ms(self.averages.total_ms),
            self.averages.tokens_generated
        ));
        out
    }

    /// One-line summary, e.g. `qwen2.5-0.5b-instruct-q4_k_m
    /// (Q4_K_M), 3 reps: pp 34.5 tok/s, tg 18.2 tok/s`.
    pub fn summary_line(&self) -> String {
        let quant = self.quantization.as_deref().unwrap_or("unknown quant");
        format!(
            "{} ({}), {} reps: pp {} tok/s, tg {} tok/s",
            self.model_name,
            quant,
            self.repetitions,
            fmt_rate(self.averages.prompt_tok_s),
            fmt_rate(self.averages.gen_tok_s)
        )
    }
}

fn fmt_rate(rate: Option<f64>) -> String {
    match rate {
        Some(v) => format!("{v:.1}"),
        None => "n/a".to_string(),
    }
}

fn fmt_ms(ms: f64) -> String {
    if ms < 1000.0 {
        format!("{ms:.0} ms")
    } else {
        format!("{:.2} s", ms / 1000.0)
    }
}

/// Read a bench prompt from a file; `-` reads stdin.
pub fn read_prompt_file(path: &str) -> Result<String> {
    if path == "-" {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| FalconError::Internal(format!("failed to read prompt from stdin: {e}")))?;
        Ok(text.trim_end_matches(['\n', '\r']).to_string())
    } else {
        std::fs::read_to_string(path).map_err(|e| FalconError::Io {
            path: Some(PathBuf::from(path)),
            source: e,
        })
    }
}

/// Run the bench: load the model once, run the prompt
/// `config.repetitions` times (plus one unmeasured warmup rep
/// when `config.warmup`), then unload. Sampling is fixed greedy
/// (temperature 0, top-k 0, top-p 1, repeat penalty 1) so runs
/// are comparable. A generation that does not finish still
/// counts as a rep, with `finished` false; the error only
/// propagates when the generation itself fails.
pub fn run_bench(
    engine: &mut InferenceEngine,
    config: &BenchConfig,
    hardware: &HardwareProfile,
) -> Result<BenchReport> {
    if config.repetitions == 0 {
        return Err(FalconError::Internal(
            "repetitions must be at least 1".to_string(),
        ));
    }
    if config.max_tokens == 0 {
        return Err(FalconError::Internal(
            "max_tokens must be at least 1".to_string(),
        ));
    }
    // Metadata is best effort: a header that cannot be read still
    // gets a bench, with the quant unknown instead of guessed.
    let (model_name, quantization) = match falcon_models::read_metadata(&config.model) {
        Ok(meta) => (meta.name, meta.quantization),
        Err(_) => (
            config
                .model
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string(),
            None,
        ),
    };
    let spec = ModelSpec {
        path: config.model.clone(),
        format: ModelFormat::Gguf,
        context_tokens: config.context,
        gpu_layers: config.gpu_layers,
    };
    let load_started = std::time::Instant::now();
    let backend_id = engine.load(&spec, hardware)?;
    let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;

    let req = GenerationRequest {
        prompt: config.prompt.clone(),
        max_tokens: config.max_tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        stop_sequences: Vec::new(),
        context_limit: None,
        timeout: None,
        cancellation: None,
        ..Default::default()
    };
    if config.warmup {
        // Unmeasured: the first generation pays context init and
        // cold caches, so it is not part of the averages.
        engine.generate(&req)?;
    }
    let mut reps = Vec::with_capacity(config.repetitions as usize);
    for rep in 1..=config.repetitions {
        let out = engine.generate(&req)?;
        reps.push(rep_from_output(rep, &out));
    }
    engine.unload()?;
    Ok(BenchReport {
        model: config.model.clone(),
        model_name,
        quantization,
        backend: backend_id.to_string(),
        profile: profile(),
        context_tokens: config.context,
        max_tokens: config.max_tokens,
        repetitions: config.repetitions,
        warmup: config.warmup,
        prompt: config.prompt.clone(),
        load_ms,
        averages: averages(&reps),
        reps,
    })
}

/// Build one rep row from a generation result. Backend counters
/// win when reported; the FALCON-measured split (D-13) is the
/// fallback; unknown stays `None`.
fn rep_from_output(rep: u32, out: &falcon_inference::GeneratedText) -> BenchRep {
    let timing = &out.timing;
    let prompt_tok_s = timing
        .backend
        .and_then(|b| b.prompt_tokens_per_second())
        .or_else(|| timing.prompt_tokens_per_second());
    let gen_tok_s = timing
        .backend
        .and_then(|b| b.eval_tokens_per_second())
        .or_else(|| timing.tokens_per_second());
    BenchRep {
        rep,
        prompt_tokens: out.prompt_tokens,
        tokens_generated: out.tokens_generated,
        prompt_tok_s,
        gen_tok_s,
        ttft_ms: duration_ms(timing.time_to_first_token),
        total_ms: duration_ms(timing.total),
        falcon_overhead_pct: timing.falcon_overhead_fraction() * 100.0,
        finished: out.finished,
    }
}

fn duration_ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::{BackendRegistry, MockBackend};
    use falcon_hardware::detect;

    fn rep_with(rep: u32, prompt_tok_s: Option<f64>, gen_tok_s: f64) -> BenchRep {
        BenchRep {
            rep,
            prompt_tokens: Some(5),
            tokens_generated: 32,
            prompt_tok_s,
            gen_tok_s: Some(gen_tok_s),
            ttft_ms: 200.0,
            total_ms: 2000.0,
            falcon_overhead_pct: 0.01,
            finished: true,
        }
    }

    #[test]
    fn averages_are_means_of_the_rep_rates() {
        let reps = vec![
            rep_with(1, Some(30.0), 15.0),
            rep_with(2, Some(40.0), 20.0),
            rep_with(3, Some(35.0), 25.0),
        ];
        let avg = averages(&reps);
        assert_eq!(avg.prompt_tok_s, Some(35.0));
        assert_eq!(avg.gen_tok_s, Some(20.0));
        assert_eq!(avg.ttft_ms, 200.0);
        assert_eq!(avg.total_ms, 2000.0);
        assert_eq!(avg.tokens_generated, 32.0);
    }

    #[test]
    fn averages_skip_reps_where_a_rate_is_unknown() {
        // One rep with no prompt count: its pp is unknown, so the
        // pp mean covers only the two reps that measured it.
        let reps = vec![
            rep_with(1, Some(30.0), 15.0),
            rep_with(2, None, 20.0),
            rep_with(3, Some(40.0), 25.0),
        ];
        let avg = averages(&reps);
        assert_eq!(avg.prompt_tok_s, Some(35.0));
        assert_eq!(avg.gen_tok_s, Some(20.0));
    }

    #[test]
    fn averages_are_none_when_no_rep_measured_the_rate() {
        let reps = vec![rep_with(1, None, 15.0), rep_with(2, None, 20.0)];
        let avg = averages(&reps);
        assert_eq!(avg.prompt_tok_s, None);
        assert_eq!(avg.gen_tok_s, Some(17.5));
    }

    #[test]
    fn averages_of_no_reps_are_empty() {
        let avg = averages(&[]);
        assert_eq!(avg, BenchAverages::default());
    }

    #[test]
    fn summary_line_names_model_and_rates() {
        let reps = vec![rep_with(1, Some(30.0), 15.0), rep_with(2, Some(40.0), 20.0)];
        let report = BenchReport {
            model: PathBuf::from("qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            model_name: "qwen2.5-0.5b-instruct-q4_k_m".to_string(),
            quantization: Some("Q4_K_M".to_string()),
            backend: "llama-cpp".to_string(),
            profile: "debug",
            context_tokens: 4096,
            max_tokens: 64,
            repetitions: 2,
            warmup: true,
            prompt: DEFAULT_PROMPT.to_string(),
            load_ms: 400.0,
            averages: averages(&reps),
            reps,
        };
        assert_eq!(
            report.summary_line(),
            "qwen2.5-0.5b-instruct-q4_k_m (Q4_K_M), 2 reps: pp 35.0 tok/s, tg 17.5 tok/s"
        );
        let table = report.render_table();
        assert!(table.contains("qwen2.5-0.5b-instruct-q4_k_m (Q4_K_M)"));
        assert!(table.contains("avg"));
    }

    #[test]
    fn summary_line_shows_na_for_unknown_prompt_speed() {
        let reps = vec![rep_with(1, None, 15.0)];
        let report = BenchReport {
            model: PathBuf::from("m.gguf"),
            model_name: "m".to_string(),
            quantization: None,
            backend: "cpu".to_string(),
            profile: "debug",
            context_tokens: 4096,
            max_tokens: 64,
            repetitions: 1,
            warmup: false,
            prompt: DEFAULT_PROMPT.to_string(),
            load_ms: 1.0,
            averages: averages(&reps),
            reps,
        };
        assert_eq!(
            report.summary_line(),
            "m (unknown quant), 1 reps: pp n/a tok/s, tg 15.0 tok/s"
        );
    }

    #[test]
    fn json_report_has_the_expected_shape() {
        let reps = vec![rep_with(1, Some(30.0), 15.0)];
        let report = BenchReport {
            model: PathBuf::from("m.gguf"),
            model_name: "m".to_string(),
            quantization: Some("Q4_K_M".to_string()),
            backend: "cpu".to_string(),
            profile: "debug",
            context_tokens: 4096,
            max_tokens: 64,
            repetitions: 1,
            warmup: true,
            prompt: DEFAULT_PROMPT.to_string(),
            load_ms: 400.0,
            averages: averages(&reps),
            reps,
        };
        let json = report.to_json();
        assert_eq!(json["model_name"], "m");
        assert_eq!(json["quantization"], "Q4_K_M");
        assert_eq!(json["profile"], "debug");
        assert_eq!(json["repetitions"], 1);
        assert_eq!(json["reps"].as_array().unwrap().len(), 1);
        assert_eq!(json["reps"][0]["tokens_generated"], 32);
        assert_eq!(json["reps"][0]["prompt_tok_s"], 30.0);
        assert_eq!(json["averages"]["gen_tok_s"], 15.0);
    }

    fn engine_with_mock() -> InferenceEngine {
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        InferenceEngine::new(registry)
    }

    fn model_file() -> tempfile::NamedTempFile {
        use std::io::Write;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"fake gguf").unwrap();
        file
    }

    #[test]
    fn bench_with_mock_backend_reports_shape_and_averages() {
        let mut engine = engine_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        let config = BenchConfig {
            model: file.path().to_path_buf(),
            prompt: DEFAULT_PROMPT.to_string(),
            context: 4096,
            max_tokens: 4,
            repetitions: 2,
            warmup: true,
            gpu_layers: None,
        };
        let report = run_bench(&mut engine, &config, &hardware).unwrap();
        // Warmup ran, then two measured reps, model unloaded.
        assert!(!engine.is_loaded());
        assert_eq!(report.reps.len(), 2);
        assert_eq!(report.repetitions, 2);
        assert!(report.warmup);
        assert_eq!(report.backend, "cpu");
        assert_eq!(report.profile, profile());
        // The mock emits 4 fixed tokens per generation and reports
        // no prompt count and no backend counters.
        for rep in &report.reps {
            assert_eq!(rep.tokens_generated, 4);
            assert!(rep.finished);
            assert_eq!(rep.prompt_tokens, None);
            assert_eq!(rep.prompt_tok_s, None);
            let gen_rate = rep.gen_tok_s.expect("generation speed measured");
            assert!(gen_rate > 0.0);
        }
        // Averages: pp unknown (no rep measured it), tg the mean
        // of the two rep rates.
        assert_eq!(report.averages.prompt_tok_s, None);
        let expected_tg =
            (report.reps[0].gen_tok_s.unwrap() + report.reps[1].gen_tok_s.unwrap()) / 2.0;
        assert_eq!(report.averages.gen_tok_s, Some(expected_tg));
        // The JSON carries the same shape.
        let json = report.to_json();
        assert_eq!(json["reps"].as_array().unwrap().len(), 2);
        assert!(json["reps"][0]["prompt_tok_s"].is_null());
        assert!(json["averages"]["prompt_tok_s"].is_null());
    }

    #[test]
    fn bench_without_warmup_runs_only_the_measured_reps() {
        let mut engine = engine_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        let config = BenchConfig {
            model: file.path().to_path_buf(),
            prompt: DEFAULT_PROMPT.to_string(),
            context: 4096,
            max_tokens: 2,
            repetitions: 3,
            warmup: false,
            gpu_layers: None,
        };
        let report = run_bench(&mut engine, &config, &hardware).unwrap();
        assert_eq!(report.reps.len(), 3);
        assert!(!report.warmup);
        assert!(report.reps.iter().all(|r| r.tokens_generated == 2));
    }

    #[test]
    fn bench_rejects_zero_repetitions_and_zero_max_tokens() {
        let mut engine = engine_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        let base = BenchConfig {
            model: file.path().to_path_buf(),
            prompt: DEFAULT_PROMPT.to_string(),
            context: 4096,
            max_tokens: 4,
            repetitions: 1,
            warmup: false,
            gpu_layers: None,
        };
        let err = run_bench(
            &mut engine,
            &BenchConfig {
                repetitions: 0,
                ..base.clone()
            },
            &hardware,
        )
        .unwrap_err();
        assert!(err.to_string().contains("repetitions"));
        let err = run_bench(
            &mut engine,
            &BenchConfig {
                max_tokens: 0,
                ..base
            },
            &hardware,
        )
        .unwrap_err();
        assert!(err.to_string().contains("max_tokens"));
    }

    #[test]
    fn prompt_file_reads_a_file_and_missing_file_errors() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        use std::io::Write;
        file.write_all(b"hello from file").unwrap();
        let text = read_prompt_file(file.path().to_str().unwrap()).unwrap();
        assert_eq!(text, "hello from file");
        let err = read_prompt_file("/no/such/prompt.txt").unwrap_err();
        assert!(err.to_string().contains("prompt"));
    }
}
