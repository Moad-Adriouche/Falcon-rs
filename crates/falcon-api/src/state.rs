//! The server's shared state: the engine, the scheduler, the
//! model registry, and the counters. Everything behind a plain
//! `std::sync::Mutex`, held only for short work or inside
//! `spawn_blocking`, never across an `.await`.
//!
//! One rule shapes this file: the scheduler owns memory
//! reservations. The engine runs without a memory manager here,
//! so a load reserves exactly once, through the scheduler's
//! `note_loaded`, and a generation reserves only the estimate
//! above what the loaded model already holds, so the weights are
//! not counted twice.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use falcon_backends::{BackendId, BackendRegistry, ModelFormat, ModelSpec};
use falcon_core::config::FalconConfig;
use falcon_core::{FalconError, Result};
use falcon_hardware::{HardwareProfile, detect};
use falcon_inference::InferenceEngine;
use falcon_memory::{EstimateInputs, MemoryManager, MemorySnapshot};
use falcon_models::ModelRegistry;
use falcon_scheduler::{Scheduler, SchedulerStatus};
use falcon_telemetry::{Diagnostics, DiagnosticsSnapshot, Metrics, MetricsSnapshot};

/// A model the engine currently has loaded.
#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub name: String,
    pub path: PathBuf,
    pub backend: BackendId,
    pub context_tokens: u32,
    pub gpu_layers: Option<u32>,
}

/// The server's shared state.
pub struct Runtime {
    pub config: FalconConfig,
    pub hardware: HardwareProfile,
    engine: Mutex<InferenceEngine>,
    scheduler: Mutex<Scheduler>,
    registry: Mutex<ModelRegistry>,
    loaded: Mutex<Option<LoadedModel>>,
    telemetry: Metrics,
    diagnostics: Diagnostics,
    admin_token: String,
    admin_token_generated: bool,
    id_counter: AtomicU64,
    started_at: Instant,
}

impl Runtime {
    /// Build the runtime around an explicit backend registry.
    /// Tests pass a mock registry; the CLI passes the default one.
    pub fn with_backends(config: FalconConfig, backends: BackendRegistry) -> Result<Self> {
        let hardware = detect()?;
        let snapshot = MemorySnapshot::from_profile(&hardware);
        let scheduler = Scheduler::new(MemoryManager::new(config.memory.clone()), snapshot);
        let mut registry = ModelRegistry::new();
        // A missing model directory is not a startup error: the
        // server starts empty and discovers models when they
        // appear. A real I/O error is logged the same way by
        // `discover` and also leaves the registry empty.
        let _ = registry.discover(&config.model_dir);
        let (admin_token, admin_token_generated) = match &config.api.admin_token {
            Some(token) => (token.clone(), false),
            None => (generate_token()?, true),
        };
        Ok(Self {
            config,
            hardware,
            engine: Mutex::new(InferenceEngine::new(backends)),
            scheduler: Mutex::new(scheduler),
            registry: Mutex::new(registry),
            loaded: Mutex::new(None),
            telemetry: Metrics::new(),
            diagnostics: Diagnostics::default(),
            admin_token,
            admin_token_generated,
            id_counter: AtomicU64::new(0),
            started_at: Instant::now(),
        })
    }

    /// Build the runtime with the default backends (llama.cpp as
    /// the CPU path).
    pub fn with_default_backends(config: FalconConfig) -> Result<Self> {
        Self::with_backends(config, falcon_backends::default_registry())
    }

    pub fn admin_token(&self) -> &str {
        &self.admin_token
    }

    /// Admin auth: the D-06 token, or any live stored API key.
    /// The key file is re-read on every call, so CLI changes
    /// apply without a server restart.
    pub fn is_admin(&self, presented: &str) -> bool {
        crate::apikeys::verify_admin(&self.admin_token, presented)
    }

    pub fn admin_token_generated(&self) -> bool {
        self.admin_token_generated
    }

    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    /// Next completion id, e.g. `cmpl-12`. One counter for both
    /// completion kinds; ids only need to be unique per server.
    pub fn next_id(&self, prefix: &str) -> String {
        let n = self.id_counter.fetch_add(1, Ordering::SeqCst) + 1;
        format!("{prefix}-{n}")
    }

    /// Process metrics, for `GET /metrics`. In-memory only; the
    /// numbers reset when the server restarts.
    pub fn metrics(&self) -> MetricsSnapshot {
        self.telemetry.snapshot()
    }

    pub fn diagnostics(&self) -> DiagnosticsSnapshot {
        self.diagnostics.snapshot()
    }

    /// Telemetry recording is a no-op when `[telemetry] enabled`
    /// is false. Every `record_*` below checks this first, so a
    /// disabled server records nothing at all.
    fn telemetry_on(&self) -> bool {
        self.config.telemetry.enabled
    }

    pub fn record_request(&self) {
        if self.telemetry_on() {
            self.telemetry.record_request();
        }
    }

    pub fn record_error(&self) {
        if self.telemetry_on() {
            self.telemetry.record_error();
        }
    }

    /// Record an error message in the diagnostics history. The
    /// caller passes an already-redacted message: internal paths
    /// never reach the history.
    pub fn record_diagnostic_error(&self, message: &str) {
        if self.telemetry_on() {
            self.diagnostics.record_error(message);
        }
    }

    pub fn record_generation_timing(&self, timing: &falcon_telemetry::GenerationTiming) {
        if self.telemetry_on() {
            self.telemetry.record_generation(timing);
        }
    }

    pub fn record_load(&self, duration: Duration) {
        if self.telemetry_on() {
            self.telemetry.record_load(duration);
        }
    }

    pub fn record_load_error(&self) {
        if self.telemetry_on() {
            self.telemetry.record_load_error();
        }
    }

    pub fn record_admission(&self, duration: Duration) {
        if self.telemetry_on() {
            self.telemetry.record_admission(duration);
        }
    }

    pub fn record_selection(&self, backend: &BackendId, model: &str) {
        if self.telemetry_on() {
            self.diagnostics.record_selection(backend.as_str(), model);
        }
    }

    /// Paths that must never appear in an error body.
    pub fn redact_paths(&self) -> Vec<PathBuf> {
        crate::errors::redaction_paths(&self.config.model_dir)
    }

    /// Models the registry knows about, with their state. Runs
    /// discovery first, so files added while the server runs show
    /// up. The loaded model reports `loaded`, the rest
    /// `registered`.
    pub fn list_models(&self) -> Vec<(String, &'static str)> {
        let loaded_name = self.loaded.lock().unwrap().as_ref().map(|l| l.name.clone());
        let mut registry = self.registry.lock().unwrap();
        let _ = registry.discover(&self.config.model_dir);
        registry
            .names()
            .into_iter()
            .map(|name| {
                let state = if Some(&name) == loaded_name.as_ref() {
                    "loaded"
                } else {
                    "registered"
                };
                (name, state)
            })
            .collect()
    }

    /// Path for a model name, discovering the directory first.
    /// `None` means the server knows no model by that name.
    pub fn resolve_model(&self, name: &str) -> Option<PathBuf> {
        let mut registry = self.registry.lock().unwrap();
        if registry.get(name).is_none() {
            let _ = registry.discover(&self.config.model_dir);
        }
        registry.get(name).map(|m| m.path.clone())
    }

    /// The loaded model, if the requested name is the one loaded.
    pub fn loaded_model(&self) -> Option<LoadedModel> {
        self.loaded.lock().unwrap().clone()
    }

    pub fn scheduler_status(&self) -> SchedulerStatus {
        self.scheduler.lock().unwrap().status()
    }

    pub fn memory_reserved_bytes(&self) -> u64 {
        self.scheduler.lock().unwrap().reserved_ram()
    }

    /// Load a model. Blocking work: call from `spawn_blocking`.
    /// Loading the already-loaded model is a no-op success.
    /// The budget is checked first, through the scheduler, so a
    /// load that does not fit is refused before the backend sees
    /// the model; on a backend failure the reservation is released
    /// again and the old model (if a different one was loaded)
    /// stays untouched, because the engine unloads it only after
    /// the new load succeeds. A request without a layer count uses
    /// the `[gpu] default_layers` from the config.
    pub fn load_model(
        &self,
        name: &str,
        context_tokens: u32,
        gpu_layers: Option<u32>,
    ) -> Result<BackendId> {
        let gpu_layers = gpu_layers.or(self.config.gpu.default_layers);
        if let Some(loaded) = self.loaded.lock().unwrap().as_ref() {
            if loaded.name == name {
                return Ok(loaded.backend.clone());
            }
        }
        let path = self
            .resolve_model(name)
            .ok_or_else(|| FalconError::Internal(format!("unknown model '{name}'")))?;
        let inputs = estimate_inputs(&path, context_tokens, gpu_layers, &self.hardware);
        self.scheduler.lock().unwrap().note_loaded(name, &inputs)?;
        let spec = ModelSpec {
            path: path.clone(),
            format: ModelFormat::Gguf,
            context_tokens,
            gpu_layers,
        };
        let load_started = Instant::now();
        let backend = {
            let mut engine = self.engine.lock().unwrap();
            engine.load(&spec, &self.hardware)
        };
        let backend = match backend {
            Ok(backend) => {
                self.record_load(load_started.elapsed());
                self.record_selection(&backend, name);
                backend
            }
            Err(e) => {
                self.record_load_error();
                self.scheduler.lock().unwrap().note_unloaded(name);
                return Err(e);
            }
        };
        // The engine unloaded the previous model, if any, as part
        // of this load; drop its scheduler reservation too.
        let old = {
            let mut loaded = self.loaded.lock().unwrap();
            let old = loaded.replace(LoadedModel {
                name: name.to_string(),
                path,
                backend: backend.clone(),
                context_tokens,
                gpu_layers,
            });
            old
        };
        if let Some(old) = old {
            if old.name != name {
                self.scheduler.lock().unwrap().note_unloaded(&old.name);
            }
        }
        Ok(backend)
    }

    /// Unload a model. Blocking work: call from `spawn_blocking`.
    /// Refuses an unknown model and a model that is not loaded.
    pub fn unload_model(&self, name: &str) -> Result<()> {
        let loaded = self.loaded.lock().unwrap().clone();
        match loaded {
            Some(current) if current.name == name => {}
            Some(_) => {
                return Err(FalconError::Internal(format!(
                    "model '{name}' is not loaded"
                )));
            }
            None => {
                if self.resolve_model(name).is_none() {
                    return Err(FalconError::Internal(format!("unknown model '{name}'")));
                }
                return Err(FalconError::Internal(format!(
                    "model '{name}' is not loaded"
                )));
            }
        }
        {
            let mut engine = self.engine.lock().unwrap();
            engine.unload()?;
        }
        self.scheduler.lock().unwrap().note_unloaded(name);
        *self.loaded.lock().unwrap() = None;
        Ok(())
    }

    /// Admit a generation workload. Expired leases are reaped
    /// first, so a lease whose deadline passed (a generation that
    /// never returned it) cannot block admission forever: the
    /// reaping that only existed in tests before Phase 12 now runs
    /// on the real admission path. Returns the workload id and
    /// the scheduler's decision: `Admitted` carries the lease,
    /// `Evict` names loaded models to unload before retrying,
    /// `None` means it cannot run now (model busy, or it failed
    /// admission; check `workload_error` for the reason).
    pub fn admit_workload(
        &self,
        workload: falcon_scheduler::Workload,
    ) -> (falcon_scheduler::WorkloadId, falcon_scheduler::Admission) {
        let mut scheduler = self.scheduler.lock().unwrap();
        scheduler.reap_expired(std::time::Instant::now());
        let id = scheduler.submit(workload);
        let decision = scheduler.admit_next();
        (id, decision)
    }

    /// Reap leases past their deadline now, releasing their
    /// reservations and failing their workloads. Returns the
    /// failed workload ids. Admission already does this; this
    /// entry point exists so shutdown and diagnostics can do it
    /// without submitting a workload.
    pub fn reap_expired_leases(&self) -> Vec<falcon_scheduler::WorkloadId> {
        self.scheduler
            .lock()
            .unwrap()
            .reap_expired(std::time::Instant::now())
    }

    /// Cancel every running workload's token, so in-flight
    /// generations stop at the next token check. Used on server
    /// shutdown. The leases are still returned by the generation
    /// tasks themselves, through `complete_lease`, so cancelling
    /// here never leaks a reservation. Returns the cancelled ids.
    pub fn cancel_running_workloads(&self) -> Vec<falcon_scheduler::WorkloadId> {
        self.scheduler.lock().unwrap().cancel_all_running()
    }

    /// The scheduler's decision for a workload that was not
    /// admitted: the failure reason when it failed, else `None`
    /// (it is still queued, i.e. the model is busy).
    pub fn workload_error(&self, id: falcon_scheduler::WorkloadId) -> Option<String> {
        self.scheduler
            .lock()
            .unwrap()
            .workload(id)
            .and_then(|w| w.last_error.clone())
    }

    /// Cancel a workload that will not run, so it does not sit
    /// queued forever. The API answers 409/503 at once instead
    /// of queueing, so a refused workload is cancelled here.
    pub fn cancel_workload(&self, id: falcon_scheduler::WorkloadId) {
        self.scheduler.lock().unwrap().cancel(id);
    }

    /// Evict the named loaded models (unload them through the
    /// engine) so a waiting workload can be admitted. Blocking
    /// work: call from `spawn_blocking`. Names that are not
    /// loaded, or that are Running, are skipped by the caller:
    /// this only unloads models the scheduler named.
    pub fn evict_models(&self, names: &[String]) {
        for name in names {
            let is_loaded = self
                .loaded
                .lock()
                .unwrap()
                .as_ref()
                .map(|l| l.name == *name)
                .unwrap_or(false);
            if is_loaded {
                let mut engine = self.engine.lock().unwrap();
                let _ = engine.unload();
                drop(engine);
                self.scheduler.lock().unwrap().note_unloaded(name);
                *self.loaded.lock().unwrap() = None;
            } else {
                self.scheduler.lock().unwrap().note_unloaded(name);
            }
        }
    }

    /// The models the scheduler would evict to free `bytes`, in
    /// eviction order. Never includes a Running model.
    pub fn eviction_for(&self, bytes: u64) -> Vec<String> {
        self.scheduler.lock().unwrap().eviction_for(bytes)
    }

    /// Return a lease: release its reservation and mark the
    /// workload done. Called from the generation task, on every
    /// path out, so a lease is never left held.
    pub fn complete_lease(
        &self,
        lease: falcon_scheduler::Lease,
        outcome: falcon_scheduler::WorkloadOutcome,
    ) {
        self.scheduler.lock().unwrap().complete(lease.id, outcome);
    }

    /// The workload's cancellation token, for the generation
    /// request. Cancelling it stops the generation; the scheduler
    /// uses the same token if the workload is cancelled.
    pub fn workload_token(
        &self,
        id: falcon_scheduler::WorkloadId,
    ) -> Option<falcon_backends::CancellationToken> {
        self.scheduler
            .lock()
            .unwrap()
            .workload(id)
            .map(|w| w.cancellation.clone())
    }

    /// Lock the engine for a generation. The caller holds the
    /// guard for the whole drain and releases it after; no other
    /// generation or load can start meanwhile.
    pub fn engine(&self) -> std::sync::MutexGuard<'_, InferenceEngine> {
        self.engine.lock().unwrap()
    }

    /// The scheduler, for status reads. Short-lived locks only.
    pub fn scheduler(&self) -> std::sync::MutexGuard<'_, Scheduler> {
        self.scheduler.lock().unwrap()
    }
}

/// Estimate inputs for a model file: file size is exact, the rest
/// is the Phase 7 estimator's defaults (context, batch 512). The
/// offload fraction comes from the layer count only when the
/// machine has a GPU with known dedicated VRAM; a shared-memory
/// GPU keeps the weights in RAM.
pub fn estimate_inputs(
    path: &std::path::Path,
    context_tokens: u32,
    gpu_layers: Option<u32>,
    hardware: &HardwareProfile,
) -> EstimateInputs {
    let (architecture, quantization, layer_count, kv_bytes_per_token) =
        match falcon_models::read_metadata(path) {
            Ok(meta) => {
                let kv = meta.kv_bytes_per_token();
                (meta.architecture, meta.quantization, meta.layer_count, kv)
            }
            Err(_) => (None, None, None, None),
        };
    let dedicated_vram_known = hardware
        .gpus
        .iter()
        .any(|g| g.dedicated_memory_bytes.is_some());
    let gpu_offload_fraction = match (gpu_layers, layer_count) {
        (Some(layers), Some(total)) => {
            falcon_memory::offload_fraction(layers, total, dedicated_vram_known)
        }
        _ => None,
    };
    EstimateInputs {
        file_size_bytes: std::fs::metadata(path).ok().map(|m| m.len()).unwrap_or(0),
        architecture,
        quantization,
        context_tokens,
        batch_tokens: 512,
        gpu_layers,
        gpu_offload_fraction,
        // From the GGUF header when it carries the fields; the
        // estimator's flat default only when it does not.
        kv_bytes_per_token,
    }
}

/// Estimate inputs for one embedding call on the loaded model.
/// Embedding creates a second context (dropped again after the
/// call), so the scheduler must reserve that context for the
/// call's duration, on top of the loaded model's reservation.
/// The scheduler credits what the loaded model already holds and
/// reserves only the difference, so these inputs describe
/// weights plus two contexts: doubled context and batch, plus
/// one extra backend overhead in the file size. The net
/// reservation is then exactly the second context (its KV cache,
/// compute scratch and overhead), with the weights counted once.
pub fn embed_estimate_inputs(
    path: &std::path::Path,
    context_tokens: u32,
    gpu_layers: Option<u32>,
    hardware: &HardwareProfile,
) -> EstimateInputs {
    let mut inputs = estimate_inputs(path, context_tokens, gpu_layers, hardware);
    inputs.context_tokens = context_tokens.saturating_mul(2);
    inputs.batch_tokens = inputs.batch_tokens.saturating_mul(2);
    inputs.file_size_bytes = inputs
        .file_size_bytes
        .saturating_add(falcon_memory::DEFAULT_BACKEND_OVERHEAD_BYTES);
    inputs
}

/// A random admin token: 24 bytes from the OS, hex-encoded.
/// Linux only by design (the whole project targets Linux).
/// Reads exactly 24 bytes: `/dev/urandom` never ends, so a
/// plain file read would grow memory without bound.
fn generate_token() -> Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open("/dev/urandom")
        .map_err(|e| FalconError::Internal(format!("cannot generate an admin token: {e}")))?;
    let mut bytes = [0u8; 24];
    file.read_exact(&mut bytes)
        .map_err(|e| FalconError::Internal(format!("cannot generate an admin token: {e}")))?;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::{BackendRegistry, MockBackend};
    use std::io::Write;

    fn test_runtime() -> Runtime {
        let dir = tempfile::tempdir().unwrap();
        let mut config = FalconConfig::default();
        config.model_dir = dir.path().to_path_buf();
        // Keep run history in the temp dir too, so a test
        // that records a run never touches the real data dir.
        config.data_dir = dir.path().to_path_buf();
        // Keep the temp dir alive for the test by leaking it: the
        // runtime only reads the path, and the dir is removed when
        // the test process exits.
        let _ = Box::leak(Box::new(dir));
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        Runtime::with_backends(config, registry).unwrap()
    }

    fn model_file(dir: &std::path::Path, name: &str) -> PathBuf {
        let path = dir.join(format!("{name}.gguf"));
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"GGUF").unwrap();
        path
    }

    #[test]
    fn embed_estimate_nets_to_the_second_context_only() {
        let runtime = test_runtime();
        let dir = runtime.config.model_dir.clone();
        let path = model_file(&dir, "alpha");
        let loaded =
            falcon_memory::estimate(&estimate_inputs(&path, 4096, None, &runtime.hardware));
        let embed =
            falcon_memory::estimate(&embed_estimate_inputs(&path, 4096, None, &runtime.hardware));
        // The scheduler credits the loaded reservation and
        // reserves the difference: one more KV cache, one more
        // compute scratch, one more backend overhead. The
        // weights are not counted twice.
        let net = embed.ram_bytes - loaded.ram_bytes;
        let kv = 4096 * falcon_memory::DEFAULT_KV_BYTES_PER_TOKEN;
        let compute = 512 * falcon_memory::DEFAULT_COMPUTE_BYTES_PER_TOKEN;
        assert_eq!(
            net,
            kv + compute + falcon_memory::DEFAULT_BACKEND_OVERHEAD_BYTES
        );
    }

    #[test]
    fn generated_token_is_hex_and_long_enough() {
        let token = generate_token().unwrap();
        assert!(token.len() >= 32);
        assert!(token.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(token, generate_token().unwrap());
    }

    #[test]
    fn list_models_discovers_files_and_marks_the_loaded_one() {
        let runtime = test_runtime();
        let dir = runtime.config.model_dir.clone();
        model_file(&dir, "alpha");
        let models = runtime.list_models();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].0, "alpha");
        assert_eq!(models[0].1, "registered");
        runtime.load_model("alpha", 2048, None).unwrap();
        let models = runtime.list_models();
        assert_eq!(models[0].1, "loaded");
        runtime.unload_model("alpha").unwrap();
    }

    #[test]
    fn loading_an_unknown_model_is_an_error() {
        let runtime = test_runtime();
        let err = runtime.load_model("nope", 2048, None).unwrap_err();
        assert!(err.to_string().contains("unknown model"));
    }

    #[test]
    fn loading_twice_is_idempotent() {
        let runtime = test_runtime();
        let dir = runtime.config.model_dir.clone();
        model_file(&dir, "alpha");
        let first = runtime.load_model("alpha", 2048, None).unwrap();
        let second = runtime.load_model("alpha", 2048, None).unwrap();
        assert_eq!(first, second);
        runtime.unload_model("alpha").unwrap();
    }

    #[test]
    fn unload_of_a_model_that_is_not_loaded_is_an_error() {
        let runtime = test_runtime();
        let dir = runtime.config.model_dir.clone();
        model_file(&dir, "alpha");
        let err = runtime.unload_model("alpha").unwrap_err();
        assert!(err.to_string().contains("is not loaded"));
    }

    #[test]
    fn expired_lease_is_reaped_and_frees_its_reservation() {
        use falcon_scheduler::{Priority, Workload, WorkloadOutcome};
        use std::time::Duration;

        let runtime = test_runtime();
        let dir = runtime.config.model_dir.clone();
        let path = model_file(&dir, "alpha");
        runtime.load_model("alpha", 2048, None).unwrap();
        let reserved_after_load = runtime.memory_reserved_bytes();
        assert!(reserved_after_load > 0);
        let inputs = estimate_inputs(&path, 2048, None, &runtime.hardware);
        let workload = Workload::new("alpha", BackendId::new("cpu"), Priority::Normal, inputs)
            .with_lease_timeout(Duration::from_millis(1));
        let (id, decision) = runtime.admit_workload(workload);
        let lease = match decision {
            falcon_scheduler::Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(runtime.scheduler_status().running, 1);
        std::thread::sleep(Duration::from_millis(5));
        // Admission reaps first, but this call reaps directly:
        // the expired lease is returned and its reservation freed.
        let reaped = runtime.reap_expired_leases();
        assert_eq!(reaped, vec![id]);
        assert_eq!(runtime.scheduler_status().running, 0);
        assert_eq!(runtime.memory_reserved_bytes(), reserved_after_load);
        assert!(
            runtime
                .workload_error(id)
                .as_deref()
                .unwrap()
                .contains("lease expired")
        );
        // A lease that was already reaped cannot be completed.
        runtime.complete_lease(lease, WorkloadOutcome::Cancelled);
        assert_eq!(runtime.scheduler_status().running, 0);
        runtime.unload_model("alpha").unwrap();
    }

    #[test]
    fn admission_reaps_an_expired_lease_before_deciding() {
        use falcon_scheduler::{Priority, Workload};
        use std::time::Duration;

        let runtime = test_runtime();
        let dir = runtime.config.model_dir.clone();
        let path = model_file(&dir, "alpha");
        runtime.load_model("alpha", 2048, None).unwrap();
        let inputs = estimate_inputs(&path, 2048, None, &runtime.hardware);
        let first = Workload::new("alpha", BackendId::new("cpu"), Priority::Normal, inputs)
            .with_lease_timeout(Duration::from_millis(1));
        let (first_id, decision) = runtime.admit_workload(first);
        assert!(matches!(decision, falcon_scheduler::Admission::Admitted(_)));
        std::thread::sleep(Duration::from_millis(5));
        // The next admission reaps the expired lease first, so
        // the model is free again even though nobody returned it.
        let inputs = estimate_inputs(&path, 2048, None, &runtime.hardware);
        let second = Workload::new("alpha", BackendId::new("cpu"), Priority::Normal, inputs);
        let (second_id, decision) = runtime.admit_workload(second);
        assert_ne!(first_id, second_id);
        assert!(
            matches!(decision, falcon_scheduler::Admission::Admitted(_)),
            "second admission blocked by the expired lease: {decision:?}"
        );
        assert!(
            runtime
                .workload_error(first_id)
                .as_deref()
                .unwrap()
                .contains("lease expired")
        );
        let lease = match decision {
            falcon_scheduler::Admission::Admitted(lease) => lease,
            _ => unreachable!(),
        };
        runtime.complete_lease(lease, falcon_scheduler::WorkloadOutcome::Completed);
        runtime.unload_model("alpha").unwrap();
    }

    #[test]
    fn cancel_running_workloads_cancels_tokens_without_leaking_leases() {
        use falcon_scheduler::{Priority, Workload, WorkloadOutcome};

        let runtime = test_runtime();
        let dir = runtime.config.model_dir.clone();
        let path = model_file(&dir, "alpha");
        runtime.load_model("alpha", 2048, None).unwrap();
        let inputs = estimate_inputs(&path, 2048, None, &runtime.hardware);
        let (id, decision) = runtime.admit_workload(Workload::new(
            "alpha",
            BackendId::new("cpu"),
            Priority::Normal,
            inputs,
        ));
        let lease = match decision {
            falcon_scheduler::Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        let cancelled = runtime.cancel_running_workloads();
        assert_eq!(cancelled, vec![id]);
        assert!(runtime.workload_token(id).unwrap().is_cancelled());
        // Cancelling alone frees nothing; the lease is returned
        // when the generation task ends.
        assert_eq!(runtime.scheduler_status().running, 1);
        runtime.complete_lease(lease, WorkloadOutcome::Cancelled);
        assert_eq!(runtime.scheduler_status().running, 0);
        assert!(runtime.cancel_running_workloads().is_empty());
        runtime.unload_model("alpha").unwrap();
    }
}
