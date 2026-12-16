//! The server's shared state: the model pool, the scheduler,
//! the model registry, and the counters. Everything behind a
//! plain `std::sync::Mutex`, held only for short work or
//! inside `spawn_blocking`, never across an `.await`.
//!
//! One rule shapes this file: the scheduler owns memory
//! reservations. The pool runs without a memory manager here,
//! so a load reserves exactly once, through the scheduler's
//! `note_loaded`, and a generation reserves only the estimate
//! above what the loaded model already holds, so the weights
//! are not counted twice. Two names sharing one pool entry
//! (same file, context and GPU layers) share one scheduler
//! reservation too: the first name owns it, admission for an
//! alias runs under the owner's name, and ownership moves to
//! a surviving alias when the owner unloads.
//!
//! A second rule guards each loaded model's identity.
//! Admission pins the model it admitted for; load, unload and
//! eviction of that model wait for its pins to drain, so an
//! admitted generation can never run on a different model
//! than the one it was admitted for. Pins and switches are
//! per model now: loading a second model does not disturb
//! work admitted for the first, and different resident models
//! can generate in parallel within the pool admission budget
//! (O5); same-model work serialises on the entry gate.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use falcon_backends::{BackendId, BackendRegistry, ModelFormat, ModelSpec};
use falcon_core::config::FalconConfig;
use falcon_core::locking::LockRecover;
use falcon_core::{FalconError, Result};
use falcon_hardware::{HardwareProfile, detect};
use falcon_inference::ModelPool;
use falcon_memory::{EstimateInputs, MemoryManager, MemorySnapshot};
use falcon_models::ModelRegistry;
use falcon_scheduler::{Scheduler, SchedulerStatus};
use falcon_telemetry::{Diagnostics, DiagnosticsSnapshot, Metrics, MetricsSnapshot};

/// Load-time options a client may request beside context
/// and GPU layers. `flash_attn` is applied as the model's
/// generation default (threaded to
/// `GenerationRequest::flash_attn` per request). The cache
/// types are validated, stored, and threaded to context
/// creation on the first generation after load
/// (`GenerationRequest::cache_type_k/v`); responses echo
/// them with `cache_type_applied: true`. Changing them
/// needs a reload.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadOptions {
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub flash_attn: Option<bool>,
}

impl LoadOptions {
    /// Validate and canonicalise the cache types, so stored
    /// values are always from the allowed set in lower case,
    /// whoever the caller was.
    fn validated(self) -> Result<Self> {
        let cache_type_k =
            crate::types::validate_cache_type("cache_type_k", self.cache_type_k.as_deref())
                .map_err(FalconError::invalid_request)?;
        let cache_type_v =
            crate::types::validate_cache_type("cache_type_v", self.cache_type_v.as_deref())
                .map_err(FalconError::invalid_request)?;
        Ok(Self {
            cache_type_k,
            cache_type_v,
            flash_attn: self.flash_attn,
        })
    }
}

/// A model the pool currently has loaded, under one name.
#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub name: String,
    pub path: PathBuf,
    pub backend: BackendId,
    pub context_tokens: u32,
    pub gpu_layers: Option<u32>,
    /// Options requested at load time; see `LoadOptions`
    /// for what is applied and what is only stored.
    pub load_options: LoadOptions,
    /// Measured load time, for honest switch-cost display.
    pub load_ms: u64,
    pub loaded_at: Instant,
    /// When this name shares its pool entry with an earlier
    /// name, that owner name holds the scheduler reservation.
    pub shared_with: Option<String>,
}

impl LoadedModel {
    /// The name the scheduler knows this entry by.
    pub fn scheduler_name(&self) -> &str {
        self.shared_with.as_deref().unwrap_or(&self.name)
    }

    fn same_entry(
        &self,
        path: &std::path::Path,
        context_tokens: u32,
        gpu_layers: Option<u32>,
        load_options: &LoadOptions,
    ) -> bool {
        // Load options are part of the identity: reloading
        // with different requested options must update the
        // stored record, never report success while keeping
        // the old values.
        self.context_tokens == context_tokens
            && self.gpu_layers == gpu_layers
            && &self.load_options == load_options
            && canonical(&self.path) == canonical(path)
    }
}

fn canonical(path: &std::path::Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Lifecycle coordination between model switches and admitted
/// work, per model. `pins` maps an admitted workload to the
/// scheduler name of the model it runs on; a switch of that
/// model waits for its pins to empty and refuses new
/// admissions for it meanwhile. `refused` tracks workloads
/// admission turned away until the caller cancels them, so a
/// stale queued workload can be cleaned up before the next
/// admission instead of blocking or winning it.
#[derive(Default)]
struct Lifecycle {
    switch_waiting: HashSet<String>,
    switching: HashSet<String>,
    pins: HashMap<falcon_scheduler::WorkloadId, String>,
    refused: HashMap<falcon_scheduler::WorkloadId, Option<String>>,
}

/// Held for the duration of one model's switch. Dropping it
/// clears the switching flag and wakes waiters, on success,
/// error, and panic paths alike.
struct SwitchGuard<'a> {
    runtime: &'a Runtime,
    model: String,
}

impl Drop for SwitchGuard<'_> {
    fn drop(&mut self) {
        let mut lifecycle = self.runtime.lifecycle.lock_recover();
        lifecycle.switching.remove(&self.model);
        lifecycle.switch_waiting.remove(&self.model);
        self.runtime.lifecycle_changed.notify_all();
    }
}

/// One mission as the runtime sees it, for `GET /runtime`.
#[derive(Debug, Clone)]
pub struct MissionInfo {
    pub name: String,
    pub model: String,
    pub role: String,
    /// "loaded", "queued" is not tracked per mission, so this
    /// is "loaded" or "not_loaded"; the queue depth rides
    /// beside it in the runtime response.
    pub state: &'static str,
    pub can_delegate_to: Vec<String>,
    pub priority: String,
}

/// The server's shared state.
pub struct Runtime {
    pub config: FalconConfig,
    pub hardware: HardwareProfile,
    pool: std::sync::Arc<ModelPool>,
    scheduler: Mutex<Scheduler>,
    registry: Mutex<ModelRegistry>,
    loaded: Mutex<BTreeMap<String, LoadedModel>>,
    /// Most recently loaded name, for the single-model
    /// `loaded_model` view older callers still use.
    last_loaded: Mutex<Option<String>>,
    lifecycle: Mutex<Lifecycle>,
    lifecycle_changed: Condvar,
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
        let pool_cores = hardware
            .cpu
            .physical_cores
            .unwrap_or(hardware.cpu.logical_cores)
            .max(1) as u32;
        Ok(Self {
            config,
            hardware,
            pool: {
                let pool = ModelPool::new(backends);
                // O5: different resident models may generate in
                // parallel, capped by admission slots and the
                // physical core budget. Same-model work still
                // serialises on the pool entry gate.
                pool.set_concurrency(falcon_inference::PoolConcurrency {
                    max_parallel_generations: 4,
                    thread_budget: Some(pool_cores),
                });
                std::sync::Arc::new(pool)
            },
            scheduler: Mutex::new(scheduler),
            registry: Mutex::new(registry),
            loaded: Mutex::new(BTreeMap::new()),
            last_loaded: Mutex::new(None),
            lifecycle: Mutex::new(Lifecycle::default()),
            lifecycle_changed: Condvar::new(),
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

    /// Any valid credential (admin token or a live key of
    /// either scope), for the info endpoints off loopback.
    pub fn is_authenticated(&self, presented: &str) -> bool {
        crate::apikeys::authenticate(&self.admin_token, presented).is_some()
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
    /// up. Loaded models report `loaded`, the rest `registered`.
    pub fn list_models(&self) -> Vec<(String, &'static str)> {
        let loaded: HashSet<String> = self.loaded.lock_recover().keys().cloned().collect();
        let mut registry = self.registry.lock_recover();
        let _ = registry.discover(&self.config.model_dir);
        registry
            .names()
            .into_iter()
            .map(|name| {
                let state = if loaded.contains(&name) {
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
        let mut registry = self.registry.lock_recover();
        if registry.get(name).is_none() {
            let _ = registry.discover(&self.config.model_dir);
        }
        registry.get(name).map(|m| m.path.clone())
    }

    /// The most recently loaded model, if any. Kept for the
    /// single-model views; multi-model callers use
    /// `loaded_models` or `loaded_named`.
    pub fn loaded_model(&self) -> Option<LoadedModel> {
        let loaded = self.loaded.lock_recover();
        if let Some(name) = self.last_loaded.lock_recover().as_ref() {
            if let Some(model) = loaded.get(name) {
                return Some(model.clone());
            }
        }
        loaded.values().next().cloned()
    }

    /// Every loaded model, by name.
    pub fn loaded_models(&self) -> Vec<LoadedModel> {
        self.loaded.lock_recover().values().cloned().collect()
    }

    pub fn loaded_names(&self) -> Vec<String> {
        self.loaded.lock_recover().keys().cloned().collect()
    }

    /// The loaded model under one name, if it is loaded.
    pub fn loaded_named(&self, name: &str) -> Option<LoadedModel> {
        self.loaded.lock_recover().get(name).cloned()
    }

    pub fn scheduler_status(&self) -> SchedulerStatus {
        self.scheduler.lock_recover().status()
    }

    pub fn memory_reserved_bytes(&self) -> u64 {
        self.scheduler.lock_recover().reserved_ram()
    }

    /// Configured missions with role and loaded state, for
    /// `GET /runtime`. The model named is the registry name
    /// the mission resolves to.
    pub fn mission_infos(&self) -> Vec<MissionInfo> {
        self.config
            .missions
            .iter()
            .map(|(name, mission)| {
                let (model, _) = self.mission_model(mission);
                let state = if self.loaded_named(&model).is_some() {
                    "loaded"
                } else {
                    "not_loaded"
                };
                MissionInfo {
                    name: name.clone(),
                    model,
                    role: mission.role.as_str().to_string(),
                    state,
                    can_delegate_to: mission.can_delegate_to.clone(),
                    priority: mission.priority.as_str().to_string(),
                }
            })
            .collect()
    }

    /// Resolve a mission's model to a registry name and, when
    /// the config named a file path that exists, that path.
    /// A registered name resolves through the registry at
    /// load time, as before.
    pub fn mission_model(
        &self,
        mission: &falcon_core::config::MissionConfig,
    ) -> (String, Option<PathBuf>) {
        let path = PathBuf::from(&mission.model);
        if path.is_file() {
            let name = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| mission.model.clone());
            (name, Some(path))
        } else {
            (mission.model.clone(), None)
        }
    }

    /// Start a switch of one model (load, unload, eviction).
    /// Blocking work: call from `spawn_blocking`. Waits for a
    /// switch of the same model, then for its admitted work
    /// to complete, refusing new admissions for it meanwhile
    /// so the pins can drain. Other models are untouched.
    fn begin_switch(&self, model: &str) -> SwitchGuard<'_> {
        let mut lifecycle = self.lifecycle.lock_recover();
        while lifecycle.switching.contains(model) || lifecycle.switch_waiting.contains(model) {
            lifecycle = self.lifecycle_changed.wait(lifecycle).unwrap();
        }
        lifecycle.switch_waiting.insert(model.to_string());
        while lifecycle.pins.values().any(|pinned| pinned == model) {
            lifecycle = self.lifecycle_changed.wait(lifecycle).unwrap();
        }
        lifecycle.switch_waiting.remove(model);
        lifecycle.switching.insert(model.to_string());
        SwitchGuard {
            runtime: self,
            model: model.to_string(),
        }
    }

    /// Non-blocking switch for eviction candidates: `None`
    /// when the model is switching or has admitted work, so
    /// an eviction never deadlocks against another load.
    fn try_begin_switch(&self, model: &str) -> Option<SwitchGuard<'_>> {
        let mut lifecycle = self.lifecycle.lock_recover();
        if lifecycle.switching.contains(model)
            || lifecycle.switch_waiting.contains(model)
            || lifecycle.pins.values().any(|pinned| pinned == model)
        {
            return None;
        }
        lifecycle.switching.insert(model.to_string());
        Some(SwitchGuard {
            runtime: self,
            model: model.to_string(),
        })
    }

    /// Load a model by registry name. Blocking: call from
    /// `spawn_blocking`. Other loaded models stay loaded; if
    /// the budget cannot hold this one beside them, idle
    /// models are evicted (swap) and the load retries once,
    /// which is the floor-tier behaviour. A request without a
    /// layer count uses `[gpu] default_layers`.
    pub fn load_model(
        &self,
        name: &str,
        context_tokens: u32,
        gpu_layers: Option<u32>,
    ) -> Result<BackendId> {
        self.load_model_with_options(name, context_tokens, gpu_layers, LoadOptions::default())
    }

    /// `load_model` with requested load options (cache
    /// types, flash attention default). See `LoadOptions`
    /// for what is applied and what is only stored.
    pub fn load_model_with_options(
        &self,
        name: &str,
        context_tokens: u32,
        gpu_layers: Option<u32>,
        load_options: LoadOptions,
    ) -> Result<BackendId> {
        let path = self
            .resolve_model(name)
            .ok_or_else(|| FalconError::Internal(format!("unknown model '{name}'")))?;
        self.load_at_with_options(name, &path, context_tokens, gpu_layers, load_options)
    }

    /// Load a model file under a name. The mission path uses
    /// this when the config names a path outside the model
    /// directory.
    pub fn load_at(
        &self,
        name: &str,
        path: &std::path::Path,
        context_tokens: u32,
        gpu_layers: Option<u32>,
    ) -> Result<BackendId> {
        self.load_at_with_options(
            name,
            path,
            context_tokens,
            gpu_layers,
            LoadOptions::default(),
        )
    }

    /// `load_at` with requested load options. The options
    /// are validated before any switch starts, so a bad
    /// cache type never disturbs a loaded model.
    pub fn load_at_with_options(
        &self,
        name: &str,
        path: &std::path::Path,
        context_tokens: u32,
        gpu_layers: Option<u32>,
        load_options: LoadOptions,
    ) -> Result<BackendId> {
        let load_options = load_options.validated()?;
        let _switch = self.begin_switch(name);
        let gpu_layers = gpu_layers.or(self.config.gpu.default_layers);
        let old = self.loaded_named(name);
        if let Some(old) = &old {
            if old.same_entry(path, context_tokens, gpu_layers, &load_options)
                && self.pool_holds(name, path)
            {
                // Already loaded as asked: restore the
                // scheduler reservation if it was lost.
                if old.shared_with.is_none() {
                    let inputs = estimate_inputs(
                        &old.path,
                        old.context_tokens,
                        old.gpu_layers,
                        &self.hardware,
                    );
                    let _ = self.scheduler.lock_recover().note_loaded(name, &inputs);
                }
                *self.last_loaded.lock_recover() = Some(name.to_string());
                return Ok(old.backend.clone());
            }
        }
        // An alias of an entry already resident needs no new
        // reservation and no backend load.
        let owner = self.loaded_models().into_iter().find(|m| {
            m.name != name && m.same_entry(path, context_tokens, gpu_layers, &load_options)
        });
        let inputs = estimate_inputs(path, context_tokens, gpu_layers, &self.hardware);
        // Aliases sharing the old entry keep it resident when
        // this name moves to a new model, so the new entry
        // must fit beside the old one. The reservation is
        // then taken under a scratch name and settled after
        // the load, instead of dropping the old reservation
        // first and under-counting.
        let aliases: Vec<LoadedModel> = match &old {
            Some(old) if old.shared_with.is_none() => self
                .loaded_models()
                .into_iter()
                .filter(|m| {
                    m.name != name
                        && m.same_entry(
                            &old.path,
                            old.context_tokens,
                            old.gpu_layers,
                            &old.load_options,
                        )
                })
                .collect(),
            _ => Vec::new(),
        };
        let reservation_name = if aliases.is_empty() {
            name.to_string()
        } else {
            format!("{name}#loading-{}", self.next_id("load"))
        };
        if owner.is_none() {
            // Reserve before the backend sees the model. With
            // no aliases, the old reservation under this name
            // is cleared first and restored on failure, so a
            // failed switch is truthful.
            let had_old_reservation = old
                .as_ref()
                .map(|o| o.shared_with.is_none())
                .unwrap_or(false)
                && aliases.is_empty();
            if had_old_reservation {
                self.scheduler.lock_recover().note_unloaded(name);
            }
            let reserved = self
                .scheduler
                .lock()
                .unwrap()
                .note_loaded(&reservation_name, &inputs);
            if let Err(e) = reserved {
                // Swap: evict idle models and retry once.
                let needed = falcon_memory::estimate(&inputs).ram_bytes;
                self.evict_idle_for(needed, name);
                let retry = self
                    .scheduler
                    .lock()
                    .unwrap()
                    .note_loaded(&reservation_name, &inputs);
                if let Err(retry_err) = retry {
                    if had_old_reservation {
                        if let Some(old) = &old {
                            let old_inputs = estimate_inputs(
                                &old.path,
                                old.context_tokens,
                                old.gpu_layers,
                                &self.hardware,
                            );
                            let _ = self
                                .scheduler
                                .lock()
                                .unwrap()
                                .note_loaded(name, &old_inputs);
                        }
                    }
                    let _ = e;
                    return Err(retry_err);
                }
            }
        }
        let spec = ModelSpec {
            path: path.to_path_buf(),
            format: ModelFormat::Gguf,
            context_tokens,
            gpu_layers,
        };
        let load_started = Instant::now();
        let backend = {
            let pool = self.pool.clone();
            pool.load(name, &spec, &self.hardware)
        };
        let backend = match backend {
            Ok(backend) => {
                self.record_load(load_started.elapsed());
                self.record_selection(&backend, name);
                backend
            }
            Err(e) => {
                self.record_load_error();
                if owner.is_none() {
                    self.scheduler
                        .lock()
                        .unwrap()
                        .note_unloaded(&reservation_name);
                    // Restore the old reservation: the pool
                    // kept the old entry on a failed switch.
                    // With aliases it was never dropped.
                    if let Some(old) = &old {
                        if old.shared_with.is_none()
                            && aliases.is_empty()
                            && self.pool_holds(name, &old.path)
                        {
                            let old_inputs = estimate_inputs(
                                &old.path,
                                old.context_tokens,
                                old.gpu_layers,
                                &self.hardware,
                            );
                            let _ = self
                                .scheduler
                                .lock()
                                .unwrap()
                                .note_loaded(name, &old_inputs);
                        }
                    }
                }
                return Err(e);
            }
        };
        let load_ms = self
            .pool
            .load_ms_of(name)
            .unwrap_or_else(|| load_started.elapsed().as_millis() as u64);
        if !aliases.is_empty() {
            // Settle reservations: drop the scratch and the
            // old entry's, then note the alias as owner of
            // the old entry and this name for the new one.
            // The amounts are the ones already held, so both
            // re-notes fit.
            let alias = &aliases[0];
            let alias_inputs = estimate_inputs(
                &alias.path,
                alias.context_tokens,
                alias.gpu_layers,
                &self.hardware,
            );
            let mut scheduler = self.scheduler.lock_recover();
            scheduler.note_unloaded(&reservation_name);
            scheduler.note_unloaded(name);
            let _ = scheduler.note_loaded(&alias.name, &alias_inputs);
            if owner.is_none() {
                let _ = scheduler.note_loaded(name, &inputs);
            }
            drop(scheduler);
            let mut loaded = self.loaded.lock_recover();
            for model in loaded.values_mut() {
                if model.name == alias.name {
                    model.shared_with = None;
                } else if model.shared_with.as_deref() == Some(name)
                    && aliases.iter().any(|a| a.name == model.name)
                {
                    model.shared_with = Some(alias.name.clone());
                }
            }
        }
        self.loaded.lock_recover().insert(
            name.to_string(),
            LoadedModel {
                name: name.to_string(),
                path: path.to_path_buf(),
                backend: backend.clone(),
                context_tokens,
                gpu_layers,
                load_options,
                load_ms,
                loaded_at: Instant::now(),
                shared_with: owner.map(|o| o.scheduler_name().to_string()),
            },
        );
        *self.last_loaded.lock_recover() = Some(name.to_string());
        Ok(backend)
    }

    fn pool_holds(&self, name: &str, path: &std::path::Path) -> bool {
        let pool = self.pool.clone();
        pool.path_of(name).as_deref().map(canonical) == Some(canonical(path))
    }

    /// Evict idle loaded models until `needed` more bytes
    /// fit, skipping `keep` and anything running, pinned or
    /// switching. Used by the swap path in `load_at`.
    fn evict_idle_for(&self, needed: u64, keep: &str) {
        let candidates = self.scheduler.lock_recover().eviction_for(needed);
        for candidate in candidates {
            if candidate == keep {
                continue;
            }
            self.evict_entry(&candidate);
        }
    }

    /// Evict one scheduler entry: every name sharing it
    /// unloads, so the weights actually leave. Returns false
    /// when the entry is busy and was left alone.
    fn evict_entry(&self, scheduler_name: &str) -> bool {
        let Some(entry) = self.loaded_named(scheduler_name) else {
            self.scheduler.lock_recover().note_unloaded(scheduler_name);
            return true;
        };
        let names: Vec<String> = self
            .loaded_models()
            .into_iter()
            .filter(|m| {
                m.same_entry(
                    &entry.path,
                    entry.context_tokens,
                    entry.gpu_layers,
                    &entry.load_options,
                )
            })
            .map(|m| m.name)
            .collect();
        // Take every name's switch without blocking; if any
        // is busy, leave the whole entry resident.
        let mut guards = Vec::new();
        for name in &names {
            match self.try_begin_switch(name) {
                Some(guard) => guards.push(guard),
                None => return false,
            }
        }
        {
            let pool = self.pool.clone();
            for name in &names {
                let _ = pool.unload(name);
            }
        }
        let mut loaded = self.loaded.lock_recover();
        for name in &names {
            loaded.remove(name);
        }
        drop(loaded);
        self.scheduler.lock_recover().note_unloaded(scheduler_name);
        true
    }

    /// Unload one model by name. Blocking: call from
    /// `spawn_blocking`. Aliases sharing the entry stay
    /// loaded and take over the reservation. The record is
    /// cleared even when the backend unload errors.
    pub fn unload_model(&self, name: &str) -> Result<()> {
        let _switch = self.begin_switch(name);
        let Some(current) = self.loaded_named(name) else {
            if self.resolve_model(name).is_none() {
                return Err(FalconError::Internal(format!("unknown model '{name}'")));
            }
            return Err(FalconError::Internal(format!(
                "model '{name}' is not loaded"
            )));
        };
        let result = {
            let pool = self.pool.clone();
            pool.unload(name)
        };
        self.loaded.lock_recover().remove(name);
        if current.shared_with.is_none() {
            // Hand the reservation to a surviving alias, or
            // release it when the entry is gone.
            let alias = self.loaded_models().into_iter().find(|m| {
                m.same_entry(
                    &current.path,
                    current.context_tokens,
                    current.gpu_layers,
                    &current.load_options,
                )
            });
            match alias {
                Some(alias) => {
                    let inputs = estimate_inputs(
                        &alias.path,
                        alias.context_tokens,
                        alias.gpu_layers,
                        &self.hardware,
                    );
                    let mut scheduler = self.scheduler.lock_recover();
                    scheduler.note_unloaded(name);
                    let _ = scheduler.note_loaded(&alias.name, &inputs);
                    drop(scheduler);
                    let mut loaded = self.loaded.lock_recover();
                    for model in loaded.values_mut() {
                        if model.name == alias.name {
                            model.shared_with = None;
                        } else if model.shared_with.as_deref() == Some(name) {
                            model.shared_with = Some(alias.name.clone());
                        }
                    }
                }
                None => {
                    self.scheduler.lock_recover().note_unloaded(name);
                }
            }
        }
        result
    }

    /// Admit a generation or embedding workload. Expired
    /// leases are reaped first. The workload's model must be
    /// loaded and not switching; an admitted workload pins
    /// its model until `complete_lease`. A workload for an
    /// alias runs under the entry owner's scheduler name, so
    /// one entry never runs two generations at once and its
    /// reservation is credited once.
    ///
    /// Returns the workload id and the scheduler's decision.
    pub fn admit_workload(
        &self,
        workload: falcon_scheduler::Workload,
    ) -> (falcon_scheduler::WorkloadId, falcon_scheduler::Admission) {
        self.admit_inner(workload, false)
    }

    /// Submit a workload for queued admission: it stays in
    /// the scheduler queue until `try_admit_queued` admits
    /// it, instead of being refused when the model is busy.
    /// Mission work uses this; plain API work keeps the
    /// immediate answer. A model that is not loaded at all
    /// is still refused at once, with the reason recorded.
    pub fn submit_queued(
        &self,
        workload: falcon_scheduler::Workload,
    ) -> (falcon_scheduler::WorkloadId, falcon_scheduler::Admission) {
        self.admit_inner(workload, true)
    }

    fn admit_inner(
        &self,
        mut workload: falcon_scheduler::Workload,
        queued: bool,
    ) -> (falcon_scheduler::WorkloadId, falcon_scheduler::Admission) {
        let requested = workload.model.clone();
        let mut lifecycle = self.lifecycle.lock_recover();
        let (id, decision) = {
            let mut scheduler = self.scheduler.lock_recover();
            let reaped = scheduler.reap_expired(std::time::Instant::now());
            let mut unpinned = false;
            for reaped_id in reaped {
                unpinned |= lifecycle.pins.remove(&reaped_id).is_some();
            }
            if unpinned {
                self.lifecycle_changed.notify_all();
            }
            for refused_id in lifecycle.refused.keys() {
                scheduler.cancel(*refused_id);
            }
            let loaded = self.loaded_named(&requested);
            let refusal = match &loaded {
                None => {
                    let names = self.loaded_names();
                    Some(if names.is_empty() {
                        "no model is loaded; load one first with POST /models/load".to_string()
                    } else {
                        format!(
                            "model '{requested}' is not loaded; loaded models: {}",
                            names.join(", ")
                        )
                    })
                }
                Some(model)
                    if lifecycle.switching.contains(&requested)
                        || lifecycle.switch_waiting.contains(&requested)
                        || lifecycle.switching.contains(model.scheduler_name())
                        || lifecycle.switch_waiting.contains(model.scheduler_name()) =>
                {
                    Some(
                        "model is busy: a model switch is in progress; retry the request"
                            .to_string(),
                    )
                }
                Some(_) => None,
            };
            match refusal {
                Some(reason) => {
                    let id = scheduler.submit(workload);
                    lifecycle.refused.insert(id, Some(reason));
                    (id, falcon_scheduler::Admission::None)
                }
                None => {
                    let model = loaded.unwrap();
                    workload.model = model.scheduler_name().to_string();
                    let (id, decision) = if queued {
                        let id = scheduler.submit(workload);
                        let decision = scheduler.admit_specific(id);
                        (id, decision)
                    } else {
                        scheduler.submit_and_admit(workload)
                    };
                    match &decision {
                        falcon_scheduler::Admission::Admitted(lease) => {
                            debug_assert_eq!(lease.workload_id, id);
                            lifecycle
                                .pins
                                .insert(id, model.scheduler_name().to_string());
                        }
                        falcon_scheduler::Admission::Evict(_) => {
                            // The caller evicts and retries with
                            // a fresh workload, as before. A
                            // queued workload stays queued for
                            // its retry through try_admit_queued
                            // after the eviction.
                            if !queued {
                                lifecycle.refused.insert(id, None);
                            }
                        }
                        falcon_scheduler::Admission::None => {
                            if !queued {
                                lifecycle.refused.insert(id, None);
                            }
                        }
                    }
                    (id, decision)
                }
            }
        };
        (id, decision)
    }

    /// Try again to admit a queued workload. `None` means it
    /// is still waiting (model busy) or failed; check
    /// `workload_error`. Pins the model on admission, like
    /// `admit_workload`.
    pub fn try_admit_queued(
        &self,
        id: falcon_scheduler::WorkloadId,
    ) -> falcon_scheduler::Admission {
        let mut lifecycle = self.lifecycle.lock_recover();
        let mut scheduler = self.scheduler.lock_recover();
        let reaped = scheduler.reap_expired(std::time::Instant::now());
        let mut unpinned = false;
        for reaped_id in reaped {
            unpinned |= lifecycle.pins.remove(&reaped_id).is_some();
        }
        if unpinned {
            self.lifecycle_changed.notify_all();
        }
        let model = scheduler.workload(id).map(|w| w.model.clone());
        let decision = scheduler.admit_specific(id);
        if let falcon_scheduler::Admission::Admitted(lease) = &decision {
            debug_assert_eq!(lease.workload_id, id);
            if let Some(model) = model {
                lifecycle.pins.insert(id, model);
            }
        }
        decision
    }

    /// Reap leases past their deadline now, releasing their
    /// reservations and model pins.
    pub fn reap_expired_leases(&self) -> Vec<falcon_scheduler::WorkloadId> {
        let reaped = self
            .scheduler
            .lock()
            .unwrap()
            .reap_expired(std::time::Instant::now());
        if !reaped.is_empty() {
            let mut lifecycle = self.lifecycle.lock_recover();
            for id in &reaped {
                lifecycle.pins.remove(id);
            }
            self.lifecycle_changed.notify_all();
        }
        reaped
    }

    /// Cancel every running workload's token, so in-flight
    /// generations stop at the next token check. Used on
    /// server shutdown. Leases are still returned by the
    /// generation tasks through `complete_lease`.
    pub fn cancel_running_workloads(&self) -> Vec<falcon_scheduler::WorkloadId> {
        self.scheduler.lock_recover().cancel_all_running()
    }

    /// The reason a workload was not admitted, when there is
    /// a specific one. `None` means it is still queued.
    pub fn workload_error(&self, id: falcon_scheduler::WorkloadId) -> Option<String> {
        if let Some(Some(reason)) = self.lifecycle.lock_recover().refused.get(&id) {
            return Some(reason.clone());
        }
        self.scheduler
            .lock()
            .unwrap()
            .workload(id)
            .and_then(|w| w.last_error.clone())
    }

    /// Cancel a workload that will not run.
    pub fn cancel_workload(&self, id: falcon_scheduler::WorkloadId) {
        self.scheduler.lock_recover().cancel(id);
        self.lifecycle.lock_recover().refused.remove(&id);
    }

    /// Evict the named loaded models so a waiting workload
    /// can be admitted. Blocking: call from
    /// `spawn_blocking`. Names are scheduler names; every
    /// alias sharing the entry unloads with it. A busy entry
    /// is left resident.
    pub fn evict_models(&self, names: &[String]) {
        for name in names {
            self.evict_entry(name);
        }
    }

    /// The models the scheduler would evict to free `bytes`,
    /// in eviction order. Never includes a Running model.
    pub fn eviction_for(&self, bytes: u64) -> Vec<String> {
        self.scheduler.lock_recover().eviction_for(bytes)
    }

    /// Return a lease and drop its model pin.
    pub fn complete_lease(
        &self,
        lease: falcon_scheduler::Lease,
        outcome: falcon_scheduler::WorkloadOutcome,
    ) {
        self.scheduler.lock_recover().complete(lease.id, outcome);
        let mut lifecycle = self.lifecycle.lock_recover();
        if lifecycle.pins.remove(&lease.workload_id).is_some() {
            self.lifecycle_changed.notify_all();
        }
    }

    /// The workload's cancellation token.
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

    /// The shared pool. It synchronises internally (O5), so
    /// callers clone the Arc and never hold a lock across a
    /// generation drain. The caller holds an admitted lease;
    /// the pin keeps the model from switching until
    /// `complete_lease`.
    pub fn pool(&self) -> std::sync::Arc<ModelPool> {
        self.pool.clone()
    }

    /// Scheduler names with admitted work pinned right now.
    pub fn pinned_models(&self) -> std::collections::HashSet<String> {
        self.lifecycle
            .lock()
            .unwrap()
            .pins
            .values()
            .cloned()
            .collect()
    }

    /// The scheduler, for status reads. Short-lived locks only.
    pub fn scheduler(&self) -> std::sync::MutexGuard<'_, Scheduler> {
        self.scheduler.lock_recover()
    }
}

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
        cache_type_k: None,
        cache_type_v: None,
        compute_budget_bytes: None,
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
/// The bytes come from `falcon_core::paths::os_random_bytes`
/// (`/dev/urandom` on Unix, `BCryptGenRandom` on Windows),
/// so token generation works on every OS and never falls
/// back to a predictable source.
fn generate_token() -> Result<String> {
    let bytes = falcon_core::paths::os_random_bytes(24)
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
        test_runtime_with(Box::new(MockBackend::cpu()))
    }

    fn test_runtime_with(backend: Box<dyn falcon_backends::InferenceBackend>) -> Runtime {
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
        registry.register(backend).unwrap();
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
        // reserves the difference: one more KV cache and one
        // more backend overhead. The weights are not counted
        // twice, and neither is the compute buffer: the
        // estimator already prices it at the backend
        // micro-batch cap for the loaded context, so the
        // doubled embedding inputs price the same buffer.
        let net = embed.ram_bytes - loaded.ram_bytes;
        let kv = 4096 * falcon_memory::DEFAULT_KV_BYTES_PER_TOKEN;
        assert_eq!(net, kv + falcon_memory::DEFAULT_BACKEND_OVERHEAD_BYTES);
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

    /// Gate that holds one model load open until the test
    /// releases it, so a switch can be observed mid-flight.
    #[derive(Default)]
    struct LoadGate {
        state: Mutex<(bool, bool)>, // entered, released
        changed: Condvar,
    }

    impl LoadGate {
        fn enter_and_wait(&self) {
            let mut state = self.state.lock_recover();
            state.0 = true;
            self.changed.notify_all();
            while !state.1 {
                state = self.changed.wait(state).unwrap();
            }
        }

        fn wait_entered(&self) {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut state = self.state.lock_recover();
            while !state.0 {
                let (next, _) = self
                    .changed
                    .wait_timeout(state, Duration::from_millis(50))
                    .unwrap();
                state = next;
                assert!(Instant::now() < deadline, "gated load never started");
            }
        }

        fn release(&self) {
            self.state.lock_recover().1 = true;
            self.changed.notify_all();
        }
    }

    /// Backend whose output names the model it ran on: the
    /// generation text is the model file stem and the first
    /// embedding value is the stem length. Loading `bad`
    /// always fails; loading `beta` waits on the gate when one
    /// is set. Several handles can be loaded at once, like the
    /// real backend.
    struct NamedBackend {
        loaded: HashMap<falcon_backends::ModelHandle, String>,
        next_handle: u64,
        gate: Option<std::sync::Arc<LoadGate>>,
    }

    impl NamedBackend {
        fn new(gate: Option<std::sync::Arc<LoadGate>>) -> Self {
            Self {
                loaded: HashMap::new(),
                next_handle: 1,
                gate,
            }
        }

        fn stem(&self, handle: falcon_backends::ModelHandle) -> Result<String> {
            self.loaded
                .get(&handle)
                .cloned()
                .ok_or_else(|| FalconError::Internal(format!("unknown model handle {}", handle.0)))
        }
    }

    impl falcon_backends::InferenceBackend for NamedBackend {
        fn id(&self) -> BackendId {
            BackendId::new("cpu")
        }

        fn kind(&self) -> falcon_backends::BackendKind {
            falcon_backends::BackendKind::Cpu
        }

        fn capabilities(&self) -> falcon_backends::BackendCapabilities {
            falcon_backends::BackendCapabilities {
                formats: vec![ModelFormat::Gguf],
                max_context_tokens: Some(8192),
                streaming: true,
                cancellation: true,
                gpu_offload: false,
                max_concurrent_generations: 1,
            }
        }

        fn health(&self) -> falcon_backends::BackendHealth {
            falcon_backends::BackendHealth::Healthy
        }

        fn load_model(&mut self, spec: &ModelSpec) -> Result<falcon_backends::ModelHandle> {
            let stem = spec
                .path
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            if stem == "bad" {
                return Err(FalconError::Internal("cannot load bad".to_string()));
            }
            if !spec.path.exists() {
                return Err(FalconError::Internal("model file not found".to_string()));
            }
            if stem == "beta" {
                if let Some(gate) = &self.gate {
                    gate.enter_and_wait();
                }
            }
            let handle = falcon_backends::ModelHandle(self.next_handle);
            self.next_handle += 1;
            self.loaded.insert(handle, stem);
            Ok(handle)
        }

        fn unload_model(&mut self, handle: falcon_backends::ModelHandle) -> Result<()> {
            self.loaded
                .remove(&handle)
                .map(|_| ())
                .ok_or_else(|| FalconError::Internal(format!("unknown model handle {}", handle.0)))
        }

        fn generate(
            &mut self,
            handle: falcon_backends::ModelHandle,
            _req: &falcon_backends::GenerationRequest,
        ) -> Result<falcon_backends::GenerationStream> {
            let stem = self.stem(handle)?;
            let (tx, rx) = std::sync::mpsc::channel();
            let _ = tx.send(falcon_backends::GenerationEvent::Token(stem));
            let _ = tx.send(falcon_backends::GenerationEvent::Finished {
                tokens_generated: 1,
                reason: falcon_backends::FinishReason::Stop,
            });
            Ok(falcon_backends::GenerationStream::new(rx))
        }

        fn embed(
            &mut self,
            handle: falcon_backends::ModelHandle,
            texts: &[String],
        ) -> Result<falcon_backends::EmbeddingResult> {
            let stem = self.stem(handle)?;
            Ok(falcon_backends::EmbeddingResult {
                vectors: texts.iter().map(|_| vec![stem.len() as f32, 0.0]).collect(),
                prompt_tokens: texts.len() as u32,
            })
        }

        fn apply_chat_template(
            &mut self,
            handle: falcon_backends::ModelHandle,
            messages: &[falcon_backends::ChatMessage],
        ) -> Result<String> {
            self.stem(handle)?;
            Ok(messages
                .iter()
                .map(|m| m.content.clone())
                .collect::<Vec<_>>()
                .join("\n"))
        }

        fn tokenize(
            &mut self,
            handle: falcon_backends::ModelHandle,
            text: &str,
        ) -> Result<Vec<falcon_backends::Token>> {
            self.stem(handle)?;
            Ok(text
                .split_whitespace()
                .enumerate()
                .map(|(i, word)| falcon_backends::Token::new(i as i32, word))
                .collect())
        }

        fn memory_usage(&self) -> falcon_backends::BackendMemoryReport {
            falcon_backends::BackendMemoryReport {
                used_bytes: 0,
                available_bytes: None,
            }
        }

        fn shutdown(&mut self) -> Result<()> {
            self.loaded.clear();
            Ok(())
        }
    }

    fn admit(
        runtime: &Runtime,
        model: &str,
    ) -> (falcon_scheduler::WorkloadId, falcon_scheduler::Admission) {
        use falcon_scheduler::{Priority, Workload};

        let path = runtime.config.model_dir.join(format!("{model}.gguf"));
        let inputs = estimate_inputs(&path, 2048, None, &runtime.hardware);
        runtime.admit_workload(Workload::new(
            model,
            BackendId::new("cpu"),
            Priority::Normal,
            inputs,
        ))
    }

    fn admitted_lease(
        runtime: &Runtime,
        model: &str,
    ) -> (falcon_scheduler::WorkloadId, falcon_scheduler::Lease) {
        let (id, decision) = admit(runtime, model);
        match decision {
            falcon_scheduler::Admission::Admitted(lease) => (id, lease),
            other => panic!("expected Admitted for {model}, got {other:?}"),
        }
    }

    fn generate_text(runtime: &Runtime, model: &str) -> String {
        let pool = runtime.pool();
        pool.generate(
            model,
            &falcon_backends::GenerationRequest {
                prompt: "hi".to_string(),
                max_tokens: 4,
                ..Default::default()
            },
        )
        .unwrap()
        .text
    }

    #[test]
    fn failed_load_keeps_resident_models_and_leaks_no_reservation() {
        let runtime = test_runtime_with(Box::new(NamedBackend::new(None)));
        let dir = runtime.config.model_dir.clone();
        model_file(&dir, "alpha");
        model_file(&dir, "bad");
        model_file(&dir, "beta");
        runtime.load_model("alpha", 2048, None).unwrap();
        let reserved_before = runtime.memory_reserved_bytes();
        assert!(reserved_before > 0);
        assert_eq!(runtime.scheduler_status().models_loaded, 1);

        let err = runtime.load_model("bad", 2048, None).unwrap_err();
        assert!(err.to_string().contains("cannot load bad"), "{err}");
        // Alpha is untouched and the failed reservation is gone.
        assert_eq!(runtime.loaded_names(), vec!["alpha"]);
        assert_eq!(runtime.scheduler_status().models_loaded, 1);
        assert_eq!(runtime.memory_reserved_bytes(), reserved_before);
        assert_eq!(generate_text(&runtime, "alpha"), "alpha");

        // A second model loads beside the first, not instead
        // of it. Both generate by name.
        runtime.load_model("beta", 2048, None).unwrap();
        assert_eq!(runtime.loaded_names(), vec!["alpha", "beta"]);
        assert_eq!(runtime.scheduler_status().models_loaded, 2);
        assert_eq!(generate_text(&runtime, "alpha"), "alpha");
        assert_eq!(generate_text(&runtime, "beta"), "beta");
        // Unloading one leaves the other and its reservation.
        runtime.unload_model("beta").unwrap();
        assert_eq!(runtime.loaded_names(), vec!["alpha"]);
        assert_eq!(runtime.memory_reserved_bytes(), reserved_before);
        runtime.unload_model("alpha").unwrap();
        assert_eq!(runtime.memory_reserved_bytes(), 0);
    }

    #[test]
    fn failed_first_load_leaves_nothing_loaded_and_recovers() {
        let runtime = test_runtime_with(Box::new(NamedBackend::new(None)));
        let dir = runtime.config.model_dir.clone();
        model_file(&dir, "alpha");
        model_file(&dir, "bad");
        assert!(runtime.load_model("bad", 2048, None).is_err());
        assert!(runtime.loaded_model().is_none());
        assert_eq!(runtime.scheduler_status().models_loaded, 0);
        assert_eq!(runtime.memory_reserved_bytes(), 0);
        runtime.load_model("alpha", 2048, None).unwrap();
        assert_eq!(generate_text(&runtime, "alpha"), "alpha");
        runtime.unload_model("alpha").unwrap();
    }

    #[test]
    fn admission_refuses_a_model_that_is_not_loaded() {
        let runtime = test_runtime_with(Box::new(NamedBackend::new(None)));
        let dir = runtime.config.model_dir.clone();
        model_file(&dir, "alpha");
        model_file(&dir, "beta");
        runtime.load_model("alpha", 2048, None).unwrap();

        let (id, decision) = admit(&runtime, "beta");
        assert!(matches!(decision, falcon_scheduler::Admission::None));
        let reason = runtime.workload_error(id).unwrap();
        assert!(reason.contains("'beta' is not loaded"), "{reason}");
        assert!(reason.contains("alpha"), "{reason}");
        runtime.cancel_workload(id);

        let (_id, lease) = admitted_lease(&runtime, "alpha");
        assert_eq!(generate_text(&runtime, "alpha"), "alpha");
        runtime.complete_lease(lease, falcon_scheduler::WorkloadOutcome::Completed);

        runtime.unload_model("alpha").unwrap();
        let (id, decision) = admit(&runtime, "alpha");
        assert!(matches!(decision, falcon_scheduler::Admission::None));
        assert!(
            runtime
                .workload_error(id)
                .unwrap()
                .contains("no model is loaded")
        );
        runtime.cancel_workload(id);
    }

    #[test]
    fn same_file_two_names_share_one_reservation() {
        // Same weights, two roles: one pool entry, one
        // scheduler reservation, alias survives owner unload.
        let runtime = test_runtime_with(Box::new(NamedBackend::new(None)));
        let dir = runtime.config.model_dir.clone();
        let path = model_file(&dir, "alpha");
        runtime.load_at("chat", &path, 2048, None).unwrap();
        let reserved = runtime.memory_reserved_bytes();
        runtime.load_at("code", &path, 2048, None).unwrap();
        assert_eq!(runtime.loaded_names(), vec!["chat", "code"]);
        assert_eq!(runtime.scheduler_status().models_loaded, 1);
        assert_eq!(runtime.memory_reserved_bytes(), reserved);
        assert_eq!(
            runtime.loaded_named("code").unwrap().shared_with.as_deref(),
            Some("chat")
        );
        // Admission for the alias runs under the owner and
        // generates on the shared entry.
        let (_id, lease) = admitted_lease(&runtime, "code");
        assert_eq!(generate_text(&runtime, "code"), "alpha");
        runtime.complete_lease(lease, falcon_scheduler::WorkloadOutcome::Completed);
        // Owner unloads; the alias keeps the entry and takes
        // over the reservation.
        runtime.unload_model("chat").unwrap();
        assert_eq!(runtime.loaded_names(), vec!["code"]);
        assert_eq!(runtime.scheduler_status().models_loaded, 1);
        assert_eq!(runtime.memory_reserved_bytes(), reserved);
        assert_eq!(runtime.loaded_named("code").unwrap().shared_with, None);
        let (_id, lease) = admitted_lease(&runtime, "code");
        assert_eq!(generate_text(&runtime, "code"), "alpha");
        runtime.complete_lease(lease, falcon_scheduler::WorkloadOutcome::Completed);
        runtime.unload_model("code").unwrap();
        assert_eq!(runtime.memory_reserved_bytes(), 0);
    }

    #[test]
    fn queued_workload_waits_instead_of_refusing() {
        use falcon_scheduler::{Priority, Workload};

        let runtime = test_runtime_with(Box::new(NamedBackend::new(None)));
        let dir = runtime.config.model_dir.clone();
        let path = model_file(&dir, "alpha");
        runtime.load_model("alpha", 2048, None).unwrap();
        let (_id, lease) = admitted_lease(&runtime, "alpha");
        // Second workload for the busy model queues.
        let inputs = estimate_inputs(&path, 2048, None, &runtime.hardware);
        let (queued_id, decision) = runtime.submit_queued(Workload::new(
            "alpha",
            BackendId::new("cpu"),
            Priority::Normal,
            inputs,
        ));
        assert!(matches!(decision, falcon_scheduler::Admission::None));
        assert_eq!(runtime.scheduler_status().queued, 1);
        assert!(runtime.workload_error(queued_id).is_none());
        assert!(matches!(
            runtime.try_admit_queued(queued_id),
            falcon_scheduler::Admission::None
        ));
        // When the running lease returns, the queued work is
        // admitted with its own lease.
        runtime.complete_lease(lease, falcon_scheduler::WorkloadOutcome::Completed);
        let lease = match runtime.try_admit_queued(queued_id) {
            falcon_scheduler::Admission::Admitted(lease) => lease,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(generate_text(&runtime, "alpha"), "alpha");
        runtime.complete_lease(lease, falcon_scheduler::WorkloadOutcome::Completed);
        runtime.unload_model("alpha").unwrap();
    }

    #[test]
    fn load_swaps_out_idle_model_when_budget_is_tight() {
        // Cap the budget so one model fits and two do not:
        // loading the second evicts the idle first (swap),
        // which is the floor-tier flow.
        let dir = tempfile::tempdir().unwrap();
        let mut config = FalconConfig::default();
        config.model_dir = dir.path().to_path_buf();
        config.data_dir = dir.path().to_path_buf();
        config.memory.max_ram_bytes = Some(1700 * 1024 * 1024);
        let _ = Box::leak(Box::new(dir));
        let mut registry = BackendRegistry::new();
        registry
            .register(Box::new(NamedBackend::new(None)))
            .unwrap();
        let runtime = Runtime::with_backends(config, registry).unwrap();
        let dir = runtime.config.model_dir.clone();
        model_file(&dir, "alpha");
        model_file(&dir, "beta");
        runtime.load_model("alpha", 2048, None).unwrap();
        runtime.load_model("beta", 2048, None).unwrap();
        assert_eq!(runtime.loaded_names(), vec!["beta"]);
        assert_eq!(generate_text(&runtime, "beta"), "beta");
        runtime.unload_model("beta").unwrap();
    }

    #[test]
    fn loading_second_model_does_not_disturb_admitted_work() {
        // Per-model pins: beta loads beside alpha while alpha
        // work is admitted, and the admitted work still runs
        // on alpha. Unloading alpha itself waits for its pin.
        let gate = std::sync::Arc::new(LoadGate::default());
        let runtime = std::sync::Arc::new(test_runtime_with(Box::new(NamedBackend::new(Some(
            gate.clone(),
        )))));
        let dir = runtime.config.model_dir.clone();
        model_file(&dir, "alpha");
        model_file(&dir, "beta");
        runtime.load_model("alpha", 2048, None).unwrap();
        let (_id, lease) = admitted_lease(&runtime, "alpha");

        let load_runtime = runtime.clone();
        let load = std::thread::spawn(move || load_runtime.load_model("beta", 2048, None));
        gate.wait_entered();
        // Beta is mid-load and not yet resident; admission
        // for it refuses cleanly. Alpha stays loaded.
        let (id, decision) = admit(&runtime, "beta");
        assert!(matches!(decision, falcon_scheduler::Admission::None));
        runtime.cancel_workload(id);
        assert_eq!(runtime.loaded_names(), vec!["alpha"]);
        gate.release();
        load.join().unwrap().unwrap();
        assert_eq!(runtime.loaded_names(), vec!["alpha", "beta"]);

        // The work admitted before beta existed runs on alpha.
        assert_eq!(generate_text(&runtime, "alpha"), "alpha");

        // Unloading alpha waits for the pin to drain.
        let unload_runtime = runtime.clone();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let unload = std::thread::spawn(move || {
            let result = unload_runtime.unload_model("alpha");
            let _ = done_tx.send(result.map(|_| ()));
        });
        std::thread::sleep(Duration::from_millis(150));
        assert!(done_rx.try_recv().is_err(), "unload ran under a pin");
        runtime.complete_lease(lease, falcon_scheduler::WorkloadOutcome::Completed);
        done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("unload did not finish")
            .expect("unload alpha failed");
        unload.join().unwrap();
        assert_eq!(runtime.loaded_names(), vec!["beta"]);

        let (_id, lease) = admitted_lease(&runtime, "beta");
        assert_eq!(generate_text(&runtime, "beta"), "beta");
        let embedded = {
            let pool = runtime.pool();
            pool.embed("beta", &["hello".to_string()]).unwrap()
        };
        assert_eq!(embedded.vectors[0][0], 4.0, "embedding ran on beta");
        runtime.complete_lease(lease, falcon_scheduler::WorkloadOutcome::Completed);
        runtime.unload_model("beta").unwrap();
    }
}
