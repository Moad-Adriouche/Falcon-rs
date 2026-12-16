//! The model pool: several models loaded at once, by name.
//!
//! This replaces the single loaded slot the engine used to
//! hold. Each name maps to a loaded entry; two names pointing
//! at the same file with the same context, GPU layers and
//! backend share one entry with a refcount, so two roles on
//! one GGUF cost one copy of the weights. The entry (and its
//! memory reservation) is dropped when the last name unloads.
//!
//! The pool is internally synchronised and every method takes
//! `&self`, so callers can share one pool behind an `Arc` and
//! generate on different resident models at the same time.
//! Three locks, always taken in this order, never the reverse:
//!
//! 1. The state lock, held only to look names and entries up
//!    or to change the maps. Never held while waiting.
//! 2. One entry gate per loaded entry. A generation, an
//!    embedding or a tokenize holds its entry gate for the
//!    whole run, so work on one model (including two names
//!    sharing one entry) serialises, while work on different
//!    entries does not wait for it. Unloading an entry also
//!    takes its gate, so a handle is never unloaded under a
//!    running generation.
//! 3. One lock per backend, held only for the backend call
//!    itself. The backend trait takes `&mut self`, so calls
//!    into one backend serialise, but `generate` only starts
//!    the backend worker and hands back a stream: the lock is
//!    released before the stream is drained, which is what
//!    lets two generations on one backend overlap. Calls that
//!    run to completion inside the backend (`load_model`,
//!    `embed`, `tokenize`) hold the backend lock for their
//!    duration, so they delay starting other work on that
//!    backend, never work already running.
//!
//! On top of the entry gates sits admission: how many
//! generations may run at once, and optionally how many
//! inference threads they may use between them. The default
//! is one generation at a time, the behaviour the pool always
//! had. The budget planner in `orchestrator` decides when
//! parallel is allowed; the caller then raises the admission
//! here to match. The pool does not second-guess the planner,
//! and it does not read the backend capability
//! `max_concurrent_generations`: the llama.cpp adapter reports
//! 1 there, but it already runs each handle on its own worker
//! with a per-handle busy set, so different resident models
//! can generate at once once admission allows it. Same-model
//! concurrency is not attempted: one entry has one backend
//! context and one KV cache, so generations on it queue.
//!
//! The pool itself does not decide what fits in memory:
//! callers reserve through the scheduler (API) or attach a
//! memory manager here (CLI engine).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use falcon_backends::{
    BackendCapabilities, BackendHealth, BackendId, BackendKind, BackendMemoryReport,
    BackendRegistry, CancellationToken, ChatMessage, EmbeddingResult, GenerationEvent,
    GenerationRequest, GenerationStream, InferenceBackend, ModelHandle, ModelRequirements,
    ModelSpec, SelectionRequest, Token, WorkloadKind, default_registry, select,
};
use falcon_core::{FalconError, Result};
use falcon_hardware::HardwareProfile;
use falcon_memory::{EstimateInputs, MemoryManager, ReservationId};
use falcon_telemetry::GenerationTiming;

use crate::context::ContextWindow;
use crate::engine::{MAX_EMBED_INPUTS, MAX_EMBED_TOKENS_PER_TEXT, MAX_EMBED_TOKENS_TOTAL};
use crate::generation::GeneratedText;
use crate::request::{validate_chat_messages, validate_request};
use crate::streaming::drain_controlled;

/// Lock, recovering from poisoning. A thread that panicked
/// while holding one of these locks left plain bookkeeping
/// behind, not a half-written structure, so the pool keeps
/// working instead of failing every later call.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// How many generations the pool admits at once.
///
/// `max_parallel_generations` is a plain count cap.
/// `thread_budget`, when set, also caps the sum of the
/// `threads` each running generation asked for. A generation
/// that does not state its threads counts as the whole
/// budget, so it runs alone: unknown thread use does not
/// divide, the same rule the budget planner applies. A
/// generation asking for more threads than the budget also
/// runs alone instead of waiting forever. A thread budget
/// of 0 is treated as no budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolConcurrency {
    pub max_parallel_generations: usize,
    pub thread_budget: Option<u32>,
}

impl Default for PoolConcurrency {
    /// One generation at a time: the serialised behaviour
    /// callers get until the planner says parallel is safe.
    fn default() -> Self {
        Self {
            max_parallel_generations: 1,
            thread_budget: None,
        }
    }
}

/// Identity of a loaded entry for dedupe: canonical file,
/// context, GPU layers and backend. Same key, same weights.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct LoadKey {
    path: PathBuf,
    context_tokens: u32,
    gpu_layers: Option<u32>,
    backend: BackendId,
}

/// One resident model. Shared by every name pointing at it.
struct Entry {
    backend_id: BackendId,
    handle: ModelHandle,
    path: PathBuf,
    context_tokens: u32,
    reservation: Option<ReservationId>,
    window: Mutex<ContextWindow>,
    /// One generation, embedding or tokenize at a time.
    gate: Arc<Gate>,
    /// Names currently pointing at this entry. Only changed
    /// under the pool state lock.
    refs: Mutex<usize>,
    /// Set when the last name goes, before the gate is taken
    /// for unload, so a generation that was queued on the
    /// gate fails instead of calling into an unloaded handle.
    closed: AtomicBool,
    loaded_at: Instant,
    load_ms: u64,
}

#[derive(Default)]
struct State {
    /// Name to load key.
    names: BTreeMap<String, LoadKey>,
    /// Load key to the shared entry.
    entries: BTreeMap<LoadKey, Arc<Entry>>,
}

/// A one-at-a-time gate whose wait honours cancellation and
/// a deadline, unlike a plain mutex.
struct Gate {
    taken: Mutex<bool>,
    changed: Condvar,
}

struct GateGuard {
    gate: Arc<Gate>,
}

impl Drop for GateGuard {
    fn drop(&mut self) {
        *lock(&self.gate.taken) = false;
        self.gate.changed.notify_all();
    }
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            taken: Mutex::new(false),
            changed: Condvar::new(),
        })
    }

    /// Take the gate, waiting while another run holds it.
    /// Returns `None` when the token was cancelled or the
    /// deadline passed first, including when they were
    /// already spent on entry: a pre-cancelled request never
    /// starts, even on a free model.
    fn acquire(
        self: &Arc<Self>,
        cancellation: Option<&CancellationToken>,
        deadline: Option<Instant>,
    ) -> Option<GateGuard> {
        let mut taken = lock(&self.taken);
        loop {
            if stopped(cancellation, deadline) {
                return None;
            }
            if !*taken {
                *taken = true;
                return Some(GateGuard {
                    gate: Arc::clone(self),
                });
            }
            taken = wait(&self.changed, taken, cancellation, deadline);
        }
    }
}

/// Admission for generations: the count and thread caps.
struct Admission {
    state: Mutex<AdmissionState>,
    changed: Condvar,
}

struct AdmissionState {
    config: PoolConcurrency,
    running: usize,
    threads_used: u32,
}

struct AdmissionGuard {
    admission: Arc<Admission>,
    threads: u32,
}

impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        let mut state = lock(&self.admission.state);
        state.running = state.running.saturating_sub(1);
        state.threads_used = state.threads_used.saturating_sub(self.threads);
        self.admission.changed.notify_all();
    }
}

impl Admission {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(AdmissionState {
                config: PoolConcurrency::default(),
                running: 0,
                threads_used: 0,
            }),
            changed: Condvar::new(),
        })
    }

    fn set_config(&self, config: PoolConcurrency) {
        let mut state = lock(&self.state);
        state.config = PoolConcurrency {
            max_parallel_generations: config.max_parallel_generations.max(1),
            thread_budget: config.thread_budget.filter(|budget| *budget > 0),
        };
        // A raised cap may admit waiters right away.
        self.changed.notify_all();
    }

    fn config(&self) -> PoolConcurrency {
        lock(&self.state).config
    }

    fn running(&self) -> usize {
        lock(&self.state).running
    }

    /// Wait for a generation slot. `None` when cancelled or
    /// out of time while waiting, same rule as the gate.
    fn acquire(
        self: &Arc<Self>,
        request_threads: Option<u32>,
        cancellation: Option<&CancellationToken>,
        deadline: Option<Instant>,
    ) -> Option<AdmissionGuard> {
        let mut state = lock(&self.state);
        loop {
            if stopped(cancellation, deadline) {
                return None;
            }
            let cost = thread_cost(request_threads, state.config.thread_budget);
            let count_fits = state.running < state.config.max_parallel_generations.max(1);
            let threads_fit = match state.config.thread_budget {
                Some(budget) => state.threads_used.saturating_add(cost) <= budget,
                None => true,
            };
            if count_fits && threads_fit {
                state.running += 1;
                state.threads_used = state.threads_used.saturating_add(cost);
                return Some(AdmissionGuard {
                    admission: Arc::clone(self),
                    threads: cost,
                });
            }
            state = wait(&self.changed, state, cancellation, deadline);
        }
    }
}

/// Threads one generation charges against the budget.
fn thread_cost(request_threads: Option<u32>, budget: Option<u32>) -> u32 {
    match budget {
        None => 0,
        Some(budget) => request_threads
            .filter(|threads| *threads > 0)
            .unwrap_or(budget)
            .min(budget),
    }
}

fn stopped(cancellation: Option<&CancellationToken>, deadline: Option<Instant>) -> bool {
    cancellation.is_some_and(|token| token.is_cancelled())
        || deadline.is_some_and(|deadline| Instant::now() >= deadline)
}

/// Wait on a condvar, waking often enough to notice a
/// cancellation or deadline. With neither, wait plainly.
fn wait<'a, T>(
    changed: &Condvar,
    guard: MutexGuard<'a, T>,
    cancellation: Option<&CancellationToken>,
    deadline: Option<Instant>,
) -> MutexGuard<'a, T> {
    if cancellation.is_none() && deadline.is_none() {
        return changed
            .wait(guard)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
    let mut slice = Duration::from_millis(20);
    if let Some(deadline) = deadline {
        slice = slice.min(deadline.saturating_duration_since(Instant::now()));
    }
    changed
        .wait_timeout(guard, slice)
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .0
}

/// What selection needs to know about a backend, snapshotted
/// so selection never has to wait for a backend call.
#[derive(Clone)]
struct BackendInfo {
    id: BackendId,
    kind: BackendKind,
    capabilities: BackendCapabilities,
    health: BackendHealth,
}

impl BackendInfo {
    fn of(backend: &dyn InferenceBackend) -> Self {
        Self {
            id: backend.id(),
            kind: backend.kind(),
            capabilities: backend.capabilities(),
            health: backend.health(),
        }
    }
}

/// One registered backend behind its own lock, plus the
/// metadata snapshot selection reads.
struct BackendSlot {
    backend: Mutex<Box<dyn InferenceBackend>>,
    info: Mutex<BackendInfo>,
}

impl BackendSlot {
    fn new(backend: Box<dyn InferenceBackend>) -> Self {
        let info = BackendInfo::of(backend.as_ref());
        Self {
            backend: Mutex::new(backend),
            info: Mutex::new(info),
        }
    }

    /// Refresh the snapshot when the backend is idle. When a
    /// call is running on it, selection uses the last known
    /// metadata instead of queueing behind the call.
    fn info(&self) -> BackendInfo {
        if let Ok(backend) = self.backend.try_lock() {
            *lock(&self.info) = BackendInfo::of(backend.as_ref());
        }
        lock(&self.info).clone()
    }
}

/// A metadata-only backend, so the shared selector in
/// `falcon-backends` scores the snapshots exactly as it
/// would score the real backends. It runs nothing.
struct SelectionView(BackendInfo);

impl InferenceBackend for SelectionView {
    fn id(&self) -> BackendId {
        self.0.id.clone()
    }

    fn kind(&self) -> BackendKind {
        self.0.kind
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.0.capabilities.clone()
    }

    fn health(&self) -> BackendHealth {
        self.0.health.clone()
    }

    fn load_model(&mut self, _spec: &ModelSpec) -> Result<ModelHandle> {
        Err(FalconError::Internal(
            "selection view cannot load models".to_string(),
        ))
    }

    fn unload_model(&mut self, _handle: ModelHandle) -> Result<()> {
        Err(FalconError::Internal(
            "selection view cannot unload models".to_string(),
        ))
    }

    fn generate(
        &mut self,
        _handle: ModelHandle,
        _req: &GenerationRequest,
    ) -> Result<GenerationStream> {
        Err(FalconError::Internal(
            "selection view cannot generate".to_string(),
        ))
    }

    fn apply_chat_template(
        &mut self,
        _handle: ModelHandle,
        _messages: &[ChatMessage],
    ) -> Result<String> {
        Err(FalconError::Internal(
            "selection view cannot render chat templates".to_string(),
        ))
    }

    fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
        Err(FalconError::Internal(
            "selection view cannot embed".to_string(),
        ))
    }

    fn memory_usage(&self) -> BackendMemoryReport {
        BackendMemoryReport {
            used_bytes: 0,
            available_bytes: None,
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A generation that has been admitted and started. The
/// guards keep the entry and the admission slot held until
/// the stream is done, wherever it is drained.
struct Started {
    entry: Arc<Entry>,
    stream: GenerationStream,
    deadline: Option<Instant>,
    _gate: GateGuard,
    _admission: AdmissionGuard,
}

enum Begin {
    Started(Started),
    /// Cancelled, or out of time, while waiting to start.
    Cancelled,
}

/// Several loaded models behind one backend registry.
/// Share it behind an `Arc` to generate on different models
/// at the same time; see the module docs for the rules.
pub struct ModelPool {
    /// Registered backends, in registration order.
    backends: Vec<BackendSlot>,
    state: Mutex<State>,
    admission: Arc<Admission>,
    /// Loads serialise with each other, so two loads of one
    /// file cannot both miss the dedupe check and load the
    /// weights twice. Generations never take this lock.
    load_lock: Mutex<()>,
    /// Attached before the pool is shared; read under `&self`
    /// after that. The manager is internally synchronised.
    memory: Option<MemoryManager>,
}

impl ModelPool {
    pub fn new(mut registry: BackendRegistry) -> Self {
        // Take the backends out of the registry so each one
        // gets its own lock. Selection runs over metadata
        // snapshots instead (see `SelectionView`).
        let backends = registry
            .ids()
            .iter()
            .filter_map(|id| registry.unregister(id))
            .map(BackendSlot::new)
            .collect();
        Self {
            backends,
            state: Mutex::new(State::default()),
            admission: Admission::new(),
            load_lock: Mutex::new(()),
            memory: None,
        }
    }

    pub fn with_default_backends() -> Self {
        Self::new(default_registry())
    }

    /// Attach a memory manager. Loads reserve before touching
    /// the backend; unloads release. A deduped load reserves
    /// nothing extra: the weights are already counted. Setup
    /// only: call before sharing the pool.
    pub fn set_memory_manager(&mut self, memory: MemoryManager) {
        self.memory = Some(memory);
    }

    pub fn memory_manager(&self) -> Option<&MemoryManager> {
        self.memory.as_ref()
    }

    /// Set how many generations may run at once. Raise this
    /// only when the budget planner returned `Plan::Parallel`
    /// for the resident set, with a thread budget to match.
    /// Lowering it never interrupts running generations;
    /// waiters simply keep waiting. Admission is not fair:
    /// a new generation that fits may start ahead of one
    /// still waiting for a larger slot. Ordering and
    /// priority belong to the scheduler above the pool.
    pub fn set_concurrency(&self, concurrency: PoolConcurrency) {
        self.admission.set_config(concurrency);
    }

    pub fn concurrency(&self) -> PoolConcurrency {
        self.admission.config()
    }

    /// Generations admitted and not yet finished.
    pub fn running_generations(&self) -> usize {
        self.admission.running()
    }

    pub fn loaded_names(&self) -> Vec<String> {
        lock(&self.state).names.keys().cloned().collect()
    }

    pub fn is_loaded(&self, name: &str) -> bool {
        lock(&self.state).names.contains_key(name)
    }

    /// Number of distinct loaded entries. Two names sharing
    /// one file count once.
    pub fn entry_count(&self) -> usize {
        lock(&self.state).entries.len()
    }

    fn entry(&self, name: &str) -> Option<Arc<Entry>> {
        let state = lock(&self.state);
        state
            .names
            .get(name)
            .and_then(|key| state.entries.get(key))
            .cloned()
    }

    fn loaded_entry(&self, name: &str) -> Result<Arc<Entry>> {
        self.entry(name)
            .ok_or_else(|| FalconError::Internal(format!("model '{name}' is not loaded")))
    }

    pub fn backend_of(&self, name: &str) -> Option<BackendId> {
        self.entry(name).map(|entry| entry.backend_id.clone())
    }

    pub fn path_of(&self, name: &str) -> Option<PathBuf> {
        self.entry(name).map(|entry| entry.path.clone())
    }

    pub fn context_of(&self, name: &str) -> Option<u32> {
        self.entry(name).map(|entry| entry.context_tokens)
    }

    /// Measured load time for the entry behind `name`, so the
    /// UI can show a real switch cost instead of a guess.
    pub fn load_ms_of(&self, name: &str) -> Option<u64> {
        self.entry(name).map(|entry| entry.load_ms)
    }

    pub fn loaded_age_secs(&self, name: &str) -> Option<u64> {
        self.entry(name)
            .map(|entry| entry.loaded_at.elapsed().as_secs())
    }

    pub fn context_window(&self, name: &str) -> Option<ContextWindow> {
        self.entry(name).map(|entry| *lock(&entry.window))
    }

    fn backend_slot(&self, id: &BackendId) -> Option<&BackendSlot> {
        self.backends.iter().find(|slot| &lock(&slot.info).id == id)
    }

    /// Load `spec` under `name`. Loading a name that already
    /// holds the same file and settings is a no-op. Loading a
    /// name that holds something else loads the new entry
    /// first and only then releases the old one, so a failed
    /// switch leaves the old model usable. Other names are
    /// never touched: that is the whole point of the pool.
    /// Releasing the old entry waits for a generation still
    /// running on it; generations on other entries run on.
    pub fn load(
        &self,
        name: &str,
        spec: &ModelSpec,
        hardware: &HardwareProfile,
    ) -> Result<BackendId> {
        let _load = lock(&self.load_lock);
        let backend_id = self.select_backend(spec, hardware)?;
        let key = LoadKey {
            path: canonical(&spec.path),
            context_tokens: spec.context_tokens,
            gpu_layers: spec.gpu_layers,
            backend: backend_id.clone(),
        };
        {
            let mut state = lock(&self.state);
            if state.names.get(name) == Some(&key) {
                return Ok(backend_id);
            }
            if let Some(shared) = state.entries.get(&key).cloned() {
                // Same weights already resident under another
                // name: share them, reserve nothing twice.
                *lock(&shared.refs) += 1;
                let old = detach_name(&mut state, name);
                state.names.insert(name.to_string(), key);
                drop(state);
                self.unload_detached(name, old);
                return Ok(backend_id);
            }
        }
        let mut reservation = None;
        if let Some(memory) = &self.memory {
            let inputs = estimate_inputs(spec);
            let snapshot = MemoryManager::snapshot(hardware);
            reservation = Some(memory.reserve(name, &inputs, &snapshot)?);
        }
        let slot = self.backend_slot(&backend_id).ok_or_else(|| {
            FalconError::Internal(format!("selected backend '{backend_id}' is not registered"))
        })?;
        let started = Instant::now();
        let handle = match lock(&slot.backend).load_model(spec) {
            Ok(handle) => handle,
            Err(e) => {
                self.release_reservation(reservation.map(|r| r.id));
                return Err(e);
            }
        };
        let load_ms = started.elapsed().as_millis() as u64;
        let entry = Arc::new(Entry {
            backend_id: backend_id.clone(),
            handle,
            path: spec.path.clone(),
            context_tokens: spec.context_tokens,
            reservation: reservation.map(|r| r.id),
            window: Mutex::new(ContextWindow::new(spec.context_tokens)),
            gate: Gate::new(),
            refs: Mutex::new(1),
            closed: AtomicBool::new(false),
            loaded_at: Instant::now(),
            load_ms,
        });
        // The new entry is live. Only now drop what the name
        // held before; a failed unload of the old entry is
        // logged, the switch still stands.
        let (old, duplicate) = {
            let mut state = lock(&self.state);
            match state.entries.get(&key).cloned() {
                // Another name claimed this entry while the
                // backend was loading. Share that one and
                // unload the copy just loaded. Loads hold
                // `load_lock`, so this is a safety net, not
                // the expected path.
                Some(shared) => {
                    *lock(&shared.refs) += 1;
                    let old = detach_name(&mut state, name);
                    state.names.insert(name.to_string(), key);
                    (old, Some(entry))
                }
                None => {
                    state.entries.insert(key.clone(), entry);
                    let old = detach_name(&mut state, name);
                    state.names.insert(name.to_string(), key);
                    (old, None)
                }
            }
        };
        if let Some(duplicate) = duplicate {
            self.release_reservation(duplicate.reservation);
            if let Err(e) = lock(&slot.backend).unload_model(duplicate.handle) {
                tracing::warn!("loading '{name}': duplicate entry did not unload cleanly: {e}");
            }
        }
        self.unload_detached(name, old);
        Ok(backend_id)
    }

    fn select_backend(&self, spec: &ModelSpec, hardware: &HardwareProfile) -> Result<BackendId> {
        let mut registry = BackendRegistry::new();
        for slot in &self.backends {
            registry.register(Box::new(SelectionView(slot.info())))?;
        }
        let req = SelectionRequest {
            model: ModelRequirements {
                format: spec.format,
                context_tokens: spec.context_tokens,
                estimated_size_bytes: std::fs::metadata(&spec.path).ok().map(|m| m.len()),
                gpu_layers: spec.gpu_layers,
            },
            hardware,
            workload: WorkloadKind::Interactive,
        };
        Ok(select(&registry, &req)?.backend_id)
    }

    fn release_reservation(&self, id: Option<ReservationId>) {
        if let (Some(memory), Some(id)) = (&self.memory, id) {
            memory.release(id);
        }
    }

    /// Unload an entry whose last name was detached, logging
    /// a failure instead of failing the call that replaced
    /// it. Waits for work still running on the entry.
    fn unload_detached(&self, name: &str, entry: Option<Arc<Entry>>) {
        if let Some(entry) = entry
            && let Err(e) = self.unload_entry(&entry)
        {
            tracing::warn!("replacing '{name}': old model did not unload cleanly: {e}");
        }
    }

    fn unload_entry(&self, entry: &Entry) -> Result<()> {
        // Wait for the run in progress, if any. No token and
        // no deadline: unloading always gets its turn.
        let _gate = entry
            .gate
            .acquire(None, None)
            .expect("gate without cancellation or deadline always opens");
        self.release_reservation(entry.reservation);
        match self.backend_slot(&entry.backend_id) {
            Some(slot) => lock(&slot.backend).unload_model(entry.handle),
            None => Err(FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                entry.backend_id
            ))),
        }
    }

    /// Unload one name. Never errors when it is not loaded.
    /// The shared entry unloads when its last name goes,
    /// after any generation still running on it finishes.
    /// Generations on other entries are not waited for.
    pub fn unload(&self, name: &str) -> Result<()> {
        let entry = {
            let mut state = lock(&self.state);
            detach_name(&mut state, name)
        };
        match entry {
            Some(entry) => self.unload_entry(&entry),
            None => Ok(()),
        }
    }

    /// Unload every name and shut every backend down. Best
    /// effort, like the old engine shutdown. Waits for
    /// generations still running, through the entry gates.
    pub fn shutdown(self) -> Result<()> {
        for name in self.loaded_names() {
            let _ = self.unload(&name);
        }
        for slot in &self.backends {
            let _ = lock(&slot.backend).shutdown();
        }
        Ok(())
    }

    /// Admit and start one generation. Validation happens
    /// before any waiting, so a bad request never queues.
    /// The entry gate is taken before admission, so a second
    /// generation on one model waiting its turn does not
    /// hold a parallel slot another model could use.
    fn begin(&self, name: &str, req: &GenerationRequest) -> Result<Begin> {
        let entry = self.loaded_entry(name)?;
        validate_request(req, entry.context_tokens)?;
        if entry.closed.load(Ordering::SeqCst) {
            return Err(FalconError::Internal(format!(
                "model '{name}' is not loaded"
            )));
        }
        let deadline = req
            .timeout
            .and_then(|timeout| Instant::now().checked_add(timeout));
        let Some(gate) = entry.gate.acquire(req.cancellation.as_ref(), deadline) else {
            return Ok(Begin::Cancelled);
        };
        let Some(admission) =
            self.admission
                .acquire(req.threads, req.cancellation.as_ref(), deadline)
        else {
            return Ok(Begin::Cancelled);
        };
        if entry.closed.load(Ordering::SeqCst) {
            return Err(FalconError::Internal(format!(
                "model '{name}' is not loaded"
            )));
        }
        {
            let mut window = lock(&entry.window);
            // The backend clears or prefix-reuses the KV cache
            // per generation, so the window budgets this
            // generation only.
            window.reset();
            window.try_reserve(0, req.max_tokens)?;
        }
        let slot = self.backend_slot(&entry.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                entry.backend_id
            ))
        })?;
        // The backend lock covers starting the worker only.
        // The stream drains after it is released, which is
        // what lets another model start meanwhile.
        let stream = lock(&slot.backend).generate(entry.handle, req)?;
        Ok(Begin::Started(Started {
            entry,
            stream,
            deadline,
            _gate: gate,
            _admission: admission,
        }))
    }

    /// Generate text on the named model. Same validation and
    /// window rules as the single-model engine had. The
    /// timeout covers waiting to start as well as generating;
    /// cancelling while queued returns a cancelled result
    /// with no tokens, and no other generation is touched.
    /// The reported setup time includes the wait to start.
    pub fn generate(&self, name: &str, req: &GenerationRequest) -> Result<GeneratedText> {
        let setup_started = Instant::now();
        let mut started = match self.begin(name, req)? {
            Begin::Started(started) => started,
            Begin::Cancelled => return Ok(cancelled_text(setup_started.elapsed())),
        };
        let setup = setup_started.elapsed();
        let remaining = started
            .deadline
            .map(|deadline| deadline.saturating_duration_since(Instant::now()));
        let mut out = drain_controlled(
            &mut started.stream,
            &req.stop_sequences,
            remaining,
            req.cancellation.as_ref(),
        )?;
        out.timing.setup = setup;
        lock(&started.entry.window).record_generated(out.tokens_generated);
        Ok(out)
    }

    pub fn generate_chat(
        &self,
        name: &str,
        messages: &[ChatMessage],
        base: &GenerationRequest,
    ) -> Result<GeneratedText> {
        let req = chat_request(messages, base)?;
        self.generate(name, &req)
    }

    /// Start a generation on the named model and hand back
    /// the live stream. The caller drains it and calls
    /// `record_generated` for that name afterwards.
    ///
    /// Starting may wait: for a generation already running
    /// on this model, and for an admission slot. The wait
    /// honours the request cancellation token and timeout;
    /// either one ending the wait returns a stream whose
    /// first event is `Cancelled`, with nothing started.
    /// Once started, the entry gate and admission slot stay
    /// held until the backend stream ends, held by a small
    /// forwarding thread, so the caller can drain on any
    /// thread while other models generate. Dropping the
    /// stream stops the forwarding at the next backend
    /// event; the cancellation token is the prompt stop.
    /// The backend timeout runs from the start of the
    /// generation, so a caller bounding the whole request
    /// should drain against a deadline taken before this
    /// call, as `generate` does internally.
    pub fn generate_stream(&self, name: &str, req: &GenerationRequest) -> Result<GenerationStream> {
        let started = match self.begin(name, req)? {
            Begin::Started(started) => started,
            Begin::Cancelled => {
                let (tx, rx) = mpsc::channel();
                let _ = tx.send(GenerationEvent::Cancelled {
                    tokens_generated: 0,
                });
                return Ok(GenerationStream::new(rx));
            }
        };
        let (tx, rx) = mpsc::channel();
        let forwarded = std::thread::Builder::new()
            .name("falcon-pool-stream".to_string())
            .spawn(move || {
                let mut started = started;
                while let Some(event) = started.stream.next() {
                    if tx.send(event).is_err() {
                        break;
                    }
                }
                // Guards drop here: the entry and the
                // admission slot free up for the next run.
            });
        match forwarded {
            Ok(_) => Ok(GenerationStream::new(rx)),
            Err(e) => Err(FalconError::Internal(format!(
                "could not start the generation stream thread: {e}"
            ))),
        }
    }

    pub fn generate_chat_stream(
        &self,
        name: &str,
        messages: &[ChatMessage],
        base: &GenerationRequest,
    ) -> Result<GenerationStream> {
        let req = chat_request(messages, base)?;
        self.generate_stream(name, &req)
    }

    /// Tokenize with the named model's tokenizer. Queues
    /// behind a generation on the same model; other models
    /// are not waited for.
    pub fn tokenize(&self, name: &str, text: &str) -> Result<Vec<Token>> {
        let entry = self.loaded_entry(name)?;
        let _gate = entry
            .gate
            .acquire(None, None)
            .expect("gate without cancellation or deadline always opens");
        if entry.closed.load(Ordering::SeqCst) {
            return Err(FalconError::Internal(format!(
                "model '{name}' is not loaded"
            )));
        }
        let slot = self.backend_slot(&entry.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                entry.backend_id
            ))
        })?;
        lock(&slot.backend).tokenize(entry.handle, text)
    }

    /// Embed texts on the named model, with the same input
    /// bounds the single-model engine enforced. Queues
    /// behind a generation on the same model, but takes no
    /// admission slot: embeddings beside a generation on
    /// another model is the planner's standing exception.
    /// The backend call itself runs to completion under the
    /// backend lock, so an embedding delays starting other
    /// work on that backend, never work already running.
    pub fn embed(&self, name: &str, texts: &[String]) -> Result<EmbeddingResult> {
        if texts.is_empty() {
            return Err(FalconError::invalid_request(
                "at least one text is required",
            ));
        }
        if texts.len() > MAX_EMBED_INPUTS {
            return Err(FalconError::invalid_request(format!(
                "too many input texts: {} given, at most {} per request",
                texts.len(),
                MAX_EMBED_INPUTS
            )));
        }
        let entry = self.loaded_entry(name)?;
        let _gate = entry
            .gate
            .acquire(None, None)
            .expect("gate without cancellation or deadline always opens");
        if entry.closed.load(Ordering::SeqCst) {
            return Err(FalconError::Internal(format!(
                "model '{name}' is not loaded"
            )));
        }
        let slot = self.backend_slot(&entry.backend_id).ok_or_else(|| {
            FalconError::Internal(format!(
                "loaded backend '{}' is not registered",
                entry.backend_id
            ))
        })?;
        let mut backend = lock(&slot.backend);
        let per_text_limit = MAX_EMBED_TOKENS_PER_TEXT.min(entry.context_tokens);
        let mut total_tokens: u32 = 0;
        for text in texts {
            if text.trim().is_empty() {
                return Err(FalconError::invalid_request("text must not be empty"));
            }
            let count = backend.tokenize(entry.handle, text)?.len() as u32;
            if count > per_text_limit {
                return Err(FalconError::invalid_request(format!(
                    "text ({count} tokens) exceeds the embedding limit ({per_text_limit} tokens per text)"
                )));
            }
            total_tokens = total_tokens.saturating_add(count);
            if total_tokens > MAX_EMBED_TOKENS_TOTAL {
                return Err(FalconError::invalid_request(format!(
                    "input texts exceed the embedding limit ({MAX_EMBED_TOKENS_TOTAL} tokens per request)"
                )));
            }
        }
        backend.embed(entry.handle, texts)
    }

    /// Record tokens a streamed generation produced. The
    /// window resets at the start of the next generation on
    /// the entry, so recording after that next generation
    /// started only skews the informational count until the
    /// following reset; it never blocks a generation.
    pub fn record_generated(&self, name: &str, tokens: u32) {
        if let Some(entry) = self.entry(name) {
            lock(&entry.window).record_generated(tokens);
        }
    }
}

/// Remove one name from the maps. When it was the entry's
/// last name, the entry leaves the map, is marked closed,
/// and comes back for unloading outside the state lock.
fn detach_name(state: &mut State, name: &str) -> Option<Arc<Entry>> {
    let key = state.names.remove(name)?;
    let entry = state.entries.get(&key).cloned()?;
    let refs = {
        let mut refs = lock(&entry.refs);
        *refs = refs.saturating_sub(1);
        *refs
    };
    if refs > 0 {
        return None;
    }
    entry.closed.store(true, Ordering::SeqCst);
    state.entries.remove(&key)
}

/// The result for a generation cancelled before it started.
fn cancelled_text(waited: Duration) -> GeneratedText {
    GeneratedText {
        text: String::new(),
        tokens_generated: 0,
        prompt_tokens: None,
        context_settings_mismatches: Vec::new(),
        finished: false,
        cancelled: true,
        timing: GenerationTiming {
            setup: waited,
            time_to_first_token: waited,
            backend_wait: Duration::ZERO,
            falcon_work: waited,
            total: waited,
            tokens_generated: 0,
            prompt_tokens: None,
            backend: None,
        },
    }
}

fn chat_request(messages: &[ChatMessage], base: &GenerationRequest) -> Result<GenerationRequest> {
    validate_chat_messages(messages)?;
    if !base.prompt.trim().is_empty() {
        return Err(FalconError::Internal(
            "prompt and chat messages cannot both be set".to_string(),
        ));
    }
    let mut req = base.clone();
    req.chat_messages = messages.to_vec();
    Ok(req)
}

fn canonical(path: &std::path::Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn estimate_inputs(spec: &ModelSpec) -> EstimateInputs {
    // KV bytes per token from the GGUF header when present,
    // so the reservation matches the model.
    let (architecture, quantization, kv_bytes_per_token) =
        match falcon_models::read_metadata(&spec.path) {
            Ok(meta) => {
                let kv = meta.kv_bytes_per_token();
                (meta.architecture, meta.quantization, kv)
            }
            Err(_) => (None, None, None),
        };
    EstimateInputs {
        file_size_bytes: std::fs::metadata(&spec.path)
            .ok()
            .map(|m| m.len())
            .unwrap_or(0),
        architecture,
        quantization,
        context_tokens: spec.context_tokens,
        batch_tokens: 512,
        gpu_layers: spec.gpu_layers,
        gpu_offload_fraction: None,
        kv_bytes_per_token,
        cache_type_k: None,
        cache_type_v: None,
        compute_budget_bytes: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_backends::{FinishReason, MockBackend};
    use falcon_hardware::detect;
    use std::collections::HashSet;
    use std::io::Write;

    fn pool_with_mock() -> ModelPool {
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        ModelPool::new(registry)
    }

    fn model_file() -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"fake gguf").unwrap();
        file
    }

    fn spec(path: PathBuf, context_tokens: u32) -> ModelSpec {
        ModelSpec {
            path,
            format: falcon_backends::ModelFormat::Gguf,
            context_tokens,
            gpu_layers: None,
        }
    }

    #[test]
    fn two_models_stay_loaded_and_generate_by_name() {
        let pool = pool_with_mock();
        let hardware = detect().unwrap();
        let a = model_file();
        let b = model_file();
        pool.load("alpha", &spec(a.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        pool.load("beta", &spec(b.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        assert_eq!(pool.loaded_names(), vec!["alpha", "beta"]);
        assert_eq!(pool.entry_count(), 2);
        let req = GenerationRequest {
            prompt: "hi".to_string(),
            max_tokens: 2,
            ..Default::default()
        };
        assert_eq!(pool.generate("alpha", &req).unwrap().text, "Hello from");
        assert_eq!(pool.generate("beta", &req).unwrap().text, "Hello from");
        assert_eq!(
            pool.embed("beta", &["hello world".to_string()])
                .unwrap()
                .vectors
                .len(),
            1
        );
        pool.unload("alpha").unwrap();
        assert_eq!(pool.loaded_names(), vec!["beta"]);
        // Beta is untouched by alpha unloading.
        assert_eq!(pool.generate("beta", &req).unwrap().text, "Hello from");
        assert!(pool.generate("alpha", &req).is_err());
        pool.shutdown().unwrap();
    }

    #[test]
    fn same_file_two_names_share_one_entry() {
        // Same weights, two roles: one entry, one reservation,
        // refcounted unload.
        let mut pool = pool_with_mock();
        pool.set_memory_manager(MemoryManager::new(
            falcon_core::config::MemoryConfig::default(),
        ));
        let hardware = detect().unwrap();
        let file = model_file();
        pool.load("chat", &spec(file.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        let reserved = pool.memory_manager().unwrap().reserved_ram();
        pool.load("code", &spec(file.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        assert_eq!(pool.entry_count(), 1);
        assert_eq!(pool.loaded_names(), vec!["chat", "code"]);
        assert_eq!(pool.memory_manager().unwrap().reserved_ram(), reserved);
        assert_eq!(pool.memory_manager().unwrap().reservation_count(), 1);
        pool.unload("chat").unwrap();
        assert!(pool.is_loaded("code"));
        let req = GenerationRequest {
            prompt: "hi".to_string(),
            max_tokens: 1,
            ..Default::default()
        };
        assert!(pool.generate("code", &req).is_ok());
        pool.unload("code").unwrap();
        assert_eq!(pool.entry_count(), 0);
        assert_eq!(pool.memory_manager().unwrap().reservation_count(), 0);
    }

    #[test]
    fn same_file_different_context_is_a_second_entry() {
        let pool = pool_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        pool.load("small", &spec(file.path().to_path_buf(), 1024), &hardware)
            .unwrap();
        pool.load("big", &spec(file.path().to_path_buf(), 4096), &hardware)
            .unwrap();
        assert_eq!(pool.entry_count(), 2);
        pool.shutdown().unwrap();
    }

    #[test]
    fn failed_load_keeps_other_models_and_the_old_name() {
        let pool = pool_with_mock();
        let hardware = detect().unwrap();
        let file = model_file();
        pool.load("alpha", &spec(file.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        let err = pool
            .load(
                "alpha",
                &spec(PathBuf::from("/no/such/model.gguf"), 2048),
                &hardware,
            )
            .unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");
        assert!(pool.is_loaded("alpha"));
        assert_eq!(pool.path_of("alpha"), Some(file.path().to_path_buf()));
        pool.shutdown().unwrap();
    }

    #[test]
    fn pool_is_send_and_sync_for_arc_sharing() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ModelPool>();
        assert_send_sync::<Arc<ModelPool>>();
    }

    /// Shared state for the gate backend: generations enter,
    /// then block until released, cancelled or timed out.
    /// The counts are the proof of overlap, not wall time.
    #[derive(Default)]
    struct GateState {
        entered: usize,
        running: usize,
        max_running: usize,
        released: bool,
    }

    struct GateShared {
        state: Mutex<GateState>,
        changed: Condvar,
    }

    impl GateShared {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                state: Mutex::new(GateState::default()),
                changed: Condvar::new(),
            })
        }

        fn wait_entered(&self, count: usize) {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut state = lock(&self.state);
            while state.entered < count {
                assert!(
                    Instant::now() < deadline,
                    "only {} generations entered, wanted {count}",
                    state.entered
                );
                state = self
                    .changed
                    .wait_timeout(state, Duration::from_millis(20))
                    .unwrap()
                    .0;
            }
        }

        fn wait_running(&self, count: usize) {
            // The drain can notice a cancellation or timeout
            // a moment before the backend worker does.
            let deadline = Instant::now() + Duration::from_secs(10);
            while self.running() != count {
                assert!(
                    Instant::now() < deadline,
                    "{} generations still running, wanted {count}",
                    self.running()
                );
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        fn entered(&self) -> usize {
            lock(&self.state).entered
        }

        fn running(&self) -> usize {
            lock(&self.state).running
        }

        fn max_running(&self) -> usize {
            lock(&self.state).max_running
        }

        fn release(&self) {
            lock(&self.state).released = true;
            self.changed.notify_all();
        }
    }

    /// A backend whose generation workers block on a gate,
    /// like a slow model would. It honours the request
    /// cancellation token and timeout while blocked.
    struct GateBackend {
        shared: Arc<GateShared>,
        next_handle: u64,
        loaded: HashSet<ModelHandle>,
    }

    impl InferenceBackend for GateBackend {
        fn id(&self) -> BackendId {
            BackendId::new("gate")
        }

        fn kind(&self) -> BackendKind {
            BackendKind::Cpu
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                formats: vec![falcon_backends::ModelFormat::Gguf],
                max_context_tokens: Some(8192),
                streaming: true,
                cancellation: true,
                gpu_offload: false,
                max_concurrent_generations: 4,
            }
        }

        fn health(&self) -> BackendHealth {
            BackendHealth::Healthy
        }

        fn load_model(&mut self, spec: &ModelSpec) -> Result<ModelHandle> {
            if !spec.path.exists() {
                return Err(FalconError::Io {
                    path: Some(spec.path.clone()),
                    source: std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "model file not found",
                    ),
                });
            }
            let handle = ModelHandle(self.next_handle);
            self.next_handle += 1;
            self.loaded.insert(handle);
            Ok(handle)
        }

        fn unload_model(&mut self, handle: ModelHandle) -> Result<()> {
            if self.loaded.remove(&handle) {
                Ok(())
            } else {
                Err(FalconError::Internal(format!(
                    "unknown model handle {}",
                    handle.0
                )))
            }
        }

        fn generate(
            &mut self,
            handle: ModelHandle,
            req: &GenerationRequest,
        ) -> Result<GenerationStream> {
            if !self.loaded.contains(&handle) {
                return Err(FalconError::Internal(format!(
                    "unknown model handle {}",
                    handle.0
                )));
            }
            let shared = Arc::clone(&self.shared);
            let token = req.cancellation.clone();
            let deadline = req
                .timeout
                .and_then(|timeout| Instant::now().checked_add(timeout));
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                {
                    let mut state = lock(&shared.state);
                    state.entered += 1;
                    state.running += 1;
                    state.max_running = state.max_running.max(state.running);
                    shared.changed.notify_all();
                }
                let mut cancelled = false;
                {
                    let mut state = lock(&shared.state);
                    loop {
                        if state.released {
                            break;
                        }
                        if stopped(token.as_ref(), deadline) {
                            cancelled = true;
                            break;
                        }
                        state = shared
                            .changed
                            .wait_timeout(state, Duration::from_millis(10))
                            .unwrap()
                            .0;
                    }
                    state.running -= 1;
                    shared.changed.notify_all();
                }
                if cancelled {
                    let _ = tx.send(GenerationEvent::Cancelled {
                        tokens_generated: 0,
                    });
                } else {
                    let _ = tx.send(GenerationEvent::Token("done".to_string()));
                    let _ = tx.send(GenerationEvent::Finished {
                        tokens_generated: 1,
                        reason: FinishReason::Stop,
                    });
                }
            });
            Ok(GenerationStream::new(rx))
        }

        fn apply_chat_template(
            &mut self,
            _handle: ModelHandle,
            _messages: &[ChatMessage],
        ) -> Result<String> {
            Err(FalconError::Internal(
                "gate backend has no chat template".to_string(),
            ))
        }

        fn embed(&mut self, _handle: ModelHandle, _texts: &[String]) -> Result<EmbeddingResult> {
            Err(FalconError::Internal(
                "gate backend cannot embed".to_string(),
            ))
        }

        fn memory_usage(&self) -> BackendMemoryReport {
            BackendMemoryReport {
                used_bytes: 0,
                available_bytes: None,
            }
        }

        fn shutdown(&mut self) -> Result<()> {
            self.loaded.clear();
            Ok(())
        }
    }

    fn gate_pool() -> (Arc<ModelPool>, Arc<GateShared>) {
        let shared = GateShared::new();
        let mut registry = BackendRegistry::new();
        registry
            .register(Box::new(GateBackend {
                shared: Arc::clone(&shared),
                next_handle: 1,
                loaded: HashSet::new(),
            }))
            .unwrap();
        (Arc::new(ModelPool::new(registry)), shared)
    }

    fn load_gate(pool: &ModelPool, names: &[&str]) -> Vec<tempfile::NamedTempFile> {
        let hardware = detect().unwrap();
        let mut files = Vec::new();
        for name in names {
            let file = model_file();
            pool.load(name, &spec(file.path().to_path_buf(), 2048), &hardware)
                .unwrap();
            files.push(file);
        }
        files
    }

    fn gate_request() -> GenerationRequest {
        GenerationRequest {
            prompt: "hi".to_string(),
            max_tokens: 1,
            ..Default::default()
        }
    }

    fn spawn_generate(
        pool: &Arc<ModelPool>,
        name: &'static str,
        req: GenerationRequest,
    ) -> std::thread::JoinHandle<Result<GeneratedText>> {
        let pool = Arc::clone(pool);
        std::thread::spawn(move || pool.generate(name, &req))
    }

    #[test]
    fn different_models_generate_concurrently_when_admitted() {
        let (pool, gate) = gate_pool();
        let _files = load_gate(&pool, &["alpha", "beta"]);
        pool.set_concurrency(PoolConcurrency {
            max_parallel_generations: 2,
            thread_budget: None,
        });
        let alpha = spawn_generate(&pool, "alpha", gate_request());
        let beta = spawn_generate(&pool, "beta", gate_request());
        // Both workers are inside the backend at once. Under
        // the old pool lock the second could not enter until
        // the first finished, and the first never finishes
        // until released below.
        gate.wait_entered(2);
        assert_eq!(gate.running(), 2);
        assert_eq!(pool.running_generations(), 2);
        gate.release();
        let alpha = alpha.join().unwrap().unwrap();
        let beta = beta.join().unwrap().unwrap();
        assert!(alpha.finished && beta.finished);
        assert_eq!(alpha.text, "done");
        assert_eq!(beta.text, "done");
        assert_eq!(gate.max_running(), 2);
        assert_eq!(pool.running_generations(), 0);
    }

    #[test]
    fn default_admission_serializes_different_models() {
        // No set_concurrency call: the planner has not said
        // parallel, so generations queue as they always did.
        let (pool, gate) = gate_pool();
        let _files = load_gate(&pool, &["alpha", "beta"]);
        let alpha = spawn_generate(&pool, "alpha", gate_request());
        gate.wait_entered(1);
        let beta = spawn_generate(&pool, "beta", gate_request());
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(gate.entered(), 1, "beta entered while alpha was running");
        gate.release();
        assert!(alpha.join().unwrap().unwrap().finished);
        assert!(beta.join().unwrap().unwrap().finished);
        assert_eq!(gate.max_running(), 1);
    }

    #[test]
    fn two_names_on_one_entry_serialize_even_when_parallel() {
        // Same file, two roles, one entry, one context: the
        // second generation queues on the entry gate even
        // with parallel admission to spare.
        let (pool, gate) = gate_pool();
        let hardware = detect().unwrap();
        let file = model_file();
        pool.load("chat", &spec(file.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        pool.load("code", &spec(file.path().to_path_buf(), 2048), &hardware)
            .unwrap();
        assert_eq!(pool.entry_count(), 1);
        pool.set_concurrency(PoolConcurrency {
            max_parallel_generations: 4,
            thread_budget: None,
        });
        let chat = spawn_generate(&pool, "chat", gate_request());
        gate.wait_entered(1);
        let code = spawn_generate(&pool, "code", gate_request());
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(gate.entered(), 1, "code entered while chat was running");
        gate.release();
        assert!(chat.join().unwrap().unwrap().finished);
        assert!(code.join().unwrap().unwrap().finished);
        assert_eq!(gate.max_running(), 1);
    }

    #[test]
    fn cancelling_one_generation_leaves_the_other_running() {
        let (pool, gate) = gate_pool();
        let _files = load_gate(&pool, &["alpha", "beta"]);
        pool.set_concurrency(PoolConcurrency {
            max_parallel_generations: 2,
            thread_budget: None,
        });
        let token = CancellationToken::new();
        let mut alpha_req = gate_request();
        alpha_req.cancellation = Some(token.clone());
        let alpha = spawn_generate(&pool, "alpha", alpha_req);
        let beta = spawn_generate(&pool, "beta", gate_request());
        gate.wait_entered(2);
        token.cancel();
        let alpha = alpha.join().unwrap().unwrap();
        assert!(alpha.cancelled && !alpha.finished);
        // Beta is still inside the backend, untouched.
        gate.wait_running(1);
        gate.release();
        let beta = beta.join().unwrap().unwrap();
        assert!(beta.finished && !beta.cancelled);
        assert_eq!(beta.text, "done");
    }

    #[test]
    fn timing_out_one_generation_leaves_the_other_running() {
        let (pool, gate) = gate_pool();
        let _files = load_gate(&pool, &["alpha", "beta"]);
        pool.set_concurrency(PoolConcurrency {
            max_parallel_generations: 2,
            thread_budget: None,
        });
        let mut alpha_req = gate_request();
        alpha_req.timeout = Some(Duration::from_millis(300));
        let alpha = spawn_generate(&pool, "alpha", alpha_req);
        let beta = spawn_generate(&pool, "beta", gate_request());
        gate.wait_entered(2);
        let alpha = alpha.join().unwrap().unwrap();
        assert!(alpha.cancelled && !alpha.finished);
        gate.wait_running(1);
        gate.release();
        let beta = beta.join().unwrap().unwrap();
        assert!(beta.finished && !beta.cancelled);
    }

    #[test]
    fn thread_budget_serializes_oversubscribed_generations() {
        // Two generations at 3 threads each do not fit a
        // 4 thread budget, so the second queues even though
        // the count cap allows four.
        let (pool, gate) = gate_pool();
        let _files = load_gate(&pool, &["alpha", "beta"]);
        pool.set_concurrency(PoolConcurrency {
            max_parallel_generations: 4,
            thread_budget: Some(4),
        });
        let mut req = gate_request();
        req.threads = Some(3);
        let alpha = spawn_generate(&pool, "alpha", req.clone());
        gate.wait_entered(1);
        let beta = spawn_generate(&pool, "beta", req);
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(gate.entered(), 1, "beta entered over the thread budget");
        gate.release();
        assert!(alpha.join().unwrap().unwrap().finished);
        assert!(beta.join().unwrap().unwrap().finished);
        assert_eq!(gate.max_running(), 1);

        // At 2 threads each they divide the budget and run
        // together.
        let (pool, gate) = gate_pool();
        let _files = load_gate(&pool, &["alpha", "beta"]);
        pool.set_concurrency(PoolConcurrency {
            max_parallel_generations: 4,
            thread_budget: Some(4),
        });
        let mut req = gate_request();
        req.threads = Some(2);
        let alpha = spawn_generate(&pool, "alpha", req.clone());
        let beta = spawn_generate(&pool, "beta", req);
        gate.wait_entered(2);
        assert_eq!(gate.running(), 2);
        gate.release();
        assert!(alpha.join().unwrap().unwrap().finished);
        assert!(beta.join().unwrap().unwrap().finished);
        assert_eq!(gate.max_running(), 2);
    }

    #[test]
    fn queued_generation_cancelled_while_waiting_never_starts() {
        // Same model, second generation queued on the entry
        // gate. Cancelling it returns a cancelled result and
        // the backend never sees it.
        let (pool, gate) = gate_pool();
        let _files = load_gate(&pool, &["alpha"]);
        pool.set_concurrency(PoolConcurrency {
            max_parallel_generations: 4,
            thread_budget: None,
        });
        let first = spawn_generate(&pool, "alpha", gate_request());
        gate.wait_entered(1);
        let token = CancellationToken::new();
        let mut queued_req = gate_request();
        queued_req.cancellation = Some(token.clone());
        let queued = spawn_generate(&pool, "alpha", queued_req);
        std::thread::sleep(Duration::from_millis(100));
        token.cancel();
        let queued = queued.join().unwrap().unwrap();
        assert!(queued.cancelled && !queued.finished);
        assert_eq!(queued.tokens_generated, 0);
        assert_eq!(
            gate.entered(),
            1,
            "cancelled generation reached the backend"
        );
        gate.release();
        assert!(first.join().unwrap().unwrap().finished);
    }
}
