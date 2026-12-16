//! Orchestration policy: the budget planner and the delegation
//! guardrails. Both are pure, so they unit-test without loading
//! a model. The API wires them to the pool and scheduler; the
//! model never decides anything here, it only asks through the
//! delegate tool and the guard validates the ask.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use falcon_backends::CancellationToken;
use falcon_memory::{MemorySnapshot, RamBudget};

use crate::tool_calls::{FunctionDefinition, ToolCall, ToolDefinition};

/// What one mission needs resident to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissionNeed {
    pub mission: String,
    pub model: String,
    /// Estimated RAM for the model at its configured context.
    pub ram_bytes: u64,
    pub context_tokens: u32,
    /// Threads one generation uses. 0 means unknown, which
    /// the planner treats as "does not divide", so CPU-only
    /// work serialises by default.
    pub threads: u32,
    /// A GPU backend serves this mission.
    pub gpu: bool,
    /// Embeddings role: short and batch shaped, allowed
    /// beside a generation when RAM allows.
    pub embeddings: bool,
}

/// One model already resident.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedInfo {
    pub model: String,
    pub ram_bytes: u64,
    pub running: bool,
    /// Seconds since it loaded. A fresh load is not evicted
    /// for a one-off delegation when something older frees
    /// enough (hysteresis against swap thrash).
    pub loaded_age_secs: u64,
}

/// How a set of missions can run on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    /// Resident together and generations may overlap.
    Parallel,
    /// Resident together, generations queue. The CPU-only
    /// default: two generations split the same cores and both
    /// crawl, so RAM fitting is not enough to run in parallel.
    Serialized,
    /// Evict these loaded models, then load what is missing.
    /// The caller unloads them (through Admission::Evict
    /// bookkeeping) and retries.
    Swap { evict: Vec<String> },
    /// Cannot run even alone. `closest` names the nearest
    /// combination that would fit, in plain words.
    Refuse {
        reason: String,
        closest: Option<String>,
    },
}

/// Plan how `want` runs given what is loaded and the budget.
/// `want[0]` is the primary mission; it stays resident when
/// it fits at all. Pure: same inputs, same plan.
pub fn plan(
    want: &[MissionNeed],
    loaded: &[LoadedInfo],
    budget: &RamBudget,
    snapshot: &MemorySnapshot,
    cpu_threads: u32,
) -> Plan {
    let _ = snapshot;
    if want.is_empty() {
        return Plan::Serialized;
    }
    // One entry per distinct model; two missions on one model
    // need it resident once.
    let mut models: Vec<&MissionNeed> = Vec::new();
    for need in want {
        if !models.iter().any(|m| m.model == need.model) {
            models.push(need);
        }
    }
    let usable = budget.usable_bytes;
    for need in &models {
        if need.ram_bytes > usable {
            let smaller = [2048u32, 1024]
                .into_iter()
                .find(|ctx| *ctx < need.context_tokens)
                .map(|ctx| {
                    format!(
                        "mission '{}' at context {ctx}, or a smaller quant of '{}'",
                        need.mission, need.model
                    )
                });
            return Plan::Refuse {
                reason: format!(
                    "model '{}' needs about {} of RAM at context {}, \
                     but only {} is usable on this PC",
                    need.model,
                    gib(need.ram_bytes),
                    need.context_tokens,
                    gib(usable)
                ),
                closest: smaller.or_else(|| Some(format!("a smaller quant of '{}'", need.model))),
            };
        }
    }
    let want_bytes: u64 = models.iter().map(|m| m.ram_bytes).sum();
    let loaded_bytes: u64 = loaded.iter().map(|l| l.ram_bytes).sum();
    let missing_bytes: u64 = models
        .iter()
        .filter(|m| !loaded.iter().any(|l| l.model == m.model))
        .map(|m| m.ram_bytes)
        .sum();
    if loaded_bytes.saturating_add(missing_bytes) <= usable {
        return if can_parallel(&models, cpu_threads) {
            Plan::Parallel
        } else {
            Plan::Serialized
        };
    }
    // Swap: evict idle loaded models until the wanted set
    // fits. Order: models nobody wants first, then wanted
    // non-primary models, the primary last; within a group,
    // older loads before fresh ones (hysteresis), larger
    // first at the same age so fewer evictions free enough.
    let primary = &models[0].model;
    let mut candidates: Vec<&LoadedInfo> = loaded.iter().filter(|l| !l.running).collect();
    candidates.sort_by(|a, b| {
        rank(a, &models, primary)
            .cmp(&rank(b, &models, primary))
            .then(b.loaded_age_secs.cmp(&a.loaded_age_secs))
            .then(b.ram_bytes.cmp(&a.ram_bytes))
    });
    let mut evict: Vec<String> = Vec::new();
    let mut resident = loaded_bytes;
    for candidate in candidates {
        if resident.saturating_add(missing_bytes) <= usable {
            break;
        }
        // Evicting a wanted model frees its bytes now; it is
        // reloaded later, so it also joins the missing set.
        // Net gain is zero unless it is the primary being
        // swapped out for a specialist, which is the floor
        // tier flow: one resident at a time.
        let wanted = models.iter().any(|m| m.model == candidate.model);
        evict.push(candidate.model.clone());
        resident = resident.saturating_sub(candidate.ram_bytes);
        if wanted {
            // After this eviction the resident set is the
            // other wanted models plus whatever stays; the
            // specialist fits when it fits alone with the
            // models that remain.
            let remaining_want: u64 = models
                .iter()
                .filter(|m| {
                    m.model != candidate.model
                        && loaded.iter().any(|l| l.model == m.model)
                        && !evict.contains(&m.model)
                })
                .map(|m| m.ram_bytes)
                .sum();
            if resident.max(remaining_want).saturating_add(missing_bytes) <= usable
                || missing_bytes <= usable && resident <= usable.saturating_sub(missing_bytes)
            {
                break;
            }
        }
    }
    if resident.saturating_add(missing_bytes) <= usable || !evict.is_empty() {
        // Even when the full set cannot be resident at once,
        // each model fits alone (checked above), so swapping
        // one in at a time always works. That is Serialized
        // execution with reloads, never an OOM.
        return Plan::Swap { evict };
    }
    Plan::Refuse {
        reason: format!(
            "the wanted models need about {} together, but only {} is usable \
             and nothing idle can be evicted",
            gib(want_bytes),
            gib(usable)
        ),
        closest: Some(format!("mission '{}' on its own", want[0].mission)),
    }
}

fn rank(info: &LoadedInfo, models: &[&MissionNeed], primary: &str) -> u8 {
    if info.model == primary {
        2
    } else if models.iter().any(|m| m.model == info.model) {
        1
    } else {
        0
    }
}

fn can_parallel(models: &[&MissionNeed], cpu_threads: u32) -> bool {
    if models.len() < 2 {
        return false;
    }
    // Embeddings beside one generation is the exception.
    let generations: Vec<&&MissionNeed> = models.iter().filter(|m| !m.embeddings).collect();
    if generations.len() <= 1 {
        return true;
    }
    if generations.iter().any(|m| m.gpu) {
        return true;
    }
    if cpu_threads == 0 || generations.iter().any(|m| m.threads == 0) {
        return false;
    }
    generations.iter().map(|m| m.threads).sum::<u32>() <= cpu_threads
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// The synthetic tool offered to a primary mission. Rendered
/// and parsed through the existing tool-call path; only the
/// router executes it, after validation.
pub fn delegate_tool(targets: &[String]) -> ToolDefinition {
    ToolDefinition {
        kind: "function".to_string(),
        function: FunctionDefinition {
            name: "delegate".to_string(),
            description: Some(format!(
                "Hand a subtask to a specialist mission and get its answer back. \
                 Allowed missions: {}. Use it when the request needs that \
                 specialist; otherwise answer yourself.",
                targets.join(", ")
            )),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "mission": {"type": "string", "enum": targets},
                    "task": {"type": "string"},
                    "context_summary": {"type": "string"}
                },
                "required": ["mission", "task"]
            })),
        },
    }
}

/// One validated delegation ask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegateCall {
    pub mission: String,
    pub task: String,
    pub context_summary: String,
}

/// Guardrails for one user request, shared across its whole
/// delegation tree. None of these are left to the model.
#[derive(Debug)]
pub struct DelegationGuard {
    pub max_depth: u32,
    pub max_fan_out: u32,
    pub token_budget: u32,
    pub deadline: Instant,
    pub cancellation: CancellationToken,
    used_fan_out: u32,
    used_tokens: u32,
    seen: HashSet<(String, u64)>,
}

impl DelegationGuard {
    /// Depth 2, fan-out 4, per the design. Budgets are the
    /// caller's: total generated tokens and wall clock for
    /// the whole request, children included.
    pub fn new(token_budget: u32, wall_clock: Duration, cancellation: CancellationToken) -> Self {
        Self {
            max_depth: 2,
            max_fan_out: 4,
            token_budget,
            deadline: Instant::now() + wall_clock,
            cancellation,
            used_fan_out: 0,
            used_tokens: 0,
            seen: HashSet::new(),
        }
    }

    pub fn used_tokens(&self) -> u32 {
        self.used_tokens
    }

    pub fn used_fan_out(&self) -> u32 {
        self.used_fan_out
    }

    /// Charge generated tokens against the shared budget.
    pub fn charge_tokens(&mut self, tokens: u32) {
        self.used_tokens = self.used_tokens.saturating_add(tokens);
    }

    /// Tokens left for the next generation, capped by `want`.
    pub fn tokens_left(&self, want: u32) -> u32 {
        want.min(self.token_budget.saturating_sub(self.used_tokens))
    }

    /// Validate one delegate call from `from_mission` at
    /// `depth` (the primary is depth 0). On success the call
    /// is counted and loop-marked; on failure the error text
    /// goes back to the primary as a tool error, and nothing
    /// runs. Failed validation still counts against fan-out
    /// once the call was well formed enough to name a target,
    /// so a model cannot retry forever.
    pub fn validate(
        &mut self,
        from_mission: &str,
        can_delegate_to: &[String],
        depth: u32,
        call: &ToolCall,
    ) -> Result<DelegateCall, String> {
        if self.cancellation.is_cancelled() {
            return Err("delegation refused: the request was cancelled".to_string());
        }
        if Instant::now() >= self.deadline {
            return Err("delegation refused: the request time budget is used up".to_string());
        }
        if self.used_tokens >= self.token_budget {
            return Err("delegation refused: the request token budget is used up".to_string());
        }
        if depth >= self.max_depth {
            return Err(format!(
                "delegation refused: maximum delegation depth {} reached",
                self.max_depth
            ));
        }
        if can_delegate_to.is_empty() {
            return Err(format!(
                "delegation refused: mission '{from_mission}' cannot delegate"
            ));
        }
        let mission = call
            .arguments
            .get("mission")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let task = call
            .arguments
            .get("task")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let context_summary = call
            .arguments
            .get("context_summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if mission.is_empty() || task.is_empty() {
            return Err(
                "delegation refused: delegate needs a mission and a non-empty task".to_string(),
            );
        }
        self.used_fan_out += 1;
        if self.used_fan_out > self.max_fan_out {
            return Err(format!(
                "delegation refused: at most {} delegations per request",
                self.max_fan_out
            ));
        }
        if mission == from_mission {
            return Err("delegation refused: a mission cannot delegate to itself".to_string());
        }
        if !can_delegate_to.iter().any(|t| t == &mission) {
            return Err(format!(
                "delegation refused: mission '{from_mission}' may only delegate to {}",
                can_delegate_to.join(", ")
            ));
        }
        let mark = (mission.clone(), task_hash(&task));
        if !self.seen.insert(mark) {
            return Err(format!(
                "delegation refused: this exact task was already delegated to '{mission}'"
            ));
        }
        Ok(DelegateCall {
            mission,
            task,
            context_summary,
        })
    }
}

fn task_hash(task: &str) -> u64 {
    // FNV-1a over the normalised task text.
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in task.trim().to_lowercase().bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use falcon_core::config::MemoryConfig;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn budget(total_gib: u64) -> (RamBudget, MemorySnapshot) {
        let snapshot = MemorySnapshot {
            total_ram_bytes: total_gib * GIB,
            available_ram_bytes: total_gib * GIB,
            total_vram_bytes: Some(0),
        };
        (
            RamBudget::from_snapshot(&snapshot, &MemoryConfig::default()),
            snapshot,
        )
    }

    fn need(mission: &str, model: &str, ram_gib: f64) -> MissionNeed {
        MissionNeed {
            mission: mission.to_string(),
            model: model.to_string(),
            ram_bytes: (ram_gib * GIB as f64) as u64,
            context_tokens: 4096,
            threads: 0,
            gpu: false,
            embeddings: false,
        }
    }

    fn loaded(model: &str, ram_gib: f64) -> LoadedInfo {
        LoadedInfo {
            model: model.to_string(),
            ram_bytes: (ram_gib * GIB as f64) as u64,
            running: false,
            loaded_age_secs: 3600,
        }
    }

    #[test]
    fn floor_tier_4gb_swaps_never_parallels() {
        let (budget, snap) = budget(4);
        // Usable is about 3 GiB after headroom. Two 2 GiB
        // models cannot be resident together.
        let want = vec![need("chat", "a", 2.0), need("code", "b", 2.0)];
        let got = plan(&want, &[loaded("a", 2.0)], &budget, &snap, 2);
        assert_eq!(
            got,
            Plan::Swap {
                evict: vec!["a".to_string()]
            }
        );
        // One small model alone serialises trivially.
        let got = plan(&want[..1], &[loaded("a", 2.0)], &budget, &snap, 2);
        assert_eq!(got, Plan::Serialized);
        // A model that does not fit alone is refused with a
        // closest alternative, never planned into an OOM.
        let big = vec![need("chat", "huge", 6.0)];
        match plan(&big, &[], &budget, &snap, 2) {
            Plan::Refuse { reason, closest } => {
                assert!(reason.contains("huge"), "{reason}");
                assert!(closest.unwrap().contains("context 2048"));
            }
            other => panic!("expected Refuse, got {other:?}"),
        }
    }

    #[test]
    fn tier_8gb_resident_but_serialized_on_cpu() {
        let (budget, snap) = budget(8);
        let want = vec![need("chat", "a", 2.0), need("code", "b", 2.5)];
        // Both fit resident; CPU-only with unknown threads
        // serialises instead of splitting cores.
        assert_eq!(
            plan(&want, &[loaded("a", 2.0)], &budget, &snap, 4),
            Plan::Serialized
        );
        // Known thread budgets that divide cleanly may run
        // in parallel.
        let mut threaded = want.clone();
        threaded[0].threads = 2;
        threaded[1].threads = 2;
        assert_eq!(
            plan(&threaded, &[loaded("a", 2.0)], &budget, &snap, 4),
            Plan::Parallel
        );
        // Oversubscribed threads serialise again.
        threaded[1].threads = 4;
        assert_eq!(
            plan(&threaded, &[loaded("a", 2.0)], &budget, &snap, 4),
            Plan::Serialized
        );
    }

    #[test]
    fn tier_16gb_gpu_and_embeddings_may_parallel() {
        let (budget, snap) = budget(16);
        let mut want = vec![need("chat", "a", 4.0), need("code", "b", 4.0)];
        want[1].gpu = true;
        assert_eq!(plan(&want, &[], &budget, &snap, 8), Plan::Parallel);
        let mut want = vec![need("chat", "a", 4.0), need("embed", "e", 0.5)];
        want[1].embeddings = true;
        assert_eq!(plan(&want, &[], &budget, &snap, 8), Plan::Parallel);
        // Same model for two missions counts once.
        let want = vec![need("chat", "a", 4.0), need("code", "a", 4.0)];
        assert_eq!(
            plan(&want, &[loaded("a", 4.0)], &budget, &snap, 8),
            Plan::Serialized
        );
    }

    #[test]
    fn swap_evicts_unwanted_before_primary_and_fresh_last() {
        let (budget, snap) = budget(8);
        let want = vec![need("chat", "a", 2.0), need("code", "b", 2.0)];
        let mut fresh = loaded("stale-fresh", 3.0);
        fresh.loaded_age_secs = 5;
        let resident = vec![loaded("a", 2.0), loaded("old", 3.0), fresh];
        // Evicting the old unwanted model frees enough; the
        // primary and the fresh load stay.
        assert_eq!(
            plan(&want, &resident, &budget, &snap, 4),
            Plan::Swap {
                evict: vec!["old".to_string()]
            }
        );
        // A running model is never evicted.
        let mut running = loaded("old", 4.0);
        running.running = true;
        let resident = vec![loaded("a", 2.0), running];
        match plan(&want, &resident, &budget, &snap, 4) {
            Plan::Swap { evict } => assert!(!evict.contains(&"old".to_string())),
            other => panic!("expected Swap, got {other:?}"),
        }
    }

    fn call(mission: &str, task: &str) -> ToolCall {
        ToolCall {
            name: "delegate".to_string(),
            arguments: serde_json::json!({"mission": mission, "task": task}),
        }
    }

    fn guard() -> DelegationGuard {
        DelegationGuard::new(1000, Duration::from_secs(60), CancellationToken::new())
    }

    #[test]
    fn guard_validates_targets_depth_fanout_and_loops() {
        let targets = vec!["code".to_string()];
        let mut g = guard();
        assert!(
            g.validate("chat", &targets, 0, &call("code", "write f"))
                .is_ok()
        );
        // Loop: same mission and task again.
        let err = g
            .validate("chat", &targets, 0, &call("code", "write f"))
            .unwrap_err();
        assert!(err.contains("already delegated"), "{err}");
        // Unknown and self targets are refused, not executed.
        assert!(g.validate("chat", &targets, 0, &call("nope", "x")).is_err());
        assert!(g.validate("chat", &targets, 0, &call("chat", "x")).is_err());
        // Empty allowlist and empty task.
        assert!(g.validate("chat", &[], 0, &call("code", "x")).is_err());
        assert!(
            g.validate("chat", &targets, 0, &call("code", "  "))
                .is_err()
        );
        // Depth cap.
        let mut g = guard();
        assert!(g.validate("code", &targets, 2, &call("code", "x")).is_err());
        // Fan-out cap: four distinct tasks pass, fifth fails.
        let mut g = guard();
        for i in 0..4 {
            assert!(
                g.validate("chat", &targets, 0, &call("code", &format!("task {i}")))
                    .is_ok()
            );
        }
        let err = g
            .validate("chat", &targets, 0, &call("code", "task 5"))
            .unwrap_err();
        assert!(err.contains("at most 4"), "{err}");
    }

    #[test]
    fn guard_budgets_and_cancellation() {
        let targets = vec!["code".to_string()];
        let mut g = guard();
        g.charge_tokens(1000);
        assert!(g.validate("chat", &targets, 0, &call("code", "x")).is_err());
        assert_eq!(g.tokens_left(500), 0);
        let token = CancellationToken::cancelled();
        let mut g = DelegationGuard::new(1000, Duration::from_secs(60), token);
        let err = g
            .validate("chat", &targets, 0, &call("code", "x"))
            .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        let mut g = DelegationGuard::new(1000, Duration::from_millis(0), CancellationToken::new());
        std::thread::sleep(Duration::from_millis(2));
        assert!(g.validate("chat", &targets, 0, &call("code", "x")).is_err());
    }
}
