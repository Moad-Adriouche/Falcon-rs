//! Eviction: which loaded models may be unloaded to free memory,
//! and in what order. Pure policy, no side effects: it returns
//! names, and the caller unloads them. Phase 8 (scheduler) calls
//! this when a waiting workload needs room; Phase 7 only defines
//! the policies and tests them.
//!
//! One rule holds for every policy: a Running model is never
//! evicted. Unloading it would break a generation in flight.

use std::time::Instant;

/// How a model is being used right now, from the caller's point of
/// view. `Running` is the only state eviction must never touch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionState {
    /// A generation is running against this model.
    Running,
    /// Loaded and idle.
    Loaded,
    /// Loaded but not used since `last_used`, if set.
    Idle,
}

/// One candidate for eviction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictableModel {
    pub name: String,
    pub state: EvictionState,
    /// RAM the model holds, in bytes.
    pub ram_bytes: u64,
    /// Last time the model generated. `None` means "never used
    /// since load", which counts as oldest.
    pub last_used: Option<Instant>,
}

/// Eviction policy. `Manual` only evicts names the caller lists;
/// the others pick by recency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Only the named models, in the order given.
    Manual,
    /// Idle models only, least recently used first.
    Inactive,
    /// Loaded models, least recently used first. Idle models sort
    /// before merely Loaded ones at the same recency.
    Lru,
    /// Like `Lru`, but only when the caller says memory pressure
    /// is real; without pressure it evicts nothing.
    MemoryPressure { under_pressure: bool },
}

/// Pick models to evict, in eviction order, until at least
/// `bytes_needed` would be freed. Running models are never
/// returned. Names in `only` restrict `Manual`; other policies
/// ignore it.
pub fn select_for_eviction(
    mut candidates: Vec<EvictableModel>,
    policy: EvictionPolicy,
    bytes_needed: u64,
    only: &[&str],
) -> Vec<String> {
    if bytes_needed == 0 {
        return Vec::new();
    }
    match policy {
        EvictionPolicy::Manual => {
            return only
                .iter()
                .filter_map(|name| {
                    candidates
                        .iter()
                        .find(|c| c.name == *name && c.state != EvictionState::Running)
                        .map(|c| c.name.clone())
                })
                .collect();
        }
        EvictionPolicy::MemoryPressure {
            under_pressure: false,
        } => return Vec::new(),
        _ => {}
    }
    // LRU order: never-used first, then oldest use first. Idle
    // sorts before Loaded at the same recency.
    candidates.sort_by(|a, b| {
        let recency = match (a.last_used, b.last_used) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Less,
            (Some(_), None) => std::cmp::Ordering::Greater,
            (Some(x), Some(y)) => x.cmp(&y),
        };
        recency.then_with(|| {
            let rank = |s: EvictionState| match s {
                EvictionState::Idle => 0,
                EvictionState::Loaded => 1,
                EvictionState::Running => 2,
            };
            rank(a.state).cmp(&rank(b.state))
        })
    });
    let mut picked = Vec::new();
    let mut freed: u64 = 0;
    for candidate in candidates {
        if freed >= bytes_needed {
            break;
        }
        if candidate.state == EvictionState::Running {
            continue;
        }
        if policy == EvictionPolicy::Inactive && candidate.state != EvictionState::Idle {
            continue;
        }
        freed = freed.saturating_add(candidate.ram_bytes);
        picked.push(candidate.name);
    }
    picked
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn model(name: &str, state: EvictionState, ram: u64, ago_secs: Option<u64>) -> EvictableModel {
        EvictableModel {
            name: name.to_string(),
            state,
            ram_bytes: ram,
            last_used: ago_secs.map(|s| Instant::now() - Duration::from_secs(s)),
        }
    }

    #[test]
    fn running_models_are_never_evicted() {
        let candidates = vec![
            model("a", EvictionState::Running, 10_000, Some(1000)),
            model("b", EvictionState::Loaded, 100, None),
        ];
        let picked = select_for_eviction(candidates, EvictionPolicy::Lru, 10_000, &[]);
        assert_eq!(picked, vec!["b".to_string()]);
    }

    #[test]
    fn lru_picks_oldest_first_and_stops_when_enough() {
        let candidates = vec![
            model("new", EvictionState::Loaded, 100, Some(10)),
            model("old", EvictionState::Loaded, 100, Some(1000)),
            model("never", EvictionState::Loaded, 100, None),
        ];
        let picked = select_for_eviction(candidates, EvictionPolicy::Lru, 150, &[]);
        assert_eq!(picked, vec!["never".to_string(), "old".to_string()]);
    }

    #[test]
    fn inactive_only_picks_idle_models() {
        let candidates = vec![
            model("idle", EvictionState::Idle, 100, Some(10)),
            model("loaded", EvictionState::Loaded, 100, Some(1000)),
        ];
        let picked = select_for_eviction(candidates, EvictionPolicy::Inactive, 100, &[]);
        assert_eq!(picked, vec!["idle".to_string()]);
    }

    #[test]
    fn memory_pressure_without_pressure_evicts_nothing() {
        let candidates = vec![model("a", EvictionState::Loaded, 100, None)];
        let picked = select_for_eviction(
            candidates,
            EvictionPolicy::MemoryPressure {
                under_pressure: false,
            },
            100,
            &[],
        );
        assert!(picked.is_empty());
    }

    #[test]
    fn manual_only_evicts_named_models() {
        let candidates = vec![
            model("a", EvictionState::Loaded, 100, None),
            model("b", EvictionState::Loaded, 100, None),
        ];
        let picked = select_for_eviction(
            candidates,
            EvictionPolicy::Manual,
            100,
            &["b", "a", "missing"],
        );
        assert_eq!(picked, vec!["b".to_string(), "a".to_string()]);
    }

    #[test]
    fn zero_bytes_needed_evicts_nothing() {
        let candidates = vec![model("a", EvictionState::Loaded, 100, None)];
        assert!(select_for_eviction(candidates, EvictionPolicy::Lru, 0, &[]).is_empty());
    }
}
