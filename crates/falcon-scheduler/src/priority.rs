//! Workload priority and aging.
//!
//! Priority picks which queued workload goes first. Aging stops a
//! low-priority workload waiting forever behind newer high-priority
//! work: every `aging_interval` of waiting adds one effective
//! level, and after `floor` the workload sits at the priority
//! floor (Critical) and is admitted before newer work at any lower
//! base priority. The floor is the starvation guarantee: a
//! workload that has waited that long cannot be passed over again.

use std::time::Duration;

/// Base priority of a workload. Ordered Low < Normal < High <
/// Critical, so a plain comparison picks the more urgent work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Priority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3,
}

impl Priority {
    pub fn level(self) -> u8 {
        self as u8
    }
}

impl Default for Priority {
    fn default() -> Self {
        Self::Normal
    }
}

/// Aging configuration. Defaults: one level per 10 seconds of
/// waiting, priority floor after 60 seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgingConfig {
    /// Waiting this long adds one effective priority level.
    pub aging_interval: Duration,
    /// Waiting this long puts the workload at the priority floor
    /// (Critical), whatever its base priority was.
    pub floor: Duration,
}

impl Default for AgingConfig {
    fn default() -> Self {
        Self {
            aging_interval: Duration::from_secs(10),
            floor: Duration::from_secs(60),
        }
    }
}

/// Effective priority level (0-3) of a workload that has waited
/// `waited`, given its base priority and the aging config.
pub fn effective_level(priority: Priority, waited: Duration, aging: &AgingConfig) -> u8 {
    if waited >= aging.floor {
        return Priority::Critical.level();
    }
    let bonus = (waited.as_secs() / aging.aging_interval.as_secs().max(1)) as u8;
    priority
        .level()
        .saturating_add(bonus)
        .min(Priority::Critical.level())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_workload_keeps_its_base_priority() {
        let aging = AgingConfig::default();
        assert_eq!(
            effective_level(Priority::Normal, Duration::from_secs(0), &aging),
            1
        );
        assert_eq!(
            effective_level(Priority::Low, Duration::from_secs(9), &aging),
            0
        );
    }

    #[test]
    fn waiting_adds_one_level_per_interval() {
        let aging = AgingConfig::default();
        assert_eq!(
            effective_level(Priority::Low, Duration::from_secs(10), &aging),
            1
        );
        assert_eq!(
            effective_level(Priority::Low, Duration::from_secs(25), &aging),
            2
        );
        // Capped at Critical, never above it.
        assert_eq!(
            effective_level(Priority::High, Duration::from_secs(50), &aging),
            3
        );
    }

    #[test]
    fn floor_puts_any_workload_at_critical() {
        let aging = AgingConfig::default();
        assert_eq!(
            effective_level(Priority::Low, Duration::from_secs(60), &aging),
            3
        );
        assert_eq!(
            effective_level(Priority::Low, Duration::from_secs(600), &aging),
            3
        );
    }
}
