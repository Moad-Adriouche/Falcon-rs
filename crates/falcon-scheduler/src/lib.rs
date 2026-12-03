//! `falcon-scheduler`: queues, priorities, leases, borrow and
//! return.
//!
//! The scheduler coordinates workloads against models, backends,
//! and memory. It never runs a generation itself; the engine does
//! that, and the API (Phase 9) will drive the scheduler. One model
//! runs one generation at a time; memory is reserved on admission
//! (Phase 7) and released on return.

pub mod borrow_return;
pub mod priority;
pub mod queue;
pub mod scheduler;
pub mod workload;

pub use borrow_return::{Lease, LeaseBook, LeaseId};
pub use priority::{AgingConfig, Priority, effective_level};
pub use queue::WorkloadQueue;
pub use scheduler::{Admission, Scheduler, SchedulerConfig, SchedulerStatus};
pub use workload::{Workload, WorkloadId, WorkloadOutcome, WorkloadState};
