//! Poison-tolerant standard library locks.
//!
//! A panic while a guard is held should not wedge every later
//! request. The protected values in FALCON are plain state, so
//! recovering the guard is safer than cascading the panic.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

static POISON_LOGGED: AtomicBool = AtomicBool::new(false);

fn log_poison_once(kind: &str) {
    if !POISON_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            lock = kind,
            "recovered a poisoned lock; protected state may need review"
        );
    }
}

/// Extension methods for recovering poisoned locks.
pub trait LockRecover<T> {
    /// Lock a mutex, recovering its guard if a prior holder panicked.
    fn lock_recover(&self) -> MutexGuard<'_, T>;
}

impl<T> LockRecover<T> for Mutex<T> {
    fn lock_recover(&self) -> MutexGuard<'_, T> {
        match self.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                log_poison_once("mutex");
                poisoned.into_inner()
            }
        }
    }
}

/// Extension methods for recovering poisoned read/write locks.
pub trait RwLockRecover<T> {
    /// Take a read guard, recovering it if the lock is poisoned.
    fn read_recover(&self) -> RwLockReadGuard<'_, T>;
    /// Take a write guard, recovering it if the lock is poisoned.
    fn write_recover(&self) -> RwLockWriteGuard<'_, T>;
}

impl<T> RwLockRecover<T> for RwLock<T> {
    fn read_recover(&self) -> RwLockReadGuard<'_, T> {
        match self.read() {
            Ok(guard) => guard,
            Err(poisoned) => {
                log_poison_once("rwlock read");
                poisoned.into_inner()
            }
        }
    }

    fn write_recover(&self) -> RwLockWriteGuard<'_, T> {
        match self.write() {
            Ok(guard) => guard,
            Err(poisoned) => {
                log_poison_once("rwlock write");
                poisoned.into_inner()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn mutex_recovers_after_panic_under_guard() {
        let value = Arc::new(Mutex::new(41_u32));
        let copy = Arc::clone(&value);
        let joined = std::thread::spawn(move || {
            let mut guard = copy.lock_recover();
            *guard += 1;
            panic!("test poison");
        })
        .join();
        assert!(joined.is_err());
        assert_eq!(*value.lock_recover(), 42);
    }

    #[test]
    fn rwlock_recovers_after_panic_under_write_guard() {
        let value = Arc::new(RwLock::new(String::from("before")));
        let copy = Arc::clone(&value);
        let joined = std::thread::spawn(move || {
            let mut guard = copy.write_recover();
            *guard = String::from("after");
            panic!("test poison");
        })
        .join();
        assert!(joined.is_err());
        assert_eq!(value.read_recover().as_str(), "after");
        value.write_recover().push('!');
        assert_eq!(value.read_recover().as_str(), "after!");
    }
}
