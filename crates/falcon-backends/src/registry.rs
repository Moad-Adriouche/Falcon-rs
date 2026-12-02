//! The backend registry: which backends exist, by id. Selection
//! reads it; nothing else in FALCON constructs a backend directly.

use falcon_core::{FalconError, Result};

use crate::traits::InferenceBackend;
use crate::types::BackendId;

/// Holds every registered backend. Order is registration order.
pub struct BackendRegistry {
    backends: Vec<Box<dyn InferenceBackend>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self {
            backends: Vec::new(),
        }
    }

    /// Register a backend. A second backend with the same id is an
    /// error; the existing one stays registered.
    pub fn register(&mut self, backend: Box<dyn InferenceBackend>) -> Result<()> {
        let id = backend.id();
        if self.backends.iter().any(|b| b.id() == id) {
            return Err(FalconError::Internal(format!(
                "backend '{id}' is already registered"
            )));
        }
        self.backends.push(backend);
        Ok(())
    }

    /// Remove a backend by id. Returns it, or `None` if it was not
    /// registered.
    pub fn unregister(&mut self, id: &BackendId) -> Option<Box<dyn InferenceBackend>> {
        let pos = self.backends.iter().position(|b| &b.id() == id)?;
        Some(self.backends.remove(pos))
    }

    /// Mutable access to a backend, e.g. to load a model through it.
    pub fn get_mut(&mut self, id: &BackendId) -> Option<&mut (dyn InferenceBackend + '_)> {
        for backend in self.backends.iter_mut() {
            if &backend.id() == id {
                return Some(backend.as_mut());
            }
        }
        None
    }

    /// All registered backends, in registration order.
    pub fn backends(&self) -> &[Box<dyn InferenceBackend>] {
        &self.backends
    }

    /// Registered ids, in registration order.
    pub fn ids(&self) -> Vec<BackendId> {
        self.backends.iter().map(|b| b.id()).collect()
    }

    pub fn len(&self) -> usize {
        self.backends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }
}

impl Default for BackendRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{FailingBackend, MockBackend};

    #[test]
    fn register_and_list() {
        let mut registry = BackendRegistry::new();
        assert!(registry.is_empty());
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        registry.register(Box::new(FailingBackend::new())).unwrap();
        assert_eq!(registry.len(), 2);
        assert_eq!(
            registry.ids(),
            vec![BackendId::new("cpu"), BackendId::new("failing")]
        );
    }

    #[test]
    fn duplicate_registration_is_an_error_and_keeps_the_first() {
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let err = registry.register(Box::new(MockBackend::cpu())).unwrap_err();
        assert!(err.to_string().contains("already registered"));
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn unregister_returns_the_backend_and_removes_it() {
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        let removed = registry.unregister(&BackendId::new("cpu"));
        assert!(removed.is_some());
        assert!(registry.is_empty());
        assert!(registry.unregister(&BackendId::new("cpu")).is_none());
    }

    #[test]
    fn get_mut_hands_out_the_backend() {
        let mut registry = BackendRegistry::new();
        registry.register(Box::new(MockBackend::cpu())).unwrap();
        assert!(registry.get_mut(&BackendId::new("cpu")).is_some());
        assert!(registry.get_mut(&BackendId::new("nope")).is_none());
    }
}
