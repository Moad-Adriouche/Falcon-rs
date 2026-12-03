//! Model metadata: what a file reliably says about itself.
//! Size always; header fields only when the file has them.

use std::path::{Path, PathBuf};

use falcon_backends::ModelFormat;
use falcon_core::{FalconError, Result};

use crate::formats::identify;
use crate::gguf::read_gguf_header;

/// Metadata for one model file. `architecture`, `quantization`,
/// `context_length` and `layer_count` are `None` when the header
/// does not carry them, not when the file is broken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMetadata {
    pub path: PathBuf,
    /// File stem, e.g. `qwen2-1.5b-instruct-q4_k_m`.
    pub name: String,
    pub format: ModelFormat,
    pub size_bytes: u64,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub context_length: Option<u32>,
    /// Transformer layers (`{arch}.block_count`), when known.
    pub layer_count: Option<u32>,
}

/// Read metadata for a model file: format from magic bytes, size
/// from the filesystem, the rest from the GGUF header.
pub fn read_metadata(path: &Path) -> Result<ModelMetadata> {
    let format = identify(path)?;
    let size_bytes = std::fs::metadata(path)
        .map_err(|e| FalconError::Io {
            path: Some(path.to_path_buf()),
            source: e,
        })?
        .len();
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            FalconError::Internal(format!("file '{}' has no usable name", path.display()))
        })?
        .to_string();
    let (architecture, quantization, context_length, layer_count) = match format {
        ModelFormat::Gguf => {
            let info = read_gguf_header(path)?;
            (
                info.architecture,
                info.quantization,
                info.context_length,
                info.layer_count,
            )
        }
    };
    Ok(ModelMetadata {
        path: path.to_path_buf(),
        name,
        format,
        size_bytes,
        architecture,
        quantization,
        context_length,
        layer_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::synthetic_gguf;
    use gguf_rs_lib::format::metadata::MetadataValue;
    use std::io::Write;

    #[test]
    fn metadata_from_synthetic_gguf() {
        let bytes = synthetic_gguf(&[
            (
                "general.architecture",
                MetadataValue::String("llama".into()),
            ),
            ("llama.context_length", MetadataValue::U32(8192)),
            ("general.file_type", MetadataValue::U32(18)),
        ]);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        let meta = read_metadata(file.path()).unwrap();
        assert_eq!(meta.format, ModelFormat::Gguf);
        assert_eq!(meta.size_bytes, bytes.len() as u64);
        assert_eq!(meta.architecture.as_deref(), Some("llama"));
        assert_eq!(meta.quantization.as_deref(), Some("Q6_K"));
        assert_eq!(meta.context_length, Some(8192));
    }

    #[test]
    fn non_model_file_has_no_metadata() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"hello").unwrap();
        assert!(read_metadata(file.path()).is_err());
    }
}
