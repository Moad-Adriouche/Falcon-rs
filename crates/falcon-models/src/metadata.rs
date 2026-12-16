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
    /// KV heads per layer (`{arch}.attention.head_count_kv`),
    /// when known.
    pub kv_head_count: Option<u32>,
    /// Query heads per layer (`{arch}.attention.head_count`),
    /// when known.
    pub head_count: Option<u32>,
    /// Hidden size (`{arch}.embedding_length`), when known.
    pub embedding_length: Option<u32>,
    /// Head dimension (`{arch}.attention.key_length`), when the
    /// header carries it. Most files omit it; the KV size then
    /// derives it from `embedding_length / head_count`.
    pub key_length: Option<u32>,
}

impl ModelMetadata {
    /// KV cache bytes per context token, from the GGUF header:
    /// one K and one V vector per layer, per KV head, of
    /// `head_dim` F16 values (2 bytes each), times 2 for K and V.
    ///
    /// The head dimension comes from `key_length` when the header
    /// carries it; otherwise it is `embedding_length /
    /// head_count`, which is how llama.cpp derives it for files
    /// that omit the key. `None` when the header lacks any field
    /// the computation needs, so callers fall back to the flat
    /// estimator default instead of guessing.
    ///
    /// Qwen2.5-0.5B: 24 layers x 2 KV heads x 64 dim x 2 bytes
    /// x 2 (K and V) = 12,288 bytes per token, 48 MiB at 4096
    /// context. The old 84 KiB/token figure quoted for this model
    /// was wrong; the header computation replaces it.
    pub fn kv_bytes_per_token(&self) -> Option<u64> {
        let layers = self.layer_count?;
        let kv_heads = self.kv_head_count?;
        let head_dim = match self.key_length {
            Some(dim) => dim,
            None => {
                let embedding = self.embedding_length?;
                let heads = self.head_count?;
                if heads == 0 || embedding % heads != 0 {
                    return None;
                }
                embedding / heads
            }
        };
        Some(
            (layers as u64)
                .saturating_mul(kv_heads as u64)
                .saturating_mul(head_dim as u64)
                .saturating_mul(4),
        )
    }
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
    let (
        architecture,
        quantization,
        context_length,
        layer_count,
        kv_head_count,
        head_count,
        embedding_length,
        key_length,
    ) = match format {
        ModelFormat::Gguf => {
            let info = read_gguf_header(path)?;
            (
                info.architecture,
                info.quantization,
                info.context_length,
                info.layer_count,
                info.kv_head_count,
                info.head_count,
                info.embedding_length,
                info.key_length,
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
        kv_head_count,
        head_count,
        embedding_length,
        key_length,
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

    /// The real Qwen2.5-0.5B header values: 24 layers, 2 KV
    /// heads, 14 query heads, 896 hidden, no key_length key.
    /// The head dimension derives as 896 / 14 = 64, so the KV
    /// figure is 24 x 2 x 64 x 2 bytes x 2 = 12,288 B/token.
    #[test]
    fn kv_bytes_per_token_from_qwen_header() {
        let bytes = synthetic_gguf(&[
            (
                "general.architecture",
                MetadataValue::String("qwen2".into()),
            ),
            ("qwen2.block_count", MetadataValue::U32(24)),
            ("qwen2.attention.head_count_kv", MetadataValue::U32(2)),
            ("qwen2.attention.head_count", MetadataValue::U32(14)),
            ("qwen2.embedding_length", MetadataValue::U32(896)),
            ("general.file_type", MetadataValue::U32(15)),
        ]);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        let meta = read_metadata(file.path()).unwrap();
        assert_eq!(meta.layer_count, Some(24));
        assert_eq!(meta.kv_head_count, Some(2));
        assert_eq!(meta.head_count, Some(14));
        assert_eq!(meta.embedding_length, Some(896));
        assert_eq!(meta.key_length, None);
        assert_eq!(meta.kv_bytes_per_token(), Some(12_288));
    }

    #[test]
    fn kv_bytes_per_token_prefers_key_length() {
        let bytes = synthetic_gguf(&[
            (
                "general.architecture",
                MetadataValue::String("llama".into()),
            ),
            ("llama.block_count", MetadataValue::U32(32)),
            ("llama.attention.head_count_kv", MetadataValue::U32(8)),
            ("llama.attention.key_length", MetadataValue::U32(128)),
        ]);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        let meta = read_metadata(file.path()).unwrap();
        assert_eq!(meta.key_length, Some(128));
        assert_eq!(meta.kv_bytes_per_token(), Some(32 * 8 * 128 * 2 * 2));
    }

    #[test]
    fn kv_bytes_per_token_is_none_without_the_fields() {
        // No KV heads at all: nothing to compute from.
        let bytes = synthetic_gguf(&[
            (
                "general.architecture",
                MetadataValue::String("llama".into()),
            ),
            ("llama.block_count", MetadataValue::U32(32)),
        ]);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        let meta = read_metadata(file.path()).unwrap();
        assert_eq!(meta.kv_bytes_per_token(), None);

        // KV heads present, but the head dimension cannot be
        // derived: embedding size is not divisible by head count.
        let bytes = synthetic_gguf(&[
            (
                "general.architecture",
                MetadataValue::String("llama".into()),
            ),
            ("llama.block_count", MetadataValue::U32(32)),
            ("llama.attention.head_count_kv", MetadataValue::U32(8)),
            ("llama.attention.head_count", MetadataValue::U32(7)),
            ("llama.embedding_length", MetadataValue::U32(100)),
        ]);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        let meta = read_metadata(file.path()).unwrap();
        assert_eq!(meta.kv_bytes_per_token(), None);
    }
}
