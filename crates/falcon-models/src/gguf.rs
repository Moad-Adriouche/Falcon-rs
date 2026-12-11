//! GGUF header reading, wrapped around `gguf-rs-lib` (metadata
//! only, no inference). Only what the file reliably provides is
//! returned; anything missing comes back as `None`.

use std::path::Path;

use falcon_core::{FalconError, Result};
use gguf_rs_lib::format::metadata::MetadataValue;
use gguf_rs_lib::reader::file_reader::open_gguf_file;

/// What the GGUF header says. All metadata fields are optional:
/// a file that parses but lacks a key is still a valid model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufInfo {
    pub version: u32,
    pub tensor_count: u64,
    pub architecture: Option<String>,
    /// e.g. `llama.context_length`, in tokens.
    pub context_length: Option<u32>,
    /// e.g. `llama.block_count`: transformer layers in the model.
    /// Needed for GPU offload math (layers offloaded / layers
    /// total); `None` when the header does not carry it.
    pub layer_count: Option<u32>,
    /// e.g. `{arch}.attention.head_count_kv`: KV heads per layer.
    /// Needed for the KV cache size per token; `None` when the
    /// header does not carry it.
    pub kv_head_count: Option<u32>,
    /// e.g. `{arch}.attention.head_count`: query heads per layer.
    /// Only used to derive the head dimension when the header
    /// omits `key_length`; `None` when the header lacks it.
    pub head_count: Option<u32>,
    /// e.g. `{arch}.embedding_length`: hidden size. Only used to
    /// derive the head dimension when the header omits
    /// `key_length`; `None` when the header lacks it.
    pub embedding_length: Option<u32>,
    /// e.g. `{arch}.attention.key_length`: head dimension. Most
    /// GGUF files omit it; the reader then derives it as
    /// `embedding_length / head_count` instead. `None` when the
    /// header carries neither it nor the two fields the
    /// derivation needs.
    pub key_length: Option<u32>,
    /// Raw `general.file_type` value, when present.
    pub file_type: Option<u32>,
    /// Human label for `file_type`, when the value is a known one.
    pub quantization: Option<String>,
    pub name: Option<String>,
}

/// Read a GGUF header. A missing file is an I/O error; a file that
/// is not GGUF (or is truncated) is an error naming the cause.
/// Never panics on bad input.
pub fn read_gguf_header(path: &Path) -> Result<GgufInfo> {
    let reader = open_gguf_file(path).map_err(|e| match e {
        gguf_rs_lib::GGUFError::Io(io) => FalconError::Io {
            path: Some(path.to_path_buf()),
            source: io,
        },
        other => FalconError::Internal(format!(
            "failed to read GGUF header of '{}': {other}",
            path.display()
        )),
    })?;
    let header = reader.header();
    let metadata = reader.metadata();
    let architecture = metadata
        .get_string("general.architecture")
        .map(str::to_string);
    let context_length = architecture.as_ref().and_then(|arch| {
        metadata
            .get(&format!("{arch}.context_length"))
            .and_then(as_u32)
    });
    let layer_count = architecture.as_ref().and_then(|arch| {
        metadata
            .get(&format!("{arch}.block_count"))
            .and_then(as_u32)
    });
    let kv_head_count = architecture.as_ref().and_then(|arch| {
        metadata
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(as_u32)
    });
    let head_count = architecture.as_ref().and_then(|arch| {
        metadata
            .get(&format!("{arch}.attention.head_count"))
            .and_then(as_u32)
    });
    let embedding_length = architecture.as_ref().and_then(|arch| {
        metadata
            .get(&format!("{arch}.embedding_length"))
            .and_then(as_u32)
    });
    let key_length = architecture.as_ref().and_then(|arch| {
        metadata
            .get(&format!("{arch}.attention.key_length"))
            .and_then(as_u32)
    });
    let file_type = metadata.get("general.file_type").and_then(as_u32);
    Ok(GgufInfo {
        version: header.version,
        tensor_count: header.tensor_count,
        architecture,
        context_length,
        layer_count,
        kv_head_count,
        head_count,
        embedding_length,
        key_length,
        file_type,
        quantization: file_type.and_then(file_type_label),
        name: metadata.get_string("general.name").map(str::to_string),
    })
}

/// Read a metadata value as a u32, accepting the integer widths a
/// GGUF file may use for it.
fn as_u32(value: &MetadataValue) -> Option<u32> {
    match value {
        MetadataValue::U8(v) => Some(u32::from(*v)),
        MetadataValue::U16(v) => Some(u32::from(*v)),
        MetadataValue::U32(v) => Some(*v),
        MetadataValue::U64(v) => u32::try_from(*v).ok(),
        MetadataValue::I32(v) => u32::try_from(*v).ok(),
        MetadataValue::I64(v) => u32::try_from(*v).ok(),
        _ => None,
    }
}

/// Labels for the `general.file_type` values llama.cpp defines
/// (`llama_ftype` in llama.h). Unknown or removed values (4, 5, 6,
/// 33-35) map to `None`, never to a guessed label.
fn file_type_label(file_type: u32) -> Option<String> {
    let label = match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        _ => return None,
    };
    Some(label.to_string())
}

/// Build a minimal valid GGUF v3 byte sequence in memory, for
/// parser tests. This is a synthetic fixture, not a model: zero
/// tensors, only the metadata keys the caller passes in.
#[cfg(test)]
pub(crate) fn synthetic_gguf(metadata: &[(&str, MetadataValue)]) -> Vec<u8> {
    use gguf_rs_lib::prelude::{GGUF_MAGIC, GGUF_VERSION};

    let mut data = Vec::new();
    data.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    data.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());
    data.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        data.extend_from_slice(&(key.len() as u64).to_le_bytes());
        data.extend_from_slice(key.as_bytes());
        let (type_code, mut encoded): (u32, Vec<u8>) = match value {
            MetadataValue::String(s) => {
                let mut v = (s.len() as u64).to_le_bytes().to_vec();
                v.extend_from_slice(s.as_bytes());
                (8, v)
            }
            MetadataValue::U32(n) => (4, n.to_le_bytes().to_vec()),
            _ => unimplemented!("fixture only supports string/u32 values"),
        };
        data.extend_from_slice(&type_code.to_le_bytes());
        data.append(&mut encoded);
    }
    while data.len() % 32 != 0 {
        data.push(0);
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_rs_lib::format::metadata::MetadataValue;
    use std::io::Write;

    fn write_fixture(bytes: &[u8]) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(bytes).unwrap();
        file
    }

    #[test]
    fn synthetic_header_parses() {
        let bytes = synthetic_gguf(&[
            (
                "general.architecture",
                MetadataValue::String("llama".into()),
            ),
            ("llama.context_length", MetadataValue::U32(4096)),
            ("llama.block_count", MetadataValue::U32(32)),
            ("llama.attention.head_count_kv", MetadataValue::U32(4)),
            ("llama.attention.head_count", MetadataValue::U32(32)),
            ("llama.embedding_length", MetadataValue::U32(4096)),
            ("general.file_type", MetadataValue::U32(15)),
            ("general.name", MetadataValue::String("test-1b".into())),
        ]);
        let file = write_fixture(&bytes);
        let info = read_gguf_header(file.path()).unwrap();
        assert_eq!(info.version, 3);
        assert_eq!(info.tensor_count, 0);
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert_eq!(info.context_length, Some(4096));
        assert_eq!(info.layer_count, Some(32));
        assert_eq!(info.kv_head_count, Some(4));
        assert_eq!(info.head_count, Some(32));
        assert_eq!(info.embedding_length, Some(4096));
        // Most files omit key_length; the reader leaves it None
        // and callers derive the head dimension instead.
        assert_eq!(info.key_length, None);
        assert_eq!(info.file_type, Some(15));
        assert_eq!(info.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(info.name.as_deref(), Some("test-1b"));
    }

    #[test]
    fn file_type_labels_match_llama_cpp() {
        // Values from llama_ftype in llama.h; 15 is Q4_K_M, not Q5_K_S.
        assert_eq!(file_type_label(0).as_deref(), Some("F32"));
        assert_eq!(file_type_label(2).as_deref(), Some("Q4_0"));
        assert_eq!(file_type_label(7).as_deref(), Some("Q8_0"));
        assert_eq!(file_type_label(8).as_deref(), Some("Q5_0"));
        assert_eq!(file_type_label(14).as_deref(), Some("Q4_K_S"));
        assert_eq!(file_type_label(15).as_deref(), Some("Q4_K_M"));
        assert_eq!(file_type_label(16).as_deref(), Some("Q5_K_S"));
        assert_eq!(file_type_label(18).as_deref(), Some("Q6_K"));
        assert_eq!(file_type_label(32).as_deref(), Some("BF16"));
        // Removed values have no label.
        assert_eq!(file_type_label(4), None);
        assert_eq!(file_type_label(5), None);
        assert_eq!(file_type_label(6), None);
        assert_eq!(file_type_label(33), None);
        assert_eq!(file_type_label(99), None);
    }

    #[test]
    fn missing_keys_are_none_not_an_error() {
        let bytes = synthetic_gguf(&[]);
        let file = write_fixture(&bytes);
        let info = read_gguf_header(file.path()).unwrap();
        assert_eq!(info.architecture, None);
        assert_eq!(info.context_length, None);
        assert_eq!(info.layer_count, None);
        assert_eq!(info.kv_head_count, None);
        assert_eq!(info.head_count, None);
        assert_eq!(info.embedding_length, None);
        assert_eq!(info.key_length, None);
        assert_eq!(info.quantization, None);
    }

    #[test]
    fn non_gguf_file_is_an_error() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"not a gguf file at all").unwrap();
        assert!(read_gguf_header(file.path()).is_err());
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let err = read_gguf_header(Path::new("/no/such/model.gguf")).unwrap_err();
        assert!(matches!(err, FalconError::Io { .. }));
    }

    #[test]
    fn unknown_file_type_has_no_label() {
        assert_eq!(file_type_label(999), None);
        assert_eq!(file_type_label(0).as_deref(), Some("F32"));
    }
}
