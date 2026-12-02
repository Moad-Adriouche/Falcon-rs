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
    let file_type = metadata.get("general.file_type").and_then(as_u32);
    Ok(GgufInfo {
        version: header.version,
        tensor_count: header.tensor_count,
        architecture,
        context_length,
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

/// Labels for the `general.file_type` values llama.cpp defines.
/// Unknown values map to `None`, never to a guessed label.
fn file_type_label(file_type: u32) -> Option<String> {
    let label = match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        5 => "Q8_0",
        6 => "Q4_K",
        7 => "Q4_K",
        8 => "Q4_K_M",
        9 => "Q4_K_S",
        10 => "Q5_0",
        11 => "Q5_1",
        12 => "Q5_K",
        13 => "Q5_K",
        14 => "Q5_K_M",
        15 => "Q5_K_S",
        16 => "Q6_K",
        19 => "Q2_K",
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
            ("general.file_type", MetadataValue::U32(8)),
            ("general.name", MetadataValue::String("test-1b".into())),
        ]);
        let file = write_fixture(&bytes);
        let info = read_gguf_header(file.path()).unwrap();
        assert_eq!(info.version, 3);
        assert_eq!(info.tensor_count, 0);
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert_eq!(info.context_length, Some(4096));
        assert_eq!(info.file_type, Some(8));
        assert_eq!(info.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(info.name.as_deref(), Some("test-1b"));
    }

    #[test]
    fn missing_keys_are_none_not_an_error() {
        let bytes = synthetic_gguf(&[]);
        let file = write_fixture(&bytes);
        let info = read_gguf_header(file.path()).unwrap();
        assert_eq!(info.architecture, None);
        assert_eq!(info.context_length, None);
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
