//! Model format identification from magic bytes, not file names.
//! GGUF now; other formats get a new arm here when a backend
//! supports them.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use falcon_backends::ModelFormat;
use falcon_core::{FalconError, Result};

/// The GGUF magic: the ASCII bytes `GGUF`.
const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Plain refusal for SafeTensors, shared by import, pull and
/// registration so every surface says the same thing. FALCON
/// runs GGUF only; a SafeTensors file is not a broken GGUF and
/// must not be reported as one.
pub fn safetensors_refusal(path: &Path) -> FalconError {
    FalconError::InvalidRequest(format!(
        "'{}' is a SafeTensors model, which FALCON does not run yet. \
         FALCON runs GGUF models: download the GGUF version of this \
         model, or convert the SafeTensors file to GGUF first, then \
         import the .gguf file.",
        path.display()
    ))
}

/// True when a path names a SafeTensors file. The extension is
/// checked before any bytes are read, so even a truncated or
/// renamed-header file gets the plain refusal above.
pub fn is_safetensors_name(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
}

/// True when the first bytes have the SafeTensors shape: an
/// 8-byte little-endian header length, then a JSON object. The
/// length must be plausible for the file, so random binary data
/// that happens to start with a brace is not mislabelled.
fn looks_like_safetensors(path: &Path, head: &[u8]) -> bool {
    if head.len() < 9 || head[8] != b'{' {
        return false;
    }
    let header_len = u64::from_le_bytes(head[..8].try_into().unwrap_or([0; 8]));
    if header_len == 0 || header_len > 100 * 1024 * 1024 {
        return false;
    }
    std::fs::metadata(path)
        .map(|m| m.len() >= 8 + header_len)
        .unwrap_or(false)
}

/// Identify a model file's format by reading its first bytes.
/// A missing file is an I/O error; an unknown magic is an error
/// naming the file, never a silent guess. SafeTensors, by name
/// or by header shape, gets its own plain refusal.
pub fn identify(path: &Path) -> Result<ModelFormat> {
    if is_safetensors_name(path) {
        return Err(safetensors_refusal(path));
    }
    let mut file = File::open(path).map_err(|e| FalconError::Io {
        path: Some(path.to_path_buf()),
        source: e,
    })?;
    // Nine bytes cover both checks: the 4-byte GGUF magic and
    // the 8-byte SafeTensors header length plus its first JSON
    // byte. A file shorter than the magic is too small either
    // way; one between 4 and 9 bytes can still be GGUF.
    let mut head = [0u8; 9];
    let mut read = 0usize;
    while read < head.len() {
        match file.read(&mut head[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) => {
                return Err(FalconError::Io {
                    path: Some(path.to_path_buf()),
                    source: e,
                });
            }
        }
    }
    if read < 4 {
        return Err(FalconError::Internal(format!(
            "file '{}' is too small to be a model",
            path.display()
        )));
    }
    let magic: [u8; 4] = head[..4].try_into().unwrap_or([0; 4]);
    if magic == GGUF_MAGIC {
        Ok(ModelFormat::Gguf)
    } else if looks_like_safetensors(path, &head[..read]) {
        Err(safetensors_refusal(path))
    } else {
        Err(FalconError::Internal(format!(
            "file '{}' has unknown format (magic bytes {:02x?}, expected GGUF)",
            path.display(),
            magic
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn gguf_magic_is_recognised() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"GGUF").unwrap();
        assert_eq!(identify(file.path()).unwrap(), ModelFormat::Gguf);
    }

    #[test]
    fn other_magic_is_rejected_with_the_bytes_named() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"NOPE").unwrap();
        let err = identify(file.path()).unwrap_err();
        assert!(err.to_string().contains("unknown format"));
    }

    #[test]
    fn empty_file_is_rejected() {
        let file = tempfile::NamedTempFile::new().unwrap();
        assert!(identify(file.path()).is_err());
    }

    #[test]
    fn safetensors_is_refused_plainly_by_name_and_by_header() {
        let dir = tempfile::tempdir().unwrap();
        // By name, whatever the bytes are.
        let by_name = dir.path().join("model.safetensors");
        std::fs::write(&by_name, b"whatever").unwrap();
        let err = identify(&by_name).unwrap_err();
        assert!(err.to_string().contains("SafeTensors"), "{err}");
        assert!(err.to_string().contains("GGUF"), "{err}");
        // By header shape under a neutral name: 8-byte LE header
        // length, then the JSON header.
        let header = br#"{"__metadata__":{}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        let by_header = dir.path().join("weights.bin");
        std::fs::write(&by_header, &bytes).unwrap();
        let err = identify(&by_header).unwrap_err();
        assert!(err.to_string().contains("SafeTensors"), "{err}");
        // A GGUF file is never mislabelled, extension or not.
        let gguf = dir.path().join("model.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        assert_eq!(identify(&gguf).unwrap(), ModelFormat::Gguf);
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let err = identify(Path::new("/no/such/model.gguf")).unwrap_err();
        assert!(matches!(err, FalconError::Io { .. }));
    }
}
