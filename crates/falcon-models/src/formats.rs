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

/// Identify a model file's format by reading its first bytes.
/// A missing file is an I/O error; an unknown magic is an error
/// naming the file, never a silent guess.
pub fn identify(path: &Path) -> Result<ModelFormat> {
    let mut file = File::open(path).map_err(|e| FalconError::Io {
        path: Some(path.to_path_buf()),
        source: e,
    })?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            FalconError::Internal(format!(
                "file '{}' is too small to be a model",
                path.display()
            ))
        } else {
            FalconError::Io {
                path: Some(path.to_path_buf()),
                source: e,
            }
        }
    })?;
    if magic == GGUF_MAGIC {
        Ok(ModelFormat::Gguf)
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
    fn missing_file_is_an_io_error() {
        let err = identify(Path::new("/no/such/model.gguf")).unwrap_err();
        assert!(matches!(err, FalconError::Io { .. }));
    }
}
