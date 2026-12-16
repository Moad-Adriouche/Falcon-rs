//! Deterministic parser fuzzing for the account backup
//! archive (v0.0.9 pool 7, extending the v0.0.8 GGUF and
//! tool-call fuzzers). A backup file can come from another
//! machine or another person, so it is untrusted input:
//! mutated archives must either verify fully (format,
//! version, categories, manifest checksum, per-file checksum,
//! allowlisted paths, JSON shape) or be refused. Never a
//! panic, and inspect must never write to the target.
//!
//! This file is a child module of backup.rs so it can reach
//! the private archive types and checksum helpers without
//! widening the production API. The coordinator include line,
//! inside backup.rs:
//!
//!     #[cfg(test)]
//!     #[path = "backup_fuzz_tests.rs"]
//!     mod backup_fuzz_tests;
//!
//! Fixed seeds, bounded counts, throwaway temp dirs only.
//! Nothing here touches a real account directory, and restore
//! is never called: inspect and read_verified only.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

fn next(state: &mut u64) -> u64 {
    // Deterministic xorshift: the same corpus runs everywhere.
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn pick<'a, T>(state: &mut u64, pool: &'a [T]) -> &'a T {
    &pool[(next(state) as usize) % pool.len()]
}

struct Throwaway {
    dir: PathBuf,
}

impl Throwaway {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "falcon-backup-fuzz-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("throwaway dir");
        Self { dir }
    }
}

impl Drop for Throwaway {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn archive_file(path: &str, content: &[u8]) -> ArchiveFile {
    ArchiveFile {
        path: path.to_string(),
        size_bytes: content.len() as u64,
        sha256: sha256_hex(content),
        content_base64: base64_encode(content),
    }
}

/// A valid archive covering every category, built the same
/// way export builds one, manifest included.
fn valid_archive() -> Archive {
    let mut archive = Archive {
        format: BACKUP_FORMAT.to_string(),
        version: BACKUP_VERSION,
        app_version: "0.0.9".to_string(),
        created_unix: 1_700_000_000,
        source_username: Some("alice".to_string()),
        categories: vec![
            "prefs".to_string(),
            "conversations".to_string(),
            "projects".to_string(),
            "vault".to_string(),
        ],
        files: vec![
            archive_file("prefs.json", br#"{"theme":"dark"}"#),
            archive_file("conversations/c1.json", br#"{"id":"c1","messages":[]}"#),
            archive_file("projects/demo/project.json", br#"{"name":"demo"}"#),
            archive_file("vault.json", br#"{"format":"falcon-vault","entries":[]}"#),
        ],
        excluded: vec!["account credentials".to_string()],
        manifest_sha256: String::new(),
    };
    archive.manifest_sha256 = manifest_hash(&archive);
    archive
}

fn write_archive(dir: &Path, archive: &Archive) -> PathBuf {
    let path = dir.join("case.falconbackup");
    let text = serde_json::to_string_pretty(archive).expect("archive serializes");
    fs::write(&path, text).expect("write archive case");
    path
}

fn check_info(info: &BackupInfo) {
    assert_eq!(info.format, BACKUP_FORMAT);
    assert_eq!(info.version, BACKUP_VERSION);
    let total: u64 = info.files.iter().map(|f| f.size_bytes).sum();
    assert_eq!(info.total_bytes, total, "total is the file sum");
    for file in &info.files {
        assert!(
            validate_archive_path(&file.path).is_ok(),
            "verified path is allowlisted: {}",
            file.path
        );
        assert_eq!(file.sha256.len(), 64, "per-file sha256 hex");
    }
    for category in &info.categories {
        assert!(
            CATEGORIES.contains(&category.as_str()),
            "verified category is known: {category}"
        );
    }
}

#[test]
fn valid_archive_inspects_cleanly_and_writes_nothing() {
    let base = Throwaway::new("valid");
    let target = base.dir.join("target");
    fs::create_dir_all(&target).unwrap();
    let path = write_archive(&base.dir, &valid_archive());
    let info = inspect_backup(&path, &target).expect("valid archive verifies");
    check_info(&info);
    assert_eq!(info.files.len(), 4);
    assert!(info.would_replace.is_empty());
    assert!(
        fs::read_dir(&target).unwrap().next().is_none(),
        "inspect writes nothing"
    );
}

#[test]
fn archive_parser_never_panics_on_mutated_text() {
    let base = Throwaway::new("mutated");
    let target = base.dir.join("target");
    fs::create_dir_all(&target).unwrap();
    let path = base.dir.join("case.falconbackup");
    let seed = serde_json::to_string_pretty(&valid_archive()).unwrap();
    let alphabet: Vec<char> = "{}[]\"\\:,0123456789abcdefABCDEF+/=._- \n\té"
        .chars()
        .collect();

    let mut state = 0x4241_434b_5550_4639_u64;
    for case in 0..512 {
        let mut text: Vec<char> = seed.chars().collect();
        for _ in 0..12 {
            if text.is_empty() {
                break;
            }
            let at = (next(&mut state) as usize) % text.len();
            match next(&mut state) % 4 {
                0 => text[at] = *pick(&mut state, &alphabet),
                1 => {
                    if text.len() < 4096 {
                        text.insert(at, *pick(&mut state, &alphabet));
                    }
                }
                2 => {
                    text.remove(at);
                }
                _ => text.truncate(at + 1),
            }
        }
        let text: String = text.into_iter().collect();
        fs::write(&path, &text).expect("write mutated case");
        let owned_path = path.clone();
        let owned_target = target.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            inspect_backup(&owned_path, &owned_target)
        }));
        let inspected =
            result.unwrap_or_else(|_| panic!("backup parser panicked on case {case}: {text}"));
        if let Ok(info) = inspected {
            check_info(&info);
        }
    }
    assert!(
        fs::read_dir(&target).unwrap().next().is_none(),
        "inspect never wrote to the target"
    );
}

/// Structured mutations with the manifest recomputed after
/// each change, the way anyone holding the file could. The
/// manifest is a checksum, not a signature, so the deeper
/// checks (paths, categories, per-file checksums, JSON
/// shape) are what must refuse a hand-built archive.
#[test]
fn hand_built_archives_are_refused_by_the_deeper_checks() {
    let base = Throwaway::new("structured");
    let target = base.dir.join("target");
    fs::create_dir_all(&target).unwrap();

    // Each entry mutates a valid archive; the bool says
    // whether verification must still pass. Benign entries
    // pin what the manifest deliberately does not cover.
    let mutations: Vec<(&str, bool, Box<dyn Fn(&mut Archive)>)> = vec![
        (
            "wrong format",
            false,
            Box::new(|a| a.format = "other".into()),
        ),
        ("version zero", false, Box::new(|a| a.version = 0)),
        ("version future", false, Box::new(|a| a.version = 2)),
        (
            "unknown category",
            false,
            Box::new(|a| a.categories.push("secrets".into())),
        ),
        (
            "duplicate category",
            false,
            Box::new(|a| a.categories.push("prefs".into())),
        ),
        (
            "traversal path",
            false,
            Box::new(|a| a.files[0].path = "../prefs.json".into()),
        ),
        (
            "absolute path",
            false,
            Box::new(|a| a.files[0].path = "/etc/prefs.json".into()),
        ),
        (
            "backslash path",
            false,
            Box::new(|a| a.files[1].path = "conversations\\c1.json".into()),
        ),
        (
            "unexpected file",
            false,
            Box::new(|a| a.files[0].path = "accounts.json".into()),
        ),
        (
            "empty conversation name",
            false,
            Box::new(|a| a.files[1].path = "conversations/.json".into()),
        ),
        (
            "project wrong file",
            false,
            Box::new(|a| a.files[2].path = "projects/demo/other.json".into()),
        ),
        (
            "duplicate path",
            false,
            Box::new(|a| a.files[1].path = "prefs.json".into()),
        ),
        (
            "file outside declared categories",
            false,
            Box::new(|a| a.categories.retain(|c| c.as_str() != "conversations")),
        ),
        (
            "prefs declared but absent",
            false,
            Box::new(|a| a.files.retain(|f| f.path != "prefs.json")),
        ),
        (
            "vault declared but absent",
            false,
            Box::new(|a| a.files.retain(|f| f.path != "vault.json")),
        ),
        (
            "size mismatch",
            false,
            Box::new(|a| a.files[0].size_bytes += 1),
        ),
        (
            "size at ceiling",
            false,
            Box::new(|a| a.files[0].size_bytes = u64::MAX),
        ),
        (
            "checksum mismatch",
            false,
            Box::new(|a| a.files[0].sha256 = "0".repeat(64)),
        ),
        (
            "base64 invalid character",
            false,
            Box::new(|a| a.files[0].content_base64 = "!!!!".into()),
        ),
        (
            "base64 bad padding",
            false,
            Box::new(|a| a.files[0].content_base64 = "AB=C".into()),
        ),
        (
            "base64 whitespace",
            false,
            Box::new(|a| {
                let mut text = a.files[0].content_base64.clone();
                text.insert(4, ' ');
                a.files[0].content_base64 = text;
            }),
        ),
        (
            "content not json",
            false,
            Box::new(|a| a.files[0] = archive_file("prefs.json", b"not json")),
        ),
        (
            "content json array",
            false,
            Box::new(|a| a.files[0] = archive_file("prefs.json", b"[1,2]")),
        ),
        (
            "vault wrong format",
            false,
            Box::new(|a| a.files[3] = archive_file("vault.json", br#"{"format":"other"}"#)),
        ),
        // Benign: the manifest covers these and they are
        // recomputed, or it deliberately does not cover them.
        ("file order shuffled", true, Box::new(|a| a.files.reverse())),
        (
            "excluded list edited",
            true,
            Box::new(|a| a.excluded = vec!["edited".into()]),
        ),
        (
            "app version changed",
            true,
            Box::new(|a| a.app_version = "9.9.9".into()),
        ),
        (
            "created at ceiling",
            true,
            Box::new(|a| a.created_unix = u64::MAX),
        ),
        (
            "no source username",
            true,
            Box::new(|a| a.source_username = None),
        ),
        (
            "empty categories and files",
            true,
            Box::new(|a| {
                a.categories.clear();
                a.files.clear();
            }),
        ),
    ];

    for (name, should_pass, mutate) in &mutations {
        let mut archive = valid_archive();
        mutate(&mut archive);
        archive.manifest_sha256 = manifest_hash(&archive);
        let path = write_archive(&base.dir, &archive);
        let result = inspect_backup(&path, &target);
        assert_eq!(result.is_ok(), *should_pass, "{name}: {result:?}");
        if let Ok(info) = result {
            check_info(&info);
        }
    }

    // The same mutations without a recomputed manifest must
    // all fail the manifest check, benign ones included,
    // except two the manifest does not cover by design: the
    // excluded list, and file order, which the manifest
    // sorts away before hashing.
    for (name, _, mutate) in &mutations {
        let mut archive = valid_archive();
        mutate(&mut archive);
        let path = write_archive(&base.dir, &archive);
        let result = inspect_backup(&path, &target);
        if matches!(*name, "excluded list edited" | "file order shuffled") {
            assert!(result.is_ok(), "{name} is outside the manifest");
        } else {
            assert!(result.is_err(), "{name} without manifest update");
        }
    }
}

#[test]
fn archive_parser_survives_hostile_files() {
    let base = Throwaway::new("hostile");
    let target = base.dir.join("target");
    fs::create_dir_all(&target).unwrap();
    let path = base.dir.join("case.falconbackup");
    let cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"null".to_vec(),
        b"[]".to_vec(),
        b"{}".to_vec(),
        b"\xff\xfe invalid utf8".to_vec(),
        "[".repeat(256).into_bytes(),
        // Unknown top-level fields are ignored today (no
        // deny_unknown_fields on Archive). Pinned as a
        // no-panic case only: whether to refuse them is a
        // format decision for the coordinator, and the
        // manifest is unsigned either way.
        {
            let mut value = serde_json::to_value(valid_archive()).unwrap();
            value["surprise"] = serde_json::json!({"nested": [1, 2, 3]});
            serde_json::to_vec(&value).unwrap()
        },
        {
            let mut value = serde_json::to_value(valid_archive()).unwrap();
            value["files"] = serde_json::json!("not a list");
            serde_json::to_vec(&value).unwrap()
        },
        {
            let mut value = serde_json::to_value(valid_archive()).unwrap();
            value["version"] = serde_json::json!("1");
            serde_json::to_vec(&value).unwrap()
        },
    ];
    for (case, bytes) in cases.iter().enumerate() {
        fs::write(&path, bytes).expect("write hostile case");
        let owned_path = path.clone();
        let owned_target = target.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            inspect_backup(&owned_path, &owned_target)
        }));
        assert!(
            result.is_ok(),
            "backup parser panicked on hostile case {case}"
        );
    }
    // A missing file and a directory are plain errors.
    assert!(inspect_backup(&base.dir.join("missing"), &target).is_err());
    assert!(inspect_backup(&target, &target).is_err());
}

#[test]
fn base64_decode_is_strict_and_never_panics() {
    let seeds = ["", "QQ==", "QUI=", "QUJD", "aGVsbG8=", "AAECAwQFBg=="];
    let alphabet: Vec<char> =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/= \n\t!é"
            .chars()
            .collect();
    let mut state = 0x4236_345f_4655_5a39_u64;
    for case in 0..512 {
        let mut text: Vec<char> = seeds[case % seeds.len()].chars().collect();
        for _ in 0..6 {
            if text.is_empty() {
                break;
            }
            let at = (next(&mut state) as usize) % text.len();
            match next(&mut state) % 3 {
                0 => text[at] = *pick(&mut state, &alphabet),
                1 => text.insert(at, *pick(&mut state, &alphabet)),
                _ => {
                    text.remove(at);
                }
            }
        }
        let text: String = text.into_iter().collect();
        let owned = text.clone();
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| base64_decode(&owned)));
        let decoded =
            result.unwrap_or_else(|_| panic!("base64_decode panicked on case {case}: {text}"));
        if let Ok(bytes) = decoded {
            // Strict decode means one encoding per payload:
            // re-encoding returns the exact input.
            assert_eq!(base64_encode(&bytes), text, "canonical form for {text}");
        }
    }
}

#[test]
fn archive_path_allowlist_never_panics_and_stays_closed() {
    let segments = [
        "prefs.json",
        "vault.json",
        "conversations",
        "projects",
        "project.json",
        "c1.json",
        ".json",
        "..",
        ".hidden",
        "",
        "demo",
        "a b.json",
        "é.json",
        "accounts.json",
    ];
    let mut state = 0x5041_5448_5f46_5a39_u64;
    for case in 0..512 {
        let count = 1 + (next(&mut state) as usize) % 4;
        let separator = if next(&mut state) % 4 == 0 { "\\" } else { "/" };
        let path: Vec<&str> = (0..count).map(|_| *pick(&mut state, &segments)).collect();
        let path = path.join(separator);
        let owned = path.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            validate_archive_path(&owned)
        }));
        let checked =
            result.unwrap_or_else(|_| panic!("validate_archive_path panicked on case {case}"));
        if checked.is_ok() {
            assert!(
                category_of(&path).is_some(),
                "allowlisted path has a category: {path}"
            );
            assert!(!path.contains(".."), "no traversal segment: {path}");
            assert!(!path.contains('\\'), "no backslash: {path}");
            assert!(!path.starts_with('/'), "not absolute: {path}");
        }
    }
}
