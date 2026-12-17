//! Real Linux install execution for the plan plan.rs builds.
//!
//! Scope, stated plainly: Linux only, per-user, portable and
//! custom folders only. System-wide mode is refused here as well
//! as in the plan, no administrator rights are ever asked for,
//! and nothing is written outside the chosen install folder plus
//! one per-user desktop entry (portable mode keeps even that
//! inside its folder). This build downloads nothing: it copies a
//! payload folder bundled next to Astrolabe when one is present,
//! and otherwise lays down a clearly labelled placeholder
//! structure. A chosen model is recorded in the install config
//! for FALCON to download on first run; Astrolabe does not fetch
//! it and the wizard says so.
//!
//! Safety shape: the whole tree is built in a staging folder
//! next to the target and renamed into place only after the copy
//! is verified. A previous Astrolabe install is swapped out to a
//! backup folder and only deleted after the desktop entry lands,
//! so any failure rolls back to the exact previous state: a
//! partial install is removed, a previous install is restored,
//! and user data under `data/` survives a reinstall. A folder
//! that already holds someone else's files is refused untouched.
//!
//! Every path comes from `InstallEnv`, so tests run entirely in
//! throwaway folders and never touch a real home directory.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::plan::{self, PlanRequest};
use crate::scan::home_dir;

/// Where things live on this machine. The real values come from
/// `InstallEnv::real`; tests inject throwaway folders.
#[derive(Debug, Clone)]
pub struct InstallEnv {
    pub home: Option<PathBuf>,
    pub exe_dir: Option<PathBuf>,
    pub payload_dir: Option<PathBuf>,
    /// Per-user applications folder for the desktop entry
    /// (~/.local/share/applications). None skips the entry with a
    /// warning instead of guessing a path.
    pub applications_dir: Option<PathBuf>,
}

impl InstallEnv {
    pub fn real() -> Self {
        let home = home_dir();
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|p| p.to_path_buf()));
        let payload_dir = plan::discover_payload_dir(exe_dir.as_deref());
        let applications_dir = match std::env::var_os("XDG_DATA_HOME") {
            Some(dir) if !dir.is_empty() => Some(PathBuf::from(dir).join("applications")),
            _ => home
                .as_ref()
                .map(|h| h.join(".local").join("share").join("applications")),
        };
        InstallEnv {
            home,
            exe_dir,
            payload_dir,
            applications_dir,
        }
    }
}

/// One progress update for the frontend. `step` is a stable key
/// the wizard translates; `detail` carries a concrete value such
/// as a path. Percent only moves forward.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProgressEvent {
    pub step: String,
    /// running, done or failed.
    pub status: String,
    pub detail: String,
    pub percent: u8,
}

/// Failure injection for rollback tests. The Tauri command always
/// passes the default; only tests set a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailPoint {
    CopyPayload,
    VerifyCopy,
    DesktopEntry,
}

#[derive(Debug, Clone, Default)]
pub struct InstallOptions {
    pub fail_at: Option<FailPoint>,
}

/// What an install actually did, for the finish screen. Warning
/// entries are stable keys the wizard translates; nothing here
/// claims a download or a launch that did not happen.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstallReport {
    pub install_dir: String,
    pub data_dir: String,
    pub config_path: String,
    pub uninstall_path: String,
    pub desktop_entry: Option<String>,
    /// "payload" for a real bundled payload, "placeholder" when
    /// no payload was bundled and only the labelled structure
    /// was laid down.
    pub payload_kind: String,
    pub payload_files: u64,
    pub payload_bytes: u64,
    /// Executable the finish screen may launch. None for a
    /// placeholder or a payload without a known binary.
    pub launch_path: Option<String>,
    pub language: String,
    pub engine: String,
    pub model_name: Option<String>,
    /// True when a model choice was recorded for FALCON to
    /// download on first run. Astrolabe downloads nothing.
    pub model_pending: bool,
    pub warnings: Vec<String>,
}

fn emit(
    progress: &mut dyn FnMut(ProgressEvent),
    step: &str,
    status: &str,
    detail: &str,
    percent: u8,
) {
    progress(ProgressEvent {
        step: step.to_string(),
        status: status.to_string(),
        detail: detail.to_string(),
        percent,
    });
}

/// Lexically normalize a path: drop `.`, resolve `..` against
/// earlier components. No filesystem access, so it also works
/// for folders that do not exist yet.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

const SYSTEM_PREFIXES: &[&str] = &[
    "/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/proc", "/sys", "/dev", "/var",
    "/opt", "/root",
];

/// Refuse targets that are not sandbox-safe for a per-user
/// installer: relative paths, the filesystem root, the home
/// folder itself or an ancestor of it, system folders, and paths
/// with control characters (they would break the desktop entry
/// and the uninstall script). Custom folders elsewhere, such as
/// a second drive or /tmp, are allowed.
pub fn validate_target(target: &Path, home: Option<&Path>) -> Result<PathBuf, String> {
    let text = target.to_string_lossy();
    if text.chars().any(|c| c.is_control()) {
        return Err("the install folder path contains control characters".to_string());
    }
    if !target.is_absolute() {
        return Err(format!(
            "the install folder must be an absolute path, got: {text}"
        ));
    }
    let target = normalize(target);
    if target.parent().is_none() || target == Path::new("/") {
        return Err("refusing to install into the filesystem root".to_string());
    }
    for prefix in SYSTEM_PREFIXES {
        if target.starts_with(prefix) {
            return Err(format!(
                "{} is a system folder; this build installs per-user only, \
                 without administrator rights",
                target.display()
            ));
        }
    }
    if let Some(home) = home {
        let home = normalize(home);
        if target == home || home.starts_with(&target) {
            return Err(format!(
                "{} is your home folder or contains it; pick a folder inside it",
                target.display()
            ));
        }
    }
    Ok(target)
}

/// Resolve the concrete install folder for a mode. Portable is
/// the FALCON folder next to the Astrolabe executable, exactly
/// what the wizard promised.
fn resolve_target(req: &PlanRequest, env: &InstallEnv) -> Result<PathBuf, String> {
    let raw = match req.location_mode.as_str() {
        "per_user" => {
            let home = env
                .home
                .as_deref()
                .ok_or("home directory is unknown on this machine, pick a custom folder")?;
            plan::per_user_dir_for_home(&home.to_path_buf())
                .ok_or("could not build the per-user install folder")?
        }
        "portable" => env
            .exe_dir
            .as_deref()
            .ok_or("could not find the Astrolabe folder for portable mode")?
            .join("FALCON"),
        "custom" => match req.custom_path.as_deref().map(str::trim) {
            Some(path) if !path.is_empty() => PathBuf::from(path),
            _ => return Err("custom location needs a folder path".to_string()),
        },
        "system" => {
            return Err(
                "system-wide install is disabled in this build; it would need \
                 administrator rights"
                    .to_string(),
            )
        }
        other => return Err(format!("unknown location mode: {other}")),
    };
    validate_target(&raw, env.home.as_deref())
}

#[derive(Debug, PartialEq)]
enum Existing {
    Absent,
    EmptyDir,
    PreviousInstall,
    /// Only a data/ folder remains, from an uninstall that kept
    /// data. Reinstalling must preserve it, not refuse.
    DataOnly,
}

fn classify_existing(target: &Path) -> Result<Existing, String> {
    let meta = match fs::symlink_metadata(target) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Existing::Absent),
        Err(e) => return Err(format!("cannot read {}: {e}", target.display())),
    };
    if meta.file_type().is_symlink() {
        return Err(format!(
            "{} is a symbolic link; refusing to install through it",
            target.display()
        ));
    }
    if !meta.is_dir() {
        return Err(format!(
            "{} already exists and is not a folder",
            target.display()
        ));
    }
    let names: Vec<String> = fs::read_dir(target)
        .map_err(|e| format!("cannot read {}: {e}", target.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    if names.is_empty() {
        return Ok(Existing::EmptyDir);
    }
    if is_astrolabe_install(target) {
        return Ok(Existing::PreviousInstall);
    }
    if names == ["data"] && target.join("data").is_dir() {
        return Ok(Existing::DataOnly);
    }
    Err(format!(
        "{} already contains files that are not a Astrolabe install; \
         refusing to overwrite them. Pick an empty or new folder.",
        target.display()
    ))
}

/// A folder counts as ours only when its install.json parses and
/// carries the Astrolabe marker. Anything else is user files.
fn is_astrolabe_install(dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(dir.join("install.json")) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(&text)
        .map(|v| v.get("installed_by").and_then(|m| m.as_str()) == Some("astrolabe"))
        .unwrap_or(false)
}

fn unique_sibling(parent: &Path, label: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    parent.join(format!(
        ".falcon-astrolabe-{label}-{}-{stamp}",
        std::process::id()
    ))
}

/// Create a folder chain, remembering which ancestors were
/// created so a rollback can remove exactly those, deepest
/// first, and only while they are still empty.
fn create_dir_chain(dir: &Path, created: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut missing = Vec::new();
    let mut cursor = Some(dir);
    while let Some(path) = cursor {
        if path.exists() {
            break;
        }
        missing.push(path.to_path_buf());
        cursor = path.parent();
    }
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    created.extend(missing);
    Ok(())
}

fn remove_created_ancestors(created: &[PathBuf]) {
    // Deepest first; remove_dir only succeeds on empty folders,
    // so anything that gained other content is left alone.
    let mut sorted: Vec<&PathBuf> = created.iter().collect();
    sorted.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    for path in sorted {
        let _ = fs::remove_dir(path);
    }
}

#[cfg(unix)]
fn set_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = fs::metadata(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?
        .permissions();
    perms.set_mode(perms.mode() | 0o755);
    fs::set_permissions(path, perms)
        .map_err(|e| format!("cannot make {} executable: {e}", path.display()))
}

#[cfg(not(unix))]
fn set_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// Recursively copy a payload folder. Symlinks and special
/// files are refused: a bundled payload has no business pointing
/// outside itself. Returns (files, bytes).
fn copy_payload_tree(src: &Path, dst: &Path) -> Result<(u64, u64), String> {
    let mut files = 0u64;
    let mut bytes = 0u64;
    let mut stack = vec![(src.to_path_buf(), dst.to_path_buf())];
    while let Some((from, to)) = stack.pop() {
        fs::create_dir_all(&to).map_err(|e| format!("cannot create {}: {e}", to.display()))?;
        let entries = fs::read_dir(&from)
            .map_err(|e| format!("cannot read payload folder {}: {e}", from.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("cannot read payload entry: {e}"))?;
            let kind = entry
                .file_type()
                .map_err(|e| format!("cannot read payload entry: {e}"))?;
            let dest = to.join(entry.file_name());
            if kind.is_symlink() {
                return Err(format!(
                    "payload contains a symbolic link ({}); refusing to copy it",
                    entry.path().display()
                ));
            }
            if kind.is_dir() {
                stack.push((entry.path(), dest));
            } else if kind.is_file() {
                let copied = fs::copy(entry.path(), &dest).map_err(|e| {
                    format!(
                        "cannot copy {} to {}: {e}",
                        entry.path().display(),
                        dest.display()
                    )
                })?;
                // fs::copy keeps the source permissions on Unix,
                // which is what keeps binaries executable.
                files += 1;
                bytes += copied;
            } else {
                return Err(format!(
                    "payload contains a special file ({}); refusing to copy it",
                    entry.path().display()
                ));
            }
        }
    }
    Ok((files, bytes))
}

/// Count files and bytes under a folder, for the verify step.
fn tree_stats(dir: &Path) -> Result<(u64, u64), String> {
    let mut files = 0u64;
    let mut bytes = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in
            fs::read_dir(&current).map_err(|e| format!("cannot read {}: {e}", current.display()))?
        {
            let entry = entry.map_err(|e| format!("cannot read entry: {e}"))?;
            let kind = entry
                .file_type()
                .map_err(|e| format!("cannot read entry: {e}"))?;
            if kind.is_dir() {
                stack.push(entry.path());
            } else if kind.is_file() {
                files += 1;
                bytes += entry
                    .metadata()
                    .map_err(|e| format!("cannot read entry: {e}"))?
                    .len();
            }
        }
    }
    Ok((files, bytes))
}

/// Known launch binaries inside a payload, best first.
const LAUNCH_CANDIDATES: &[&str] = &[
    "falcon-gui",
    "bin/falcon-gui",
    "falcon_gui",
    "FALCON",
    "falcon",
    "bin/falcon",
];

const ICON_CANDIDATES: &[&str] = &[
    "icon.png",
    "falcon.png",
    "share/icons/hicolor/256x256/apps/falcon.png",
    "share/icons/hicolor/128x128/apps/falcon.png",
];

fn find_relative(app_dir: &Path, candidates: &[&str], executable: bool) -> Option<PathBuf> {
    candidates.iter().find_map(|rel| {
        let path = app_dir.join(rel);
        let ok = if executable {
            is_executable(&path)
        } else {
            path.is_file()
        };
        ok.then(|| PathBuf::from(rel))
    })
}

/// The placeholder structure, used only when no payload is
/// bundled. Every file says what it is; the stub script exits
/// with an explanation instead of imitating FALCON.
fn write_placeholder(app_dir: &Path) -> Result<(u64, u64), String> {
    let bin = app_dir.join("bin");
    fs::create_dir_all(&bin).map_err(|e| format!("cannot create {}: {e}", bin.display()))?;
    let stub = bin.join("falcon");
    let stub_text = "#!/bin/sh\n\
        echo \"FALCON is not inside this install yet.\" >&2\n\
        echo \"Astrolabe laid down a placeholder because no FALCON payload was bundled with it.\" >&2\n\
        echo \"Install a Astrolabe build that carries the payload, or place the FALCON files in the app folder.\" >&2\n\
        exit 1\n";
    fs::write(&stub, stub_text).map_err(|e| format!("cannot write {}: {e}", stub.display()))?;
    set_executable(&stub)?;
    let readme = app_dir.join("README-PLACEHOLDER.txt");
    let readme_text = "Placeholder install\n\
        ===================\n\n\
        Astrolabe created this folder structure, your data folder, the\n\
        install config, a desktop entry and an uninstall script, but no\n\
        FALCON payload was bundled with this Astrolabe build, so FALCON\n\
        itself is not here yet. Nothing was downloaded.\n\n\
        A Astrolabe build that carries the payload, or a manual copy of\n\
        the FALCON files into the app folder, completes the install.\n";
    fs::write(&readme, readme_text)
        .map_err(|e| format!("cannot write {}: {e}", readme.display()))?;
    Ok((2, (stub_text.len() + readme_text.len()) as u64))
}

/// Single-quote a path for POSIX sh.
fn shell_quote(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"))
}

/// The uninstall script. Default and --keep-data remove the app
/// and the desktop entry but keep data/; --remove-data (or
/// --purge) removes the whole install folder. It refuses to run
/// when the install marker is missing, so a moved or edited
/// script cannot delete an unrelated folder.
fn uninstall_script(install_dir: &Path, desktop_entry: Option<&Path>) -> String {
    let desktop = desktop_entry
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    format!(
        "#!/bin/sh\n\
         # Uninstall FALCON (installed by Astrolabe).\n\
         # Default: remove the app, keep your data folder.\n\
         # --remove-data or --purge: remove everything, data included.\n\
         set -eu\n\
         INSTALL_DIR={install}\n\
         DESKTOP_ENTRY={desktop}\n\
         MODE=keep\n\
         case \"${{1:-}}\" in\n\
         \"\"|--keep-data) MODE=keep ;;\n\
         --remove-data|--purge) MODE=remove ;;\n\
         *) echo \"usage: uninstall.sh [--keep-data|--remove-data]\" >&2; exit 2 ;;\n\
         esac\n\
         case \"$INSTALL_DIR\" in\n\
         \"\"|\"/\"|\"$HOME\") echo \"refusing: unsafe install folder\" >&2; exit 1 ;;\n\
         esac\n\
         if [ ! -f \"$INSTALL_DIR/install.json\" ]; then\n\
         echo \"refusing: $INSTALL_DIR does not look like a Astrolabe install\" >&2\n\
         exit 1\n\
         fi\n\
         if [ -n \"$DESKTOP_ENTRY\" ] && [ -f \"$DESKTOP_ENTRY\" ]; then\n\
         if grep -Fqx \"X-Astrolabe-InstallDir=$INSTALL_DIR\" \"$DESKTOP_ENTRY\"; then\n\
         rm -f \"$DESKTOP_ENTRY\"\n\
         fi\n\
         fi\n\
         if [ \"$MODE\" = remove ]; then\n\
         rm -rf \"$INSTALL_DIR\"\n\
         echo \"FALCON removed, data included.\"\n\
         else\n\
         rm -rf \"$INSTALL_DIR/app\"\n\
         rm -f \"$INSTALL_DIR/install.json\" \"$INSTALL_DIR/README.txt\" \\\n\
         \"$INSTALL_DIR/falcon.desktop\" \"$INSTALL_DIR/uninstall.sh\"\n\
         echo \"FALCON removed. Your data was kept in $INSTALL_DIR/data\"\n\
         echo \"Delete that folder yourself, or rerun with --remove-data before uninstalling, to remove it.\"\n\
         fi\n",
        install = shell_quote(install_dir),
        desktop = shell_quote(Path::new(&desktop)),
    )
}

/// Quote a path for a desktop entry Exec line.
fn desktop_exec(path: &Path) -> String {
    let escaped = path
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('$', "\\$")
        .replace('`', "\\`");
    format!("\"{escaped}\"")
}

fn desktop_entry_text(
    install_dir: &Path,
    exec_path: &Path,
    icon: &str,
    terminal: bool,
    placeholder: bool,
) -> String {
    let comment = if placeholder {
        "Local AI runner (placeholder install, payload not bundled yet)"
    } else {
        "Local AI runner"
    };
    format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Name=FALCON\n\
         Comment={comment}\n\
         Exec={exec}\n\
         Icon={icon}\n\
         Terminal={terminal}\n\
         Categories=Utility;\n\
         X-Astrolabe-InstallDir={dir}\n",
        exec = desktop_exec(exec_path),
        terminal = if terminal { "true" } else { "false" },
        dir = install_dir.display(),
    )
}

/// Execute a validated plan on Linux. See the module docs for
/// the scope and the rollback shape.
pub fn execute(
    req: &PlanRequest,
    env: &InstallEnv,
    options: &InstallOptions,
    progress: &mut dyn FnMut(ProgressEvent),
) -> Result<InstallReport, String> {
    if !cfg!(target_os = "linux") {
        return Err(
            "real installation is Linux only in this build; Windows and macOS \
             installs arrive with their own verified flows"
                .to_string(),
        );
    }
    // Reuse the plan validation so execution can never accept a
    // choice the summary would have refused.
    let plan = plan::build_plan(req)?;
    if !plan.executable {
        return Err(plan.not_executable_reason);
    }

    emit(progress, "validate", "running", "", 5);
    let target = resolve_target(req, env)?;
    let existing = classify_existing(&target)?;
    let payload_dir = env
        .payload_dir
        .clone()
        .filter(|dir| plan::payload_present(Some(dir)));
    if let Some(payload) = &payload_dir {
        let payload_norm = normalize(payload);
        if payload_norm.starts_with(&target) || target.starts_with(&payload_norm) {
            return Err(
                "the payload folder and the install folder overlap; refusing to copy".to_string(),
            );
        }
    }
    let parent = target
        .parent()
        .ok_or("the install folder has no parent folder")?
        .to_path_buf();
    emit(
        progress,
        "validate",
        "done",
        &target.display().to_string(),
        10,
    );

    let mut created_ancestors: Vec<PathBuf> = Vec::new();
    let staging = unique_sibling(&parent, "staging");
    let build = build_staging(
        req,
        env,
        options,
        &plan,
        &target,
        &parent,
        &staging,
        payload_dir.as_deref(),
        &mut created_ancestors,
        progress,
    );
    let built = match build {
        Ok(built) => built,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging);
            remove_created_ancestors(&created_ancestors);
            emit(progress, "rollback", "done", "", 100);
            return Err(e);
        }
    };

    // Swap staging into place. A previous install waits in a
    // backup folder until the desktop entry has landed.
    emit(
        progress,
        "install_files",
        "running",
        &target.display().to_string(),
        80,
    );
    let backup = unique_sibling(&parent, "backup");
    let mut backed_up = false;
    let swap = (|| -> Result<(), String> {
        if existing != Existing::Absent {
            if matches!(existing, Existing::PreviousInstall | Existing::DataOnly) {
                preserve_data(&target, &staging)?;
            }
            fs::rename(&target, &backup)
                .map_err(|e| format!("cannot move the previous install aside: {e}"))?;
            backed_up = true;
        }
        fs::rename(&staging, &target)
            .map_err(|e| format!("cannot move the install into place: {e}"))?;
        Ok(())
    })();
    if let Err(e) = swap {
        // Before the backup rename the previous install is still
        // at the target (maybe missing its data, which staging
        // holds); after it, the backup holds it. Roll back the
        // state we are actually in, never a guessed one.
        let state = if backed_up {
            Rollback::SwapFailedAfterBackup
        } else if matches!(existing, Existing::PreviousInstall | Existing::DataOnly) {
            Rollback::PreviousIntact
        } else {
            Rollback::NothingInstalled
        };
        rollback_swap(&target, &backup, &staging, state);
        remove_created_ancestors(&created_ancestors);
        emit(progress, "rollback", "done", "", 100);
        return Err(e);
    }
    emit(
        progress,
        "install_files",
        "done",
        &target.display().to_string(),
        85,
    );

    // Desktop entry outside the install folder (per-user and
    // custom modes). Portable mode already carries its entry
    // inside the folder, written during staging.
    let mut desktop_entry = built.portable_desktop.clone();
    let mut warnings = built.warnings.clone();
    if req.location_mode != "portable" {
        emit(progress, "desktop_entry", "running", "", 88);
        match write_desktop_entry(env, options, &target, &built) {
            Ok(Some(path)) => desktop_entry = Some(path),
            Ok(None) => warnings.push("no_desktop_entry".to_string()),
            Err(e) => {
                rollback_swap(
                    &target,
                    &backup,
                    &staging,
                    Rollback::InstalledNew { backed_up },
                );
                remove_created_ancestors(&created_ancestors);
                emit(progress, "rollback", "done", "", 100);
                return Err(e);
            }
        }
        emit(
            progress,
            "desktop_entry",
            "done",
            desktop_entry
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
                .as_str(),
            92,
        );
    }

    // The install is complete; the previous one can go.
    if backed_up {
        if let Err(e) = fs::remove_dir_all(&backup) {
            warnings.push("backup_cleanup_failed".to_string());
            let _ = e;
        }
    }

    let report = InstallReport {
        install_dir: target.display().to_string(),
        data_dir: target.join("data").display().to_string(),
        config_path: target.join("install.json").display().to_string(),
        uninstall_path: target.join("uninstall.sh").display().to_string(),
        desktop_entry: desktop_entry.map(|p| p.display().to_string()),
        payload_kind: built.payload_kind.clone(),
        payload_files: built.payload_files,
        payload_bytes: built.payload_bytes,
        launch_path: built
            .launch_rel
            .as_ref()
            .map(|rel| target.join("app").join(rel).display().to_string()),
        language: req.language.clone(),
        engine: plan.engine.clone(),
        model_name: req.model_name.clone(),
        model_pending: req.model_name.is_some(),
        warnings,
    };
    emit(progress, "done", "done", &report.install_dir, 100);
    Ok(report)
}

struct Built {
    payload_kind: String,
    payload_files: u64,
    payload_bytes: u64,
    launch_rel: Option<PathBuf>,
    icon: String,
    exec_rel: Option<PathBuf>,
    terminal: bool,
    portable_desktop: Option<PathBuf>,
    warnings: Vec<String>,
}

/// Build the complete install tree inside the staging folder:
/// payload or placeholder, data folder, install config carrying
/// the language choice, uninstall script, and (portable only)
/// the desktop entry. Nothing outside staging is touched here
/// except creating the target's parent chain, which the caller
/// can roll back.
#[allow(clippy::too_many_arguments)]
fn build_staging(
    req: &PlanRequest,
    env: &InstallEnv,
    options: &InstallOptions,
    plan: &plan::InstallPlan,
    target: &Path,
    parent: &Path,
    staging: &Path,
    payload_dir: Option<&Path>,
    created_ancestors: &mut Vec<PathBuf>,
    progress: &mut dyn FnMut(ProgressEvent),
) -> Result<Built, String> {
    emit(
        progress,
        "prepare",
        "running",
        &target.display().to_string(),
        15,
    );
    create_dir_chain(parent, created_ancestors)?;
    fs::create_dir(staging)
        .map_err(|e| format!("cannot create staging folder {}: {e}", staging.display()))?;
    let app_dir = staging.join("app");
    let data_dir = staging.join("data");
    fs::create_dir_all(data_dir.join("models"))
        .map_err(|e| format!("cannot create data folder: {e}"))?;
    emit(progress, "prepare", "done", "", 20);

    // Payload copy, or the labelled placeholder.
    let mut warnings = Vec::new();
    let (payload_kind, payload_files, payload_bytes, launch_rel, icon, exec_rel, terminal) =
        match payload_dir {
            Some(payload) => {
                emit(
                    progress,
                    "copy_payload",
                    "running",
                    &payload.display().to_string(),
                    25,
                );
                if options.fail_at == Some(FailPoint::CopyPayload) {
                    return Err("injected failure during payload copy".to_string());
                }
                let (files, bytes) = copy_payload_tree(payload, &app_dir)?;
                let launch_rel = find_relative(&app_dir, LAUNCH_CANDIDATES, true);
                let icon = find_relative(&app_dir, ICON_CANDIDATES, false)
                    .map(|rel| target.join("app").join(rel).display().to_string())
                    .unwrap_or_else(|| "falcon".to_string());
                if launch_rel.is_none() {
                    warnings.push("no_launch_binary".to_string());
                }
                emit(progress, "copy_payload", "done", "", 50);
                (
                    "payload".to_string(),
                    files,
                    bytes,
                    launch_rel.clone(),
                    icon,
                    launch_rel,
                    false,
                )
            }
            None => {
                emit(progress, "copy_payload", "running", "placeholder", 25);
                if options.fail_at == Some(FailPoint::CopyPayload) {
                    return Err("injected failure during payload copy".to_string());
                }
                let (files, bytes) = write_placeholder(&app_dir)?;
                warnings.push("placeholder_payload".to_string());
                emit(progress, "copy_payload", "done", "placeholder", 50);
                (
                    "placeholder".to_string(),
                    files,
                    bytes,
                    None,
                    "falcon".to_string(),
                    Some(PathBuf::from("bin/falcon")),
                    true,
                )
            }
        };
    if req.model_name.is_some() {
        warnings.push("model_pending".to_string());
    }

    // Install config. The language choice travels here so FALCON
    // opens in the language the user picked in Astrolabe.
    emit(progress, "write_config", "running", &req.language, 55);
    let desktop_final: Option<PathBuf> = if req.location_mode == "portable" {
        Some(target.join("falcon.desktop"))
    } else {
        env.applications_dir
            .as_ref()
            .map(|dir| dir.join("falcon.desktop"))
    };
    let config = serde_json::json!({
        "schema_version": 1,
        "installed_by": "astrolabe",
        "astrolabe_version": env!("CARGO_PKG_VERSION"),
        "language": req.language,
        "engine": plan.engine,
        "engine_was_auto": plan.engine_was_auto,
        "model_name": req.model_name,
        "model_download": if req.model_name.is_some() { "pending" } else { "skipped" },
        "location_mode": req.location_mode,
        "payload_kind": payload_kind,
        "install_dir": target.display().to_string(),
        "data_dir": target.join("data").display().to_string(),
        "desktop_entry": desktop_final.as_ref().map(|p| p.display().to_string()),
        "launch_path": launch_rel
            .as_ref()
            .map(|rel| target.join("app").join(rel).display().to_string()),
    });
    let config_text = serde_json::to_string_pretty(&config)
        .map_err(|e| format!("cannot write install config: {e}"))?;
    fs::write(staging.join("install.json"), config_text + "\n")
        .map_err(|e| format!("cannot write install config: {e}"))?;
    let readme = format!(
        "FALCON, installed by Astrolabe\n\
         =============================\n\n\
         Language: {}\n\
         Engine: {}\n\
         Payload: {}\n\
         Your data lives in the data folder next to this file.\n\
         To uninstall, run uninstall.sh in this folder. It keeps\n\
         your data unless you pass --remove-data.\n",
        req.language, plan.engine, payload_kind
    );
    fs::write(staging.join("README.txt"), readme)
        .map_err(|e| format!("cannot write README: {e}"))?;
    emit(progress, "write_config", "done", "", 60);

    // Uninstall script, with the keep-data option built in.
    emit(progress, "uninstall_script", "running", "", 65);
    let script = uninstall_script(target, desktop_final.as_deref());
    let script_path = staging.join("uninstall.sh");
    fs::write(&script_path, script).map_err(|e| format!("cannot write uninstall script: {e}"))?;
    set_executable(&script_path)?;
    emit(progress, "uninstall_script", "done", "", 70);

    // Portable desktop entry lives inside the folder, so it is
    // part of the staged tree and rolls back with it.
    let mut portable_desktop = None;
    if req.location_mode == "portable" {
        emit(progress, "desktop_entry", "running", "", 72);
        if options.fail_at == Some(FailPoint::DesktopEntry) {
            return Err("injected failure writing the desktop entry".to_string());
        }
        if let Some(exec_rel) = &exec_rel {
            let text = desktop_entry_text(
                target,
                &target.join("app").join(exec_rel),
                &icon,
                terminal,
                payload_kind == "placeholder",
            );
            fs::write(staging.join("falcon.desktop"), text)
                .map_err(|e| format!("cannot write desktop entry: {e}"))?;
            portable_desktop = Some(target.join("falcon.desktop"));
        } else {
            warnings.push("no_desktop_entry".to_string());
        }
        emit(progress, "desktop_entry", "done", "", 75);
    }

    // Verify the staged copy before anything becomes visible:
    // same file count and byte count as the source payload, a
    // parseable config, an executable uninstall script.
    emit(progress, "verify_copy", "running", "", 76);
    if options.fail_at == Some(FailPoint::VerifyCopy) {
        return Err("injected failure verifying the copy".to_string());
    }
    let (staged_files, staged_bytes) = tree_stats(&app_dir)?;
    if staged_files != payload_files || staged_bytes != payload_bytes {
        return Err(format!(
            "copy verification failed: staged {staged_files} files / {staged_bytes} bytes, \
             expected {payload_files} files / {payload_bytes} bytes"
        ));
    }
    if !is_astrolabe_install(staging) {
        return Err("copy verification failed: install config is unreadable".to_string());
    }
    if !is_executable(&script_path) {
        return Err("copy verification failed: uninstall script is not executable".to_string());
    }
    emit(progress, "verify_copy", "done", "", 78);

    Ok(Built {
        payload_kind,
        payload_files,
        payload_bytes,
        launch_rel,
        icon,
        exec_rel,
        terminal,
        portable_desktop,
        warnings,
    })
}

/// Move the previous install's data folder into staging so a
/// reinstall keeps models and settings. The fresh empty data
/// folder from staging is replaced.
fn preserve_data(previous: &Path, staging: &Path) -> Result<(), String> {
    let old_data = previous.join("data");
    if !old_data.is_dir() {
        return Ok(());
    }
    let staged_data = staging.join("data");
    // Only the empty models/ skeleton is in the way.
    let _ = fs::remove_dir_all(&staged_data);
    fs::rename(&old_data, &staged_data)
        .map_err(|e| format!("cannot preserve the previous data folder: {e}"))
}

/// Which state a rollback is undoing. The data folder moves
/// between the previous install, staging and the new install,
/// so each state restores it from where it actually is.
enum Rollback {
    /// Fresh install never landed; only staging may exist.
    NothingInstalled,
    /// Previous install still at the target; its data may be in
    /// staging after preserve_data.
    PreviousIntact,
    /// Previous install in the backup folder, new one not in
    /// place; its data may be in staging.
    SwapFailedAfterBackup,
    /// New install in place; previous one in backup if any.
    InstalledNew { backed_up: bool },
}

fn rollback_swap(target: &Path, backup: &Path, staging: &Path, state: Rollback) {
    match state {
        Rollback::NothingInstalled => {}
        Rollback::PreviousIntact => {
            if !target.join("data").exists() && staging.join("data").is_dir() {
                let _ = fs::rename(staging.join("data"), target.join("data"));
            }
        }
        Rollback::SwapFailedAfterBackup => {
            if backup.exists() {
                if !backup.join("data").exists() && staging.join("data").is_dir() {
                    let _ = fs::rename(staging.join("data"), backup.join("data"));
                }
                if target.exists() {
                    let _ = fs::remove_dir_all(target);
                }
                let _ = fs::rename(backup, target);
            }
        }
        Rollback::InstalledNew { backed_up } => {
            if target.exists() {
                if backed_up && !backup.join("data").exists() && target.join("data").is_dir() {
                    let _ = fs::rename(target.join("data"), backup.join("data"));
                }
                let _ = fs::remove_dir_all(target);
            }
            if backed_up && backup.exists() {
                let _ = fs::rename(backup, target);
            }
        }
    }
    let _ = fs::remove_dir_all(staging);
}

/// Write the per-user desktop entry atomically (temp file plus
/// rename), restoring any previous entry on failure. Returns
/// None when there is nothing sensible to launch or no
/// applications folder is known; the caller warns honestly.
fn write_desktop_entry(
    env: &InstallEnv,
    options: &InstallOptions,
    target: &Path,
    built: &Built,
) -> Result<Option<PathBuf>, String> {
    let (Some(applications), Some(exec_rel)) = (&env.applications_dir, &built.exec_rel) else {
        return Ok(None);
    };
    if options.fail_at == Some(FailPoint::DesktopEntry) {
        return Err("injected failure writing the desktop entry".to_string());
    }
    fs::create_dir_all(applications)
        .map_err(|e| format!("cannot create {}: {e}", applications.display()))?;
    let entry_path = applications.join("falcon.desktop");
    let previous = fs::read(&entry_path).ok();
    let text = desktop_entry_text(
        target,
        &target.join("app").join(exec_rel),
        &built.icon,
        built.terminal,
        built.payload_kind == "placeholder",
    );
    let temp = applications.join(format!(".falcon.desktop.tmp-{}", std::process::id()));
    let write = fs::write(&temp, text).and_then(|_| fs::rename(&temp, &entry_path));
    if let Err(e) = write {
        let _ = fs::remove_file(&temp);
        match previous {
            Some(bytes) => {
                let _ = fs::write(&entry_path, bytes);
            }
            None => {
                let _ = fs::remove_file(&entry_path);
            }
        }
        return Err(format!("cannot write desktop entry: {e}"));
    }
    Ok(Some(entry_path))
}

/// Resolve the launch executable recorded in an install config,
/// refusing anything that points outside the install folder.
/// The finish screen launches only through here.
pub fn resolve_launch(install_dir: &Path) -> Result<PathBuf, String> {
    let install_dir = normalize(install_dir);
    if !is_astrolabe_install(&install_dir) {
        return Err(format!(
            "{} is not a Astrolabe install",
            install_dir.display()
        ));
    }
    let text = fs::read_to_string(install_dir.join("install.json"))
        .map_err(|e| format!("cannot read install config: {e}"))?;
    let config: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("install config is unreadable: {e}"))?;
    let launch = config
        .get("launch_path")
        .and_then(|v| v.as_str())
        .ok_or("this install has no launchable FALCON binary (placeholder payload)")?;
    let launch = normalize(Path::new(launch));
    if !launch.starts_with(&install_dir) {
        return Err("the recorded launch path points outside the install folder".to_string());
    }
    if !is_executable(&launch) {
        return Err(format!("{} is not an executable file", launch.display()));
    }
    Ok(launch)
}

/// Launch the installed FALCON, detached. Validation is
/// resolve_launch; spawning itself is the only side effect.
pub fn launch(install_dir: &Path) -> Result<PathBuf, String> {
    let launch = resolve_launch(install_dir)?;
    std::process::Command::new(&launch)
        .current_dir(install_dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("cannot launch {}: {e}", launch.display()))?;
    Ok(launch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Throwaway folder tree, removed on drop. Tests never touch
    /// a real home directory or live FALCON data.
    struct Sandbox {
        root: PathBuf,
    }

    impl Sandbox {
        fn new(label: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::SeqCst);
            let root = std::env::temp_dir()
                .join(format!("astrolabe-test-{label}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).unwrap();
            Sandbox { root }
        }

        fn env(&self) -> InstallEnv {
            InstallEnv {
                home: Some(self.root.join("home")),
                exe_dir: Some(self.root.join("astrolabe")),
                payload_dir: None,
                applications_dir: Some(
                    self.root
                        .join("home")
                        .join(".local")
                        .join("share")
                        .join("applications"),
                ),
            }
        }

        fn payload(&self) -> PathBuf {
            let payload = self.root.join("payload");
            fs::create_dir_all(payload.join("share")).unwrap();
            let binary = payload.join("falcon-gui");
            fs::write(&binary, "#!/bin/sh\necho falcon\n").unwrap();
            set_executable(&binary).unwrap();
            fs::write(payload.join("share").join("notes.txt"), "payload notes\n").unwrap();
            payload
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn request(mode: &str) -> PlanRequest {
        PlanRequest {
            language: "ar".to_string(),
            engine: "auto".to_string(),
            auto_engine: "cpu".to_string(),
            model_name: None,
            model_size_gb: None,
            model_consent: false,
            location_mode: mode.to_string(),
            custom_path: None,
        }
    }

    fn run(
        req: &PlanRequest,
        env: &InstallEnv,
        options: &InstallOptions,
    ) -> (Result<InstallReport, String>, Vec<ProgressEvent>) {
        let mut events = Vec::new();
        let result = execute(req, env, options, &mut |event| events.push(event));
        (result, events)
    }

    #[test]
    fn per_user_placeholder_install_is_complete_and_honest() {
        let sandbox = Sandbox::new("per-user");
        let env = sandbox.env();
        let (result, events) = run(&request("per_user"), &env, &InstallOptions::default());
        let report = result.unwrap();
        let install = PathBuf::from(&report.install_dir);
        assert_eq!(install, sandbox.root.join("home/.local/share/falcon"));
        assert_eq!(report.payload_kind, "placeholder");
        assert!(report.launch_path.is_none());
        assert!(report.warnings.iter().any(|w| w == "placeholder_payload"));
        // Structure: placeholder app, data, config, uninstall.
        assert!(install.join("app/bin/falcon").is_file());
        assert!(install.join("app/README-PLACEHOLDER.txt").is_file());
        assert!(install.join("data/models").is_dir());
        assert!(is_executable(&install.join("uninstall.sh")));
        // Config carries the language choice.
        let config: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&report.config_path).unwrap()).unwrap();
        assert_eq!(config["language"], "ar");
        assert_eq!(config["payload_kind"], "placeholder");
        assert_eq!(config["model_download"], "skipped");
        // Desktop entry in the per-user applications folder.
        let desktop = PathBuf::from(report.desktop_entry.unwrap());
        assert!(desktop.starts_with(sandbox.root.join("home/.local/share/applications")));
        let text = fs::read_to_string(&desktop).unwrap();
        assert!(text.contains("Name=FALCON"));
        assert!(text.contains("placeholder"));
        assert!(text.contains(&format!("X-Astrolabe-InstallDir={}", install.display())));
        // Progress moved forward and finished at 100.
        assert!(events.windows(2).all(|w| w[1].percent >= w[0].percent));
        assert_eq!(events.last().unwrap().step, "done");
        assert_eq!(events.last().unwrap().percent, 100);
        // No staging or backup litter left behind.
        let litter: Vec<_> = fs::read_dir(install.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains("astrolabe-"))
            .collect();
        assert!(litter.is_empty());
    }

    #[test]
    fn payload_install_copies_files_and_keeps_executable_bit() {
        let sandbox = Sandbox::new("payload");
        let mut env = sandbox.env();
        env.payload_dir = Some(sandbox.payload());
        let mut req = request("custom");
        let target = sandbox.root.join("custom").join("falcon");
        req.custom_path = Some(target.display().to_string());
        req.model_name = Some("Qwen2.5-3B-Instruct".to_string());
        req.model_size_gb = Some(1.93);
        req.model_consent = true;
        let (result, _) = run(&req, &env, &InstallOptions::default());
        let report = result.unwrap();
        assert_eq!(report.payload_kind, "payload");
        assert_eq!(report.payload_files, 2);
        assert!(report.model_pending);
        assert!(report.warnings.iter().any(|w| w == "model_pending"));
        let binary = target.join("app/falcon-gui");
        assert!(is_executable(&binary));
        assert_eq!(
            fs::read_to_string(target.join("app/share/notes.txt")).unwrap(),
            "payload notes\n"
        );
        assert_eq!(
            report.launch_path.as_deref(),
            Some(binary.display().to_string().as_str())
        );
        assert_eq!(resolve_launch(&target).unwrap(), binary);
        let config: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&report.config_path).unwrap()).unwrap();
        assert_eq!(config["model_download"], "pending");
        assert_eq!(config["model_name"], "Qwen2.5-3B-Instruct");
    }

    #[test]
    fn portable_install_writes_nothing_outside_its_folder() {
        let sandbox = Sandbox::new("portable");
        let env = sandbox.env();
        fs::create_dir_all(env.exe_dir.as_ref().unwrap()).unwrap();
        let (result, _) = run(&request("portable"), &env, &InstallOptions::default());
        let report = result.unwrap();
        let install = sandbox.root.join("astrolabe/FALCON");
        assert_eq!(PathBuf::from(&report.install_dir), install);
        // Desktop entry inside the folder, applications untouched.
        assert_eq!(
            report.desktop_entry.as_deref(),
            Some(
                install
                    .join("falcon.desktop")
                    .display()
                    .to_string()
                    .as_str()
            )
        );
        assert!(!sandbox.root.join("home").exists());
    }

    #[test]
    fn system_mode_and_system_paths_are_refused() {
        let sandbox = Sandbox::new("system");
        let env = sandbox.env();
        let (result, _) = run(&request("system"), &env, &InstallOptions::default());
        assert!(result.unwrap_err().contains("administrator"));
        for path in ["/usr/local/falcon", "/etc/falcon", "/opt/falcon", "/"] {
            let mut req = request("custom");
            req.custom_path = Some(path.to_string());
            let (result, _) = run(&req, &env, &InstallOptions::default());
            assert!(result.is_err(), "{path} must be refused");
        }
        // Home itself and relative paths too.
        let mut req = request("custom");
        req.custom_path = Some(sandbox.root.join("home").display().to_string());
        assert!(run(&req, &env, &InstallOptions::default()).0.is_err());
        let mut req = request("custom");
        req.custom_path = Some("relative/falcon".to_string());
        assert!(run(&req, &env, &InstallOptions::default()).0.is_err());
    }

    #[test]
    fn existing_user_files_are_never_overwritten() {
        let sandbox = Sandbox::new("occupied");
        let env = sandbox.env();
        let target = sandbox.root.join("mine");
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("precious.txt"), "keep me").unwrap();
        let mut req = request("custom");
        req.custom_path = Some(target.display().to_string());
        let (result, _) = run(&req, &env, &InstallOptions::default());
        assert!(result.unwrap_err().contains("not a Astrolabe install"));
        assert_eq!(
            fs::read_to_string(target.join("precious.txt")).unwrap(),
            "keep me"
        );
    }

    #[test]
    fn failure_rolls_back_partial_install_and_created_parents() {
        let sandbox = Sandbox::new("rollback-fresh");
        let env = sandbox.env();
        let target = sandbox.root.join("deep/nested/falcon");
        let mut req = request("custom");
        req.custom_path = Some(target.display().to_string());
        let options = InstallOptions {
            fail_at: Some(FailPoint::CopyPayload),
        };
        let (result, events) = run(&req, &env, &options);
        assert!(result.is_err());
        assert!(!target.exists());
        // Parents Astrolabe created are gone again.
        assert!(!sandbox.root.join("deep").exists());
        assert_eq!(events.last().unwrap().step, "rollback");
    }

    #[test]
    fn failure_after_swap_restores_previous_install_and_data() {
        let sandbox = Sandbox::new("rollback-previous");
        let env = sandbox.env();
        let (first, _) = run(&request("per_user"), &env, &InstallOptions::default());
        let first = first.unwrap();
        let install = PathBuf::from(&first.install_dir);
        fs::write(install.join("data/models/mine.gguf"), "model bytes").unwrap();
        let desktop_before = fs::read_to_string(first.desktop_entry.clone().unwrap()).unwrap();

        // Second install fails at the desktop entry, after the swap.
        let options = InstallOptions {
            fail_at: Some(FailPoint::DesktopEntry),
        };
        let mut req = request("per_user");
        req.language = "fr".to_string();
        let (second, events) = run(&req, &env, &options);
        assert!(second.is_err());
        assert_eq!(events.last().unwrap().step, "rollback");
        // Previous install restored exactly: old language, data kept.
        let config: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(install.join("install.json")).unwrap())
                .unwrap();
        assert_eq!(config["language"], "ar");
        assert_eq!(
            fs::read_to_string(install.join("data/models/mine.gguf")).unwrap(),
            "model bytes"
        );
        assert_eq!(
            fs::read_to_string(first.desktop_entry.unwrap()).unwrap(),
            desktop_before
        );
    }

    #[test]
    fn reinstall_preserves_data_and_updates_language() {
        let sandbox = Sandbox::new("reinstall");
        let env = sandbox.env();
        let (first, _) = run(&request("per_user"), &env, &InstallOptions::default());
        let install = PathBuf::from(first.unwrap().install_dir);
        fs::write(install.join("data/models/mine.gguf"), "model bytes").unwrap();
        let mut req = request("per_user");
        req.language = "fr".to_string();
        let (second, _) = run(&req, &env, &InstallOptions::default());
        assert!(second.is_ok());
        assert_eq!(
            fs::read_to_string(install.join("data/models/mine.gguf")).unwrap(),
            "model bytes"
        );
        let config: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(install.join("install.json")).unwrap())
                .unwrap();
        assert_eq!(config["language"], "fr");
    }

    #[test]
    fn uninstall_script_keeps_data_by_default_and_removes_on_request() {
        let sandbox = Sandbox::new("uninstall");
        let env = sandbox.env();
        let (result, _) = run(&request("per_user"), &env, &InstallOptions::default());
        let report = result.unwrap();
        let install = PathBuf::from(&report.install_dir);
        fs::write(install.join("data/models/mine.gguf"), "model bytes").unwrap();
        let desktop = PathBuf::from(report.desktop_entry.clone().unwrap());
        assert!(desktop.exists());

        let out = std::process::Command::new("sh")
            .arg(&report.uninstall_path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!install.join("app").exists());
        assert!(!install.join("install.json").exists());
        assert!(!desktop.exists());
        // Data kept, exactly as promised.
        assert_eq!(
            fs::read_to_string(install.join("data/models/mine.gguf")).unwrap(),
            "model bytes"
        );

        // Full removal on a fresh install.
        let (result, _) = run(&request("per_user"), &env, &InstallOptions::default());
        let report = result.unwrap();
        let out = std::process::Command::new("sh")
            .arg(&report.uninstall_path)
            .arg("--remove-data")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!install.exists());
    }

    #[test]
    fn payload_symlinks_are_refused_and_nothing_is_left() {
        let sandbox = Sandbox::new("symlink");
        let mut env = sandbox.env();
        let payload = sandbox.payload();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/etc/passwd", payload.join("escape")).unwrap();
        env.payload_dir = Some(payload);
        let (result, _) = run(&request("per_user"), &env, &InstallOptions::default());
        assert!(result.unwrap_err().contains("symbolic link"));
        assert!(!sandbox.root.join("home/.local/share/falcon").exists());
    }

    #[test]
    fn launch_resolution_refuses_placeholder_and_outside_paths() {
        let sandbox = Sandbox::new("launch-guard");
        let env = sandbox.env();
        let (result, _) = run(&request("per_user"), &env, &InstallOptions::default());
        let install = PathBuf::from(result.unwrap().install_dir);
        assert!(resolve_launch(&install).is_err());
        // Tampered config pointing outside is refused.
        let config_path = install.join("install.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
        config["launch_path"] = serde_json::json!("/bin/true");
        fs::write(&config_path, config.to_string()).unwrap();
        assert!(resolve_launch(&install).unwrap_err().contains("outside"));
    }
}
