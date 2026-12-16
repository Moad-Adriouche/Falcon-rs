//! Per-OS user paths and OS random bytes: the two platform
//! primitives every crate needs and none should re-derive.
//!
//! One logic, used through `config::default_data_dir` and
//! `config::default_config_path` by the CLI and the API, and
//! available to the GUI so it stops reading `HOME` itself:
//!
//! - Linux and other XDG systems: `$XDG_DATA_HOME/falcon` and
//!   `$XDG_CONFIG_HOME/falcon/config.toml` when those variables
//!   hold absolute paths (the XDG spec says relative values are
//!   ignored), else `~/.local/share/falcon` and
//!   `~/.config/falcon/config.toml`. With no XDG variables set
//!   these are byte-identical to the historical defaults, so
//!   existing Linux installs do not move.
//! - Windows: data under `%LOCALAPPDATA%\Falcon` (models are
//!   large and machine-local, so they must not roam), config
//!   under `%APPDATA%\Falcon\config.toml`. Each falls back to
//!   the other AppData root, then to the matching folder under
//!   the user profile, so a stripped environment still lands
//!   somewhere per-user instead of next to the working
//!   directory.
//! - macOS: data and config under
//!   `~/Library/Application Support/Falcon`.
//!
//! The `FALCON_DATA_DIR` override is not read here: it stays
//! in `config::resolve_data_dir`, ahead of everything above,
//! unchanged on every OS.
//!
//! Random bytes come from the OS directly, with no new
//! dependency: `/dev/urandom` on Unix, `BCryptGenRandom` with
//! the system-preferred RNG on Windows. There is no fallback
//! to time, pid or any predictable source; a platform with no
//! wired source is an error, because these bytes become admin
//! tokens and API key secrets.

use std::ffi::OsString;
use std::path::PathBuf;

/// The path conventions of one platform family. The `*_from`
/// functions take this explicitly so unit tests can pin every
/// platform's layout from any host with a fixture environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    /// Linux and other Unix systems following the XDG base
    /// directory spec.
    Xdg,
    Windows,
    MacOs,
}

/// The platform this binary was built for.
pub fn current_platform() -> Platform {
    #[cfg(windows)]
    {
        Platform::Windows
    }
    #[cfg(target_os = "macos")]
    {
        Platform::MacOs
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        Platform::Xdg
    }
}

/// The environment variables path resolution reads. Captured
/// as a struct so tests pass a fixture instead of mutating the
/// process environment, which other tests share.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PathEnv {
    pub home: Option<OsString>,
    pub xdg_data_home: Option<OsString>,
    pub xdg_config_home: Option<OsString>,
    pub appdata: Option<OsString>,
    pub local_appdata: Option<OsString>,
    pub user_profile: Option<OsString>,
    pub home_drive: Option<OsString>,
    pub home_path: Option<OsString>,
}

impl PathEnv {
    /// Read the variables from the process environment.
    pub fn from_process() -> Self {
        Self {
            home: std::env::var_os("HOME"),
            xdg_data_home: std::env::var_os("XDG_DATA_HOME"),
            xdg_config_home: std::env::var_os("XDG_CONFIG_HOME"),
            appdata: std::env::var_os("APPDATA"),
            local_appdata: std::env::var_os("LOCALAPPDATA"),
            user_profile: std::env::var_os("USERPROFILE"),
            home_drive: std::env::var_os("HOMEDRIVE"),
            home_path: std::env::var_os("HOMEPATH"),
        }
    }
}

/// A variable that is set and non-empty, as a path. Empty
/// counts as unset everywhere except the preserved Linux
/// `HOME` quirk in `data_dir_from` / `config_dir_from`.
fn present(value: &Option<OsString>) -> Option<PathBuf> {
    value
        .as_ref()
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// An XDG base directory: honoured only when absolute, per
/// the spec. A relative value is ignored, never resolved
/// against the working directory.
fn xdg_base(value: &Option<OsString>) -> Option<PathBuf> {
    present(value).filter(|path| path.is_absolute())
}

/// The user's home directory on this platform, when the
/// environment names one. Windows reads `USERPROFILE`, then
/// `HOMEDRIVE` + `HOMEPATH`, then `HOME` (set by some Unix
/// tooling on Windows); every other platform reads `HOME`.
/// An empty value is no home at all here, so tilde expansion
/// and redaction never work with an empty prefix.
pub fn home_dir_from(platform: Platform, env: &PathEnv) -> Option<PathBuf> {
    match platform {
        Platform::Windows => present(&env.user_profile)
            .or_else(
                || match (present(&env.home_drive), present(&env.home_path)) {
                    (Some(drive), Some(path)) => {
                        let mut joined = drive.into_os_string();
                        joined.push(path.into_os_string());
                        Some(PathBuf::from(joined))
                    }
                    _ => None,
                },
            )
            .or_else(|| present(&env.home)),
        Platform::Xdg | Platform::MacOs => present(&env.home),
    }
}

/// `home_dir_from` for the running platform and environment.
pub fn home_dir() -> Option<PathBuf> {
    home_dir_from(current_platform(), &PathEnv::from_process())
}

/// The default data directory for one platform and
/// environment. Never fails: with no per-user location in the
/// environment it is `.falcon` next to the working directory,
/// the historical last resort, so a portable launch still has
/// somewhere to write.
pub fn data_dir_from(platform: Platform, env: &PathEnv) -> PathBuf {
    match platform {
        Platform::Xdg => {
            if let Some(base) = xdg_base(&env.xdg_data_home) {
                return base.join("falcon");
            }
            // `HOME` present but empty keeps the historical
            // result (`.local/share/falcon`, relative) instead
            // of the no-HOME fallback: Linux behaviour is
            // byte-identical, quirk included.
            match &env.home {
                Some(home) => PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("falcon"),
                None => PathBuf::from(".falcon"),
            }
        }
        Platform::Windows => present(&env.local_appdata)
            .or_else(|| present(&env.appdata))
            .map(|base| base.join("Falcon"))
            .or_else(|| {
                home_dir_from(platform, env)
                    .map(|home| home.join("AppData").join("Local").join("Falcon"))
            })
            .unwrap_or_else(|| PathBuf::from(".falcon")),
        Platform::MacOs => home_dir_from(platform, env)
            .map(|home| {
                home.join("Library")
                    .join("Application Support")
                    .join("Falcon")
            })
            .unwrap_or_else(|| PathBuf::from(".falcon")),
    }
}

/// `data_dir_from` for the running platform and environment.
pub fn data_dir() -> PathBuf {
    data_dir_from(current_platform(), &PathEnv::from_process())
}

/// The default config directory for one platform and
/// environment, or `None` when the environment names no
/// per-user location. `None` means built-in defaults, never
/// a config file guessed next to the working directory.
pub fn config_dir_from(platform: Platform, env: &PathEnv) -> Option<PathBuf> {
    match platform {
        Platform::Xdg => {
            if let Some(base) = xdg_base(&env.xdg_config_home) {
                return Some(base.join("falcon"));
            }
            // Same preserved empty-HOME quirk as the data dir.
            env.home
                .as_ref()
                .map(|home| PathBuf::from(home).join(".config").join("falcon"))
        }
        Platform::Windows => present(&env.appdata)
            .or_else(|| present(&env.local_appdata))
            .map(|base| base.join("Falcon"))
            .or_else(|| {
                home_dir_from(platform, env)
                    .map(|home| home.join("AppData").join("Roaming").join("Falcon"))
            }),
        Platform::MacOs => home_dir_from(platform, env).map(|home| {
            home.join("Library")
                .join("Application Support")
                .join("Falcon")
        }),
    }
}

/// `config_dir_from` for the running platform and environment.
pub fn config_dir() -> Option<PathBuf> {
    config_dir_from(current_platform(), &PathEnv::from_process())
}

/// The default config file path for one platform and
/// environment: `config.toml` inside `config_dir_from`.
pub fn config_path_from(platform: Platform, env: &PathEnv) -> Option<PathBuf> {
    config_dir_from(platform, env).map(|dir| dir.join("config.toml"))
}

/// `config_path_from` for the running platform and environment.
pub fn config_path() -> Option<PathBuf> {
    config_path_from(current_platform(), &PathEnv::from_process())
}

/// Every per-user path that must never appear in an error
/// message, log line or API response, longest first so a
/// nested path is replaced before its parent. This is the
/// whole environment picture, not `HOME` alone: on Windows
/// there is usually no `HOME`, and the profile, `APPDATA` and
/// `LOCALAPPDATA` roots are what would leak. Roots of length
/// one (`/`) are dropped, since replacing them would mangle
/// every message instead of redacting anything.
pub fn redaction_candidates_from(platform: Platform, env: &PathEnv) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut push = |path: Option<PathBuf>| {
        if let Some(path) = path {
            if path.as_os_str().len() > 1 && !candidates.contains(&path) {
                candidates.push(path);
            }
        }
    };
    // Derived locations first is not required (the sort below
    // decides), but they are the most specific, so list them
    // before the raw roots they sit under.
    push(Some(data_dir_from(platform, env)));
    push(config_dir_from(platform, env));
    push(home_dir_from(platform, env));
    push(present(&env.user_profile));
    push(present(&env.appdata));
    push(present(&env.local_appdata));
    push(present(&env.home));
    push(xdg_base(&env.xdg_data_home));
    push(xdg_base(&env.xdg_config_home));
    candidates.sort_by(|a, b| {
        b.as_os_str()
            .len()
            .cmp(&a.as_os_str().len())
            .then_with(|| a.cmp(b))
    });
    candidates
}

/// `redaction_candidates_from` for the running platform and
/// environment.
pub fn redaction_candidates() -> Vec<PathBuf> {
    redaction_candidates_from(current_platform(), &PathEnv::from_process())
}

/// Fill `buf` with bytes from the operating system's random
/// source. Fails rather than falling back to anything
/// predictable: callers turn these bytes into secrets.
pub fn fill_os_random_bytes(buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Read;
        // Read exactly the buffer: `/dev/urandom` never ends,
        // so a plain file read would grow without bound.
        let mut file = std::fs::File::open("/dev/urandom")?;
        file.read_exact(buf)
    }
    #[cfg(windows)]
    {
        // BCryptGenRandom with a null algorithm handle and
        // BCRYPT_USE_SYSTEM_PREFERRED_RNG (0x2) is the
        // documented way to get system random bytes without
        // opening a provider first. It links against the
        // system bcrypt library, so no new dependency.
        #[link(name = "bcrypt")]
        unsafe extern "system" {
            fn BCryptGenRandom(
                algorithm: *mut std::ffi::c_void,
                buffer: *mut u8,
                buffer_len: u32,
                flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        for chunk in buf.chunks_mut(u32::MAX as usize) {
            // SAFETY: the buffer pointer and length describe
            // this live chunk, the algorithm handle is null
            // as the flag requires, and the call writes at
            // most `buffer_len` bytes.
            let status = unsafe {
                BCryptGenRandom(
                    std::ptr::null_mut(),
                    chunk.as_mut_ptr(),
                    chunk.len() as u32,
                    BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                )
            };
            // NTSTATUS: zero (STATUS_SUCCESS) is the only
            // success value this call returns.
            if status != 0 {
                return Err(std::io::Error::other(format!(
                    "BCryptGenRandom failed with NTSTATUS {status:#010x}"
                )));
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = buf;
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "no OS random source is wired for this platform",
        ))
    }
}

/// `n` fresh bytes from the operating system's random source.
pub fn os_random_bytes(n: usize) -> std::io::Result<Vec<u8>> {
    let mut bytes = vec![0u8; n];
    fill_os_random_bytes(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path_env(pairs: &[(&str, &str)]) -> PathEnv {
        let mut env = PathEnv::default();
        for (key, value) in pairs {
            let slot = match *key {
                "HOME" => &mut env.home,
                "XDG_DATA_HOME" => &mut env.xdg_data_home,
                "XDG_CONFIG_HOME" => &mut env.xdg_config_home,
                "APPDATA" => &mut env.appdata,
                "LOCALAPPDATA" => &mut env.local_appdata,
                "USERPROFILE" => &mut env.user_profile,
                "HOMEDRIVE" => &mut env.home_drive,
                "HOMEPATH" => &mut env.home_path,
                other => panic!("unknown fixture variable {other}"),
            };
            *slot = Some(OsString::from(value));
        }
        env
    }

    #[test]
    fn linux_defaults_are_the_historical_paths() {
        // No XDG variables: byte-identical to the defaults
        // before this module existed, so nothing moves.
        let env = path_env(&[("HOME", "/home/test")]);
        assert_eq!(
            data_dir_from(Platform::Xdg, &env),
            PathBuf::from("/home/test/.local/share/falcon")
        );
        assert_eq!(
            config_path_from(Platform::Xdg, &env),
            Some(PathBuf::from("/home/test/.config/falcon/config.toml"))
        );
        assert_eq!(
            home_dir_from(Platform::Xdg, &env),
            Some(PathBuf::from("/home/test"))
        );
    }

    #[test]
    fn linux_xdg_bases_are_honoured_when_absolute() {
        let env = path_env(&[
            ("HOME", "/home/test"),
            ("XDG_DATA_HOME", "/data/xdg"),
            ("XDG_CONFIG_HOME", "/config/xdg"),
        ]);
        assert_eq!(
            data_dir_from(Platform::Xdg, &env),
            PathBuf::from("/data/xdg/falcon")
        );
        assert_eq!(
            config_path_from(Platform::Xdg, &env),
            Some(PathBuf::from("/config/xdg/falcon/config.toml"))
        );
        // XDG alone, with no HOME, still resolves.
        let env = path_env(&[("XDG_DATA_HOME", "/data/xdg")]);
        assert_eq!(
            data_dir_from(Platform::Xdg, &env),
            PathBuf::from("/data/xdg/falcon")
        );
    }

    #[test]
    fn linux_relative_or_empty_xdg_is_ignored() {
        // The XDG spec: relative base directories are invalid
        // and must be ignored, not resolved against the cwd.
        let env = path_env(&[
            ("HOME", "/home/test"),
            ("XDG_DATA_HOME", "relative/data"),
            ("XDG_CONFIG_HOME", ""),
        ]);
        assert_eq!(
            data_dir_from(Platform::Xdg, &env),
            PathBuf::from("/home/test/.local/share/falcon")
        );
        assert_eq!(
            config_path_from(Platform::Xdg, &env),
            Some(PathBuf::from("/home/test/.config/falcon/config.toml"))
        );
    }

    #[test]
    fn linux_without_home_falls_back_as_before() {
        let env = path_env(&[]);
        assert_eq!(data_dir_from(Platform::Xdg, &env), PathBuf::from(".falcon"));
        assert_eq!(config_path_from(Platform::Xdg, &env), None);
        assert_eq!(home_dir_from(Platform::Xdg, &env), None);
        // Present but empty HOME keeps the historical relative
        // result on Linux, while home_dir reports no home.
        let env = path_env(&[("HOME", "")]);
        assert_eq!(
            data_dir_from(Platform::Xdg, &env),
            PathBuf::from(".local/share/falcon")
        );
        assert_eq!(
            config_path_from(Platform::Xdg, &env),
            Some(PathBuf::from(".config/falcon/config.toml"))
        );
        assert_eq!(home_dir_from(Platform::Xdg, &env), None);
    }

    #[test]
    fn windows_data_is_local_and_config_roams() {
        let env = path_env(&[
            ("USERPROFILE", "/win/Users/test"),
            ("APPDATA", "/win/Users/test/AppData/Roaming"),
            ("LOCALAPPDATA", "/win/Users/test/AppData/Local"),
        ]);
        assert_eq!(
            data_dir_from(Platform::Windows, &env),
            PathBuf::from("/win/Users/test/AppData/Local").join("Falcon")
        );
        assert_eq!(
            config_path_from(Platform::Windows, &env),
            Some(
                PathBuf::from("/win/Users/test/AppData/Roaming")
                    .join("Falcon")
                    .join("config.toml")
            )
        );
        assert_eq!(
            home_dir_from(Platform::Windows, &env),
            Some(PathBuf::from("/win/Users/test"))
        );
    }

    #[test]
    fn windows_fallbacks_stay_per_user() {
        // Only the roaming root: data lands there rather than
        // next to the working directory, and vice versa.
        let env = path_env(&[("APPDATA", "/win/Roaming")]);
        assert_eq!(
            data_dir_from(Platform::Windows, &env),
            PathBuf::from("/win/Roaming").join("Falcon")
        );
        let env = path_env(&[("LOCALAPPDATA", "/win/Local")]);
        assert_eq!(
            config_path_from(Platform::Windows, &env),
            Some(
                PathBuf::from("/win/Local")
                    .join("Falcon")
                    .join("config.toml")
            )
        );
        // Only the profile: the standard AppData layout under it.
        let env = path_env(&[("USERPROFILE", "/win/Users/test")]);
        assert_eq!(
            data_dir_from(Platform::Windows, &env),
            PathBuf::from("/win/Users/test")
                .join("AppData")
                .join("Local")
                .join("Falcon")
        );
        assert_eq!(
            config_path_from(Platform::Windows, &env),
            Some(
                PathBuf::from("/win/Users/test")
                    .join("AppData")
                    .join("Roaming")
                    .join("Falcon")
                    .join("config.toml")
            )
        );
        // Nothing at all: the historical last resort.
        let env = path_env(&[]);
        assert_eq!(
            data_dir_from(Platform::Windows, &env),
            PathBuf::from(".falcon")
        );
        assert_eq!(config_path_from(Platform::Windows, &env), None);
        assert_eq!(home_dir_from(Platform::Windows, &env), None);
    }

    #[test]
    fn windows_home_falls_back_to_drive_and_path() {
        let env = path_env(&[("HOMEDRIVE", "C:"), ("HOMEPATH", "\\Users\\test")]);
        assert_eq!(
            home_dir_from(Platform::Windows, &env),
            Some(PathBuf::from("C:\\Users\\test"))
        );
        // USERPROFILE wins over the pair when both are set.
        let env = path_env(&[
            ("USERPROFILE", "/win/Users/test"),
            ("HOMEDRIVE", "C:"),
            ("HOMEPATH", "\\Users\\other"),
        ]);
        assert_eq!(
            home_dir_from(Platform::Windows, &env),
            Some(PathBuf::from("/win/Users/test"))
        );
    }

    #[test]
    fn macos_uses_application_support() {
        let env = path_env(&[("HOME", "/Users/test")]);
        let base = PathBuf::from("/Users/test")
            .join("Library")
            .join("Application Support")
            .join("Falcon");
        assert_eq!(data_dir_from(Platform::MacOs, &env), base);
        assert_eq!(
            config_path_from(Platform::MacOs, &env),
            Some(base.join("config.toml"))
        );
        let env = path_env(&[]);
        assert_eq!(
            data_dir_from(Platform::MacOs, &env),
            PathBuf::from(".falcon")
        );
        assert_eq!(config_path_from(Platform::MacOs, &env), None);
    }

    #[test]
    fn redaction_candidates_cover_every_root_longest_first() {
        let env = path_env(&[
            ("USERPROFILE", "/win/Users/test"),
            ("APPDATA", "/win/Users/test/AppData/Roaming"),
            ("LOCALAPPDATA", "/win/Users/test/AppData/Local"),
        ]);
        let candidates = redaction_candidates_from(Platform::Windows, &env);
        for expected in [
            "/win/Users/test",
            "/win/Users/test/AppData/Roaming",
            "/win/Users/test/AppData/Local",
        ] {
            assert!(
                candidates.contains(&PathBuf::from(expected)),
                "missing {expected} in {candidates:?}"
            );
        }
        // Longest first, so the data dir is replaced before
        // the profile root it sits under.
        let lengths: Vec<usize> = candidates.iter().map(|p| p.as_os_str().len()).collect();
        assert!(lengths.windows(2).all(|pair| pair[0] >= pair[1]));
        // No duplicates, even though the derived config dir
        // and a raw root can coincide on some platforms.
        let mut deduped = candidates.clone();
        deduped.dedup();
        assert_eq!(candidates, deduped);

        let env = path_env(&[
            ("HOME", "/home/test"),
            ("XDG_DATA_HOME", "/data/xdg"),
            ("XDG_CONFIG_HOME", "/config/xdg"),
        ]);
        let candidates = redaction_candidates_from(Platform::Xdg, &env);
        for expected in ["/home/test", "/data/xdg", "/config/xdg"] {
            assert!(
                candidates.contains(&PathBuf::from(expected)),
                "missing {expected} in {candidates:?}"
            );
        }
    }

    #[test]
    fn os_random_bytes_are_fresh_and_sized() {
        let first = os_random_bytes(32).unwrap();
        let second = os_random_bytes(32).unwrap();
        assert_eq!(first.len(), 32);
        assert_ne!(first, second);
        assert!(os_random_bytes(0).unwrap().is_empty());
        let mut buf = [0u8; 24];
        fill_os_random_bytes(&mut buf).unwrap();
        assert_ne!(buf, [0u8; 24]);
    }
}
