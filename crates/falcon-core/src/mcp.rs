//! MCP server registry and a minimal JSON-RPC 2.0 client over stdio.
//!
//! Shared by the CLI and the GUI so both read and write one
//! registry file (`<data dir>/mcp_servers.json`). Callers that
//! only need one operation against the file should use the
//! one-shot helpers at the bottom of this module
//! (`list_server_views`, `add_server`, `remove_server`,
//! `set_server_enabled`, `ping_server`, `list_server_tools`);
//! they load, change and save under the file lock in one step.
//!
//! Scope: registry + lifecycle + inspection only. FALCON does not
//! bridge MCP tools into chat or generation, and there is no
//! `tools/call` here; tool execution needs its own approval
//! design and is not built here. A disabled server is never
//! spawned: `ping` and `list_tools` refuse it by name.
//!
//! Env values can be secrets. Anything shown to a user or sent
//! to a frontend must go through [`McpServerView`], which carries
//! env key names only, never the values. [`McpServer`] itself
//! serializes the real values because that is the on-disk shape.
//!
//! The registry file can hold server env values, so it is
//! written 0600. Saves are guarded against other processes
//! writing at the same time: an advisory lock file serializes
//! writers, the write itself is atomic (unique temp file,
//! fsync, rename, fsync of the directory), and a registry
//! loaded from disk merges on save, applying only this copy's
//! changes onto the current file so a server another process
//! added is not lost and one it removed is not brought back.
//! Two processes changing the same server still resolve as
//! last-writer-wins for that server.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::error::{FalconError, Result};
use serde::{Deserialize, Serialize};

/// Where the MCP registry lives inside a data dir:
/// `<data dir>/mcp_servers.json`. Callers with a config in
/// hand pass
/// `config::resolve_data_dir(Some(&config.data_dir))`
/// so an explicit `--config` file decides the location.
pub fn registry_path_in(data_dir: &Path) -> PathBuf {
    data_dir.join("mcp_servers.json")
}

/// The MCP registry path when no config is in hand, through
/// the one resolution path (env var, then the default config
/// file's `data_dir`, then the built-in default). Before
/// v0.0.6 this hardcoded the built-in default, so a custom
/// `data_dir` moved run history but not the MCP registry.
pub fn default_registry_path() -> PathBuf {
    registry_path_in(&crate::config::resolved_data_dir())
}

/// Timeout for one JSON-RPC round trip over stdio.
const RPC_TIMEOUT: Duration = Duration::from_secs(10);

/// One registered MCP server. Only the stdio transport is supported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServer {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Environment for the spawned server. Values can be
    /// secrets: never render them back to a user or a
    /// frontend, use [`McpServer::view`] for display.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub transport: String,
    pub enabled: bool,
}

impl McpServer {
    /// Build a new stdio server entry. The name is validated.
    pub fn new(
        name: &str,
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
    ) -> Result<Self> {
        validate_name(name)?;
        Ok(Self {
            name: name.to_string(),
            command,
            args,
            env,
            transport: "stdio".to_string(),
            enabled: true,
        })
    }

    /// The display shape: everything a list or edit form may
    /// show, with env reduced to key names so a secret value
    /// cannot leak through a serialized view.
    pub fn view(&self) -> McpServerView {
        McpServerView {
            name: self.name.clone(),
            command: self.command.clone(),
            args: self.args.clone(),
            env_keys: self.env.keys().cloned().collect(),
            transport: self.transport.clone(),
            enabled: self.enabled,
        }
    }
}

/// One registered MCP server as shown to a user. Env values
/// are deliberately absent; `env_keys` says which variables
/// are set, sorted by name, and nothing about their values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerView {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env_keys: Vec<String>,
    pub transport: String,
    pub enabled: bool,
}

/// A server name holds lowercase letters, digits, dash and
/// underscore only, and must not be empty.
pub fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(FalconError::Internal(
            "MCP server name must not be empty".to_string(),
        ));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
    {
        return Err(FalconError::Internal(format!(
            "invalid MCP server name '{name}': use lowercase letters, digits, '-' and '_' only"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct StoredRegistry {
    #[serde(default)]
    servers: Vec<McpServer>,
}

/// The in-memory MCP registry, keyed by server name.
#[derive(Debug, Default)]
pub struct McpRegistry {
    servers: BTreeMap<String, McpServer>,
    /// The servers as loaded from disk, and from where. `save`
    /// diffs against this to merge instead of overwriting; a
    /// registry built from scratch has no baseline and merges
    /// as pure additions. See the module docs.
    base: Option<(PathBuf, BTreeMap<String, McpServer>)>,
}

// Cross-process write safety. The same small lock + atomic
// write pair is still repeated in the API key store, the model
// registry and the conversation store; this copy now lives in
// falcon-core, so those stores can adopt it later without a
// new crate. They have not been migrated yet.

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// How long a writer waits for the lock before giving up. The
/// critical sections are one small file read plus write, so
/// this is generous; hitting it means something is stuck.
const LOCK_TIMEOUT: Duration = Duration::from_secs(5);
/// A lock file older than this is treated as abandoned (the
/// holder crashed) and taken over. Far longer than any real
/// critical section, so a live holder is never stolen from.
const LOCK_STALE_AFTER: Duration = Duration::from_secs(30);

fn io_err(path: &Path, source: std::io::Error) -> FalconError {
    FalconError::Io {
        path: Some(path.to_path_buf()),
        source,
    }
}

fn ensure_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
        }
    }
    Ok(())
}

/// Advisory lock: `<file>.lock` created with `create_new`, so
/// exactly one process (or thread) holds it. The file holds a
/// unique token; dropping the guard removes the file only when
/// the token is still ours, so a lock that was taken over as
/// stale is never deleted from under its new holder.
struct FileLock {
    lock_path: PathBuf,
    token: String,
}

impl FileLock {
    fn acquire(path: &Path) -> Result<Self> {
        Self::acquire_with(path, LOCK_TIMEOUT, LOCK_STALE_AFTER)
    }

    fn acquire_with(path: &Path, timeout: Duration, stale_after: Duration) -> Result<Self> {
        ensure_parent(path)?;
        let lock_path = lock_path_for(path);
        let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let token = format!("{}-{n}", std::process::id());
        let deadline = Instant::now() + timeout;
        loop {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut file) => {
                    let _ = file.write_all(token.as_bytes());
                    let _ = file.sync_all();
                    return Ok(Self { lock_path, token });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if lock_is_stale(&lock_path, stale_after) {
                        // Re-check before removing: another
                        // waiter may have taken over already and
                        // the file we saw is gone or replaced.
                        let seen = fs::read_to_string(&lock_path).unwrap_or_default();
                        if lock_is_stale(&lock_path, stale_after)
                            && fs::read_to_string(&lock_path).unwrap_or_default() == seen
                        {
                            let _ = fs::remove_file(&lock_path);
                            continue;
                        }
                    }
                    if Instant::now() >= deadline {
                        return Err(FalconError::Internal(format!(
                            "timed out waiting for the lock on {} ({}); \
                             another falcon process may be writing it",
                            path.display(),
                            lock_path.display()
                        )));
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => return Err(io_err(&lock_path, e)),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        if fs::read_to_string(&self.lock_path).is_ok_and(|text| text == self.token) {
            let _ = fs::remove_file(&self.lock_path);
        }
    }
}

fn lock_path_for(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".lock");
    path.with_file_name(name)
}

fn lock_is_stale(lock_path: &Path, stale_after: Duration) -> bool {
    fs::metadata(lock_path)
        .and_then(|meta| meta.modified())
        .and_then(|modified| modified.elapsed().map_err(std::io::Error::other))
        .is_ok_and(|age| age >= stale_after)
}

/// Write `text` to `path` so readers only ever see the old
/// file or the new one: unique temp file in the same
/// directory (pid plus counter, so concurrent writers never
/// share a temp name), 0600 because env values can be
/// secrets, fsync, rename, then fsync the directory so the
/// rename itself survives a crash.
fn atomic_write(path: &Path, text: &str) -> Result<()> {
    ensure_parent(path)?;
    let n = TMP_COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp_name = path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".tmp-{}-{n}-{nanos}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let write = |tmp: &Path| -> Result<()> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(tmp)
            .map_err(|e| io_err(tmp, e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(|e| io_err(tmp, e))?;
        }
        file.write_all(text.as_bytes())
            .map_err(|e| io_err(tmp, e))?;
        file.sync_all().map_err(|e| io_err(tmp, e))?;
        Ok(())
    };
    if let Err(e) = write(&tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        io_err(path, e)
    })?;
    // Best effort: some filesystems refuse to sync a directory.
    if let Some(parent) = path.parent() {
        if let Ok(dir) = fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

impl McpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a server. A duplicate name is an error.
    pub fn add(&mut self, server: McpServer) -> Result<()> {
        if self.servers.contains_key(&server.name) {
            return Err(FalconError::Internal(format!(
                "MCP server '{}' is already registered",
                server.name
            )));
        }
        self.servers.insert(server.name.clone(), server);
        Ok(())
    }

    /// Remove a server by name. Returns it, or `None`.
    pub fn remove(&mut self, name: &str) -> Option<McpServer> {
        self.servers.remove(name)
    }

    /// Enable or disable a server. Unknown names are an error.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> Result<()> {
        match self.servers.get_mut(name) {
            Some(server) => {
                server.enabled = enabled;
                Ok(())
            }
            None => Err(FalconError::Internal(format!(
                "unknown MCP server '{name}'"
            ))),
        }
    }

    pub fn get(&self, name: &str) -> Option<&McpServer> {
        self.servers.get(name)
    }

    /// All servers, sorted by name.
    pub fn list(&self) -> Vec<&McpServer> {
        self.servers.values().collect()
    }

    /// All servers in display shape, sorted by name, env
    /// values masked out. This is what a GUI list should use.
    pub fn views(&self) -> Vec<McpServerView> {
        self.servers.values().map(McpServer::view).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.servers.is_empty()
    }

    /// Write the registry to disk, merging with whatever is
    /// there now (see the module docs). Creates the parent
    /// directory when needed. A corrupt file on disk is an
    /// error rather than something to silently overwrite:
    /// move it aside to start over.
    pub fn save(&self, path: &Path) -> Result<()> {
        let _lock = FileLock::acquire(path)?;
        self.save_locked(path)
    }

    /// `save` with the lock already held, for `update`.
    fn save_locked(&self, path: &Path) -> Result<()> {
        // Start from the file as it is now, then apply only
        // this copy's changes against its loaded baseline.
        // Servers this copy never touched keep the on-disk
        // version, whoever wrote it last.
        let mut merged = Self::load(path)?.servers;
        let empty = BTreeMap::new();
        let base = match &self.base {
            Some((base_path, base)) if base_path == path => base,
            _ => &empty,
        };
        for name in base.keys() {
            if !self.servers.contains_key(name) {
                merged.remove(name);
            }
        }
        for (name, server) in &self.servers {
            if base.get(name) == Some(server) {
                continue;
            }
            // Deleted by another writer since we loaded: the
            // deletion wins over our edit, so a removed server
            // is never brought back by a stale copy.
            if base.contains_key(name) && !merged.contains_key(name) {
                continue;
            }
            merged.insert(name.clone(), server.clone());
        }
        let stored = StoredRegistry {
            servers: merged.values().cloned().collect(),
        };
        let text = serde_json::to_string_pretty(&stored).map_err(|e| {
            FalconError::Internal(format!("failed to render MCP registry JSON: {e}"))
        })?;
        atomic_write(path, &text)
    }

    /// Load, change, and save as one locked step: the closure
    /// sees the file as it is now, and no other writer can
    /// slip in between. Prefer this over a separate `load`
    /// plus `save` for new callers. The closure must not call
    /// `save` or `update` itself; the lock is already held
    /// and it would wait for itself.
    pub fn update<T>(path: &Path, change: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let _lock = FileLock::acquire(path)?;
        let mut registry = Self::load(path)?;
        let out = change(&mut registry)?;
        registry.save_locked(path)?;
        Ok(out)
    }

    /// Read the registry back. A missing file means an empty
    /// registry, not an error. The loaded servers are kept as
    /// the merge baseline for `save`.
    pub fn load(path: &Path) -> Result<Self> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut registry = Self::new();
                registry.base = Some((path.to_path_buf(), BTreeMap::new()));
                return Ok(registry);
            }
            Err(e) => {
                return Err(FalconError::Io {
                    path: Some(path.to_path_buf()),
                    source: e,
                });
            }
        };
        let stored: StoredRegistry = serde_json::from_str(&text).map_err(|e| {
            FalconError::Internal(format!(
                "failed to parse MCP registry '{}': {e}",
                path.display()
            ))
        })?;
        let mut registry = Self::new();
        for server in stored.servers {
            validate_name(&server.name).map_err(|_| {
                FalconError::Internal(format!(
                    "MCP registry '{}' has an invalid server name '{}'",
                    path.display(),
                    server.name
                ))
            })?;
            if server.transport != "stdio" {
                return Err(FalconError::Internal(format!(
                    "MCP registry '{}' has unsupported transport '{}' for server '{}'",
                    path.display(),
                    server.transport,
                    server.name
                )));
            }
            if registry.servers.contains_key(&server.name) {
                return Err(FalconError::Internal(format!(
                    "MCP registry '{}' lists server '{}' twice",
                    path.display(),
                    server.name
                )));
            }
            registry.servers.insert(server.name.clone(), server);
        }
        registry.base = Some((path.to_path_buf(), registry.servers.clone()));
        Ok(registry)
    }
}

/// What `initialize` reported about the server.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerInfo {
    pub name: Option<String>,
    pub version: Option<String>,
}

/// One tool from `tools/list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
}

/// A minimal JSON-RPC 2.0 client over a server's stdio.
/// Newline-delimited JSON, incrementing request ids, 10s timeout
/// per round trip. The child is killed when the session ends or
/// when a call times out.
pub struct StdioSession {
    child: Child,
    stdin: std::process::ChildStdin,
    lines: mpsc::Receiver<String>,
    next_id: u64,
    /// Per round trip. A field rather than the constant so
    /// tests can use a short timeout against a silent server.
    timeout: Duration,
}

impl StdioSession {
    /// Spawn the server. The server's own stderr is dropped so a
    /// chatty server cannot pollute the CLI output.
    pub fn spawn(server: &McpServer) -> Result<Self> {
        let mut child = Command::new(&server.command)
            .args(&server.args)
            .envs(&server.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| FalconError::Io {
                path: None,
                source: e,
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| FalconError::Internal("spawned MCP server has no stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| FalconError::Internal("spawned MCP server has no stdout".to_string()))?;
        // One reader thread so the timeout applies to the wait,
        // not to a blocking read.
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(line) => {
                        if tx.send(line).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            lines: rx,
            next_id: 1,
            timeout: RPC_TIMEOUT,
        })
    }

    /// Send one request and wait for the matching response.
    /// Server notifications (no matching id) are skipped.
    fn request(&mut self, method: &str, params: serde_json::Value) -> Result<serde_json::Value> {
        let id = self.next_id;
        self.next_id += 1;
        let text = serde_json::to_string(&serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))
        .map_err(|e| FalconError::Internal(format!("failed to render JSON-RPC request: {e}")))?;
        writeln!(self.stdin, "{text}").map_err(|e| FalconError::Io {
            path: None,
            source: e,
        })?;
        self.stdin.flush().map_err(|e| FalconError::Io {
            path: None,
            source: e,
        })?;
        loop {
            let line = match self.lines.recv_timeout(self.timeout) {
                Ok(line) => line,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return Err(FalconError::Internal(format!(
                        "timed out after {:?} waiting for '{method}' from the MCP server",
                        self.timeout
                    )));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(FalconError::Internal(
                        "MCP server closed its stdout before answering".to_string(),
                    ));
                }
            };
            let value: serde_json::Value = match serde_json::from_str(&line) {
                Ok(value) => value,
                Err(_) => continue,
            };
            if value.get("id").and_then(|v| v.as_u64()) != Some(id) {
                continue;
            }
            if let Some(error) = value.get("error") {
                let code = error
                    .get("code")
                    .and_then(|c| c.as_i64())
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "?".to_string());
                let message = error
                    .get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or("unknown error");
                return Err(FalconError::Internal(format!(
                    "MCP server returned JSON-RPC error {code}: {message}"
                )));
            }
            return value.get("result").cloned().ok_or_else(|| {
                FalconError::Internal(format!("MCP server response to '{method}' has no result"))
            });
        }
    }

    /// Send the `initialize` handshake and report the server's
    /// own name and version when it gives them.
    pub fn initialize(&mut self) -> Result<ServerInfo> {
        let result = self.request(
            "initialize",
            serde_json::json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "falcon", "version": env!("CARGO_PKG_VERSION")},
            }),
        )?;
        // The handshake is complete once the server answers; the
        // notification needs no reply.
        let notification = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        });
        let _ = writeln!(self.stdin, "{notification}");
        let _ = self.stdin.flush();
        let info = result.get("serverInfo").cloned().unwrap_or_default();
        Ok(ServerInfo {
            name: info
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            version: info
                .get("version")
                .and_then(|v| v.as_str())
                .map(str::to_string),
        })
    }

    /// List the server's tools. The raw JSON is returned too,
    /// so callers can show it unchanged (CLI `--json`) or read
    /// fields `McpTool` does not model.
    pub fn tools_list(&mut self) -> Result<(Vec<McpTool>, serde_json::Value)> {
        let result = self.request("tools/list", serde_json::json!({}))?;
        let raw_tools = result.get("tools").cloned().unwrap_or_default();
        let tools: Vec<McpTool> = serde_json::from_value(raw_tools.clone()).map_err(|e| {
            FalconError::Internal(format!("MCP server returned an unreadable tool list: {e}"))
        })?;
        Ok((tools, raw_tools))
    }

    /// Kill the child and wait for it. Best effort; errors here
    /// must not hide the session result.
    pub fn close(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for StdioSession {
    /// A session dropped without `close` (early return, panic
    /// in a caller) still reaps its server instead of leaving
    /// it running with nobody reading its stdout. Killing an
    /// already closed child is a no-op error, ignored here.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A disabled server is never spawned. The message matches
/// what the CLI has always printed for this case.
fn require_enabled(server: &McpServer) -> Result<()> {
    if server.enabled {
        Ok(())
    } else {
        Err(FalconError::Internal(format!(
            "MCP server '{}' is disabled (enable it first)",
            server.name
        )))
    }
}

/// Spawn a server, run `initialize`, kill it. Reports the
/// server's name and version when present. Refuses a disabled
/// server without spawning it.
pub fn ping(server: &McpServer) -> Result<ServerInfo> {
    require_enabled(server)?;
    let mut session = StdioSession::spawn(server)?;
    let info = session.initialize();
    session.close();
    info
}

/// Spawn a server, run `initialize` then `tools/list`, kill
/// it. The raw tools JSON rides along so a caller can show
/// fields this crate does not model, such as `inputSchema`.
/// Refuses a disabled server without spawning it.
pub fn list_tools(server: &McpServer) -> Result<(Vec<McpTool>, serde_json::Value)> {
    require_enabled(server)?;
    let mut session = StdioSession::spawn(server)?;
    let outcome = session.initialize().and_then(|_| session.tools_list());
    session.close();
    outcome
}

// One-shot helpers against the registry file, for callers
// with no registry in hand (the GUI commands). Each write is
// one locked load-change-save through `McpRegistry::update`,
// so a GUI add and a CLI add at the same moment lose nothing.
// `path` is the registry file, from `registry_path_in` or
// `default_registry_path`.

/// Every registered server in display shape, env masked.
pub fn list_server_views(path: &Path) -> Result<Vec<McpServerView>> {
    Ok(McpRegistry::load(path)?.views())
}

/// Register a server. A duplicate name is an error and the
/// file is left unchanged.
pub fn add_server(path: &Path, server: McpServer) -> Result<()> {
    McpRegistry::update(path, |registry| registry.add(server))
}

/// Remove a server by name and return it. An unknown name is
/// an error and the file is left unchanged.
pub fn remove_server(path: &Path, name: &str) -> Result<McpServer> {
    McpRegistry::update(path, |registry| {
        registry
            .remove(name)
            .ok_or_else(|| FalconError::Internal(format!("unknown MCP server '{name}'")))
    })
}

/// Enable or disable a server. An unknown name is an error
/// and the file is left unchanged.
pub fn set_server_enabled(path: &Path, name: &str, enabled: bool) -> Result<()> {
    McpRegistry::update(path, |registry| registry.set_enabled(name, enabled))
}

/// The registered server with this name, ready to spawn, or
/// the same unknown/disabled errors the CLI prints.
fn spawnable_server(path: &Path, name: &str) -> Result<McpServer> {
    let registry = McpRegistry::load(path)?;
    let server = registry
        .get(name)
        .ok_or_else(|| FalconError::Internal(format!("unknown MCP server '{name}'")))?;
    require_enabled(server)?;
    Ok(server.clone())
}

/// Ping a registered server by name: load, check it exists
/// and is enabled, spawn, `initialize`, kill.
pub fn ping_server(path: &Path, name: &str) -> Result<ServerInfo> {
    ping(&spawnable_server(path, name)?)
}

/// List a registered server's tools by name: load, check it
/// exists and is enabled, spawn, `initialize`, `tools/list`,
/// kill. Raw tools JSON included, as in [`list_tools`].
pub fn list_server_tools(path: &Path, name: &str) -> Result<(Vec<McpTool>, serde_json::Value)> {
    list_tools(&spawnable_server(path, name)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn tmp_path(name: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("falcon-mcp-test-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn server(name: &str) -> McpServer {
        McpServer::new(
            name,
            "python3".to_string(),
            vec!["-u".into()],
            BTreeMap::new(),
        )
        .unwrap()
    }

    #[test]
    fn registry_path_honors_a_custom_data_dir() {
        let dir = tmp_path("custom-data");
        // A config with a custom data_dir resolves the
        // registry inside it, not under the built-in default.
        let config = crate::config::FalconConfig::from_toml(
            &format!("data_dir = {:?}\n", dir.to_string_lossy()),
            None,
        )
        .unwrap();
        let resolved = crate::config::resolve_data_dir(Some(&config.data_dir));
        // FALCON_DATA_DIR outranks the config file when set.
        let expected = std::env::var_os("FALCON_DATA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| dir.clone());
        assert_eq!(
            registry_path_in(&resolved),
            expected.join("mcp_servers.json")
        );
        assert_eq!(registry_path_in(&dir), dir.join("mcp_servers.json"));
        // The no-config helper is the same file name under
        // whatever the one resolution path returns.
        assert_eq!(
            default_registry_path(),
            registry_path_in(&crate::config::resolved_data_dir())
        );
    }

    #[test]
    fn valid_names_pass() {
        for name in ["a", "fs-1", "my_server", "abc123", "x-y_z-9"] {
            assert!(validate_name(name).is_ok(), "'{name}' should be valid");
        }
    }

    #[test]
    fn invalid_names_fail() {
        for name in [
            "",
            "Has Space",
            "UPPER",
            "has.dot",
            "has/slash",
            "has:colon",
        ] {
            assert!(validate_name(name).is_err(), "'{name}' should be invalid");
        }
    }

    #[test]
    fn add_duplicate_is_an_error() {
        let mut registry = McpRegistry::new();
        registry.add(server("one")).unwrap();
        assert!(registry.add(server("one")).is_err());
        assert_eq!(registry.list().len(), 1);
    }

    #[test]
    fn remove_returns_the_server() {
        let mut registry = McpRegistry::new();
        registry.add(server("one")).unwrap();
        assert!(registry.remove("one").is_some());
        assert!(registry.remove("one").is_none());
        assert!(registry.is_empty());
    }

    #[test]
    fn enable_and_disable_flip_the_flag() {
        let mut registry = McpRegistry::new();
        registry.add(server("one")).unwrap();
        assert!(registry.get("one").unwrap().enabled);
        registry.set_enabled("one", false).unwrap();
        assert!(!registry.get("one").unwrap().enabled);
        registry.set_enabled("one", true).unwrap();
        assert!(registry.get("one").unwrap().enabled);
        assert!(registry.set_enabled("missing", false).is_err());
    }

    #[test]
    fn save_and_load_round_trip() {
        let mut registry = McpRegistry::new();
        let mut env = BTreeMap::new();
        env.insert("TOKEN".to_string(), "secret".to_string());
        let entry = McpServer::new(
            "fs",
            "/usr/bin/npx".to_string(),
            vec![
                "-y".into(),
                "@modelcontextprotocol/server-filesystem".into(),
            ],
            env,
        )
        .unwrap();
        registry.add(entry).unwrap();
        registry.add(server("disabled-one")).unwrap();
        registry.set_enabled("disabled-one", false).unwrap();
        let file = tmp_path("mcp_servers.json");
        registry.save(&file).unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains("filesystem"));
        let loaded = McpRegistry::load(&file).unwrap();
        assert_eq!(loaded.list().len(), 2);
        let fs = loaded.get("fs").unwrap();
        assert_eq!(fs.command, "/usr/bin/npx");
        assert_eq!(fs.args.len(), 2);
        assert_eq!(fs.env.get("TOKEN").map(String::as_str), Some("secret"));
        assert_eq!(fs.transport, "stdio");
        assert!(fs.enabled);
        assert!(!loaded.get("disabled-one").unwrap().enabled);
    }

    #[test]
    fn stale_copies_merge_instead_of_overwriting() {
        // Two processes load the same file, then save in turn:
        // the second save keeps the first one's addition and
        // does not resurrect the server it removed.
        let file = tmp_path("mcp_servers.json");
        let mut seed = McpRegistry::new();
        seed.add(server("one")).unwrap();
        seed.save(&file).unwrap();

        let mut first = McpRegistry::load(&file).unwrap();
        let mut second = McpRegistry::load(&file).unwrap();
        first.remove("one");
        first.add(server("two")).unwrap();
        first.save(&file).unwrap();
        second.add(server("three")).unwrap();
        second.set_enabled("one", false).unwrap();
        second.save(&file).unwrap();

        // "one" stays removed even though the stale copy
        // edited it: deletion by one writer wins over an edit
        // by another, never a resurrection.
        let loaded = McpRegistry::load(&file).unwrap();
        let names: Vec<&str> = loaded.list().iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["three", "two"]);
    }

    #[test]
    fn concurrent_updates_lose_nothing_and_file_is_private() {
        let file = tmp_path("mcp_servers.json");
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for n in 0..4 {
            let file = file.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..5 {
                    let entry = server(&format!("srv-{n}-{i}"));
                    McpRegistry::update(&file, |registry| registry.add(entry)).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(McpRegistry::load(&file).unwrap().list().len(), 20);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let leftovers: Vec<String> = std::fs::read_dir(file.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-") || name.ends_with(".lock"))
            .collect();
        assert!(leftovers.is_empty(), "left behind: {leftovers:?}");
    }

    #[test]
    fn load_missing_file_is_an_empty_registry() {
        let loaded = McpRegistry::load(&tmp_path("nope.json")).unwrap();
        assert!(loaded.is_empty());
    }

    #[test]
    fn load_broken_json_is_an_error() {
        let file = tmp_path("broken.json");
        std::fs::write(&file, "{not json").unwrap();
        assert!(McpRegistry::load(&file).is_err());
    }

    #[test]
    fn load_rejects_unknown_transport() {
        let file = tmp_path("transport.json");
        std::fs::write(
            &file,
            r#"{"servers": [{"name": "x", "command": "true", "transport": "sse", "enabled": true}]}"#,
        )
        .unwrap();
        assert!(McpRegistry::load(&file).is_err());
    }

    #[test]
    fn load_rejects_duplicate_and_invalid_names() {
        let file = tmp_path("dup.json");
        std::fs::write(
            &file,
            r#"{"servers": [
                {"name": "x", "command": "true", "transport": "stdio", "enabled": true},
                {"name": "x", "command": "true", "transport": "stdio", "enabled": true}
            ]}"#,
        )
        .unwrap();
        assert!(McpRegistry::load(&file).is_err());
        std::fs::write(
            &file,
            r#"{"servers": [{"name": "Bad Name", "command": "true", "transport": "stdio", "enabled": true}]}"#,
        )
        .unwrap();
        assert!(McpRegistry::load(&file).is_err());
    }

    #[test]
    fn view_masks_env_values() {
        let mut env = BTreeMap::new();
        env.insert("API_TOKEN".to_string(), "s3cr3t-value".to_string());
        env.insert("REGION".to_string(), "eu".to_string());
        let entry = McpServer::new("fs", "npx".to_string(), vec!["-y".into()], env).unwrap();
        let view = entry.view();
        assert_eq!(view.env_keys, vec!["API_TOKEN", "REGION"]);
        let text = serde_json::to_string(&view).unwrap();
        assert!(text.contains("API_TOKEN"), "key names stay visible: {text}");
        assert!(!text.contains("s3cr3t-value"), "env value leaked: {text}");
        assert!(!text.contains("\"eu\""), "env value leaked: {text}");
    }

    #[test]
    fn one_shot_helpers_round_trip() {
        let file = tmp_path("mcp_servers.json");
        assert!(list_server_views(&file).unwrap().is_empty());

        add_server(&file, server("one")).unwrap();
        // A duplicate add errors and leaves the file as it was.
        assert!(add_server(&file, server("one")).is_err());
        let views = list_server_views(&file).unwrap();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].name, "one");
        assert!(views[0].enabled);

        set_server_enabled(&file, "one", false).unwrap();
        assert!(!list_server_views(&file).unwrap()[0].enabled);
        assert!(set_server_enabled(&file, "missing", true).is_err());
        // Disabled and unknown servers are refused by name
        // before anything is spawned.
        let err = ping_server(&file, "one").unwrap_err().to_string();
        assert!(err.contains("disabled"), "unexpected error: {err}");
        let err = list_server_tools(&file, "missing").unwrap_err().to_string();
        assert!(
            err.contains("unknown MCP server"),
            "unexpected error: {err}"
        );

        let removed = remove_server(&file, "one").unwrap();
        assert_eq!(removed.name, "one");
        assert!(remove_server(&file, "one").is_err());
        assert!(list_server_views(&file).unwrap().is_empty());
    }

    #[test]
    fn disabled_server_is_not_spawned() {
        // The command does not exist, so a spawn attempt would
        // fail with an IO error; the disabled refusal must win.
        let mut entry = McpServer::new(
            "off",
            "/nonexistent/falcon-mcp-fixture".to_string(),
            Vec::new(),
            BTreeMap::new(),
        )
        .unwrap();
        entry.enabled = false;
        let err = ping(&entry).unwrap_err().to_string();
        assert!(err.contains("disabled"), "unexpected error: {err}");
        let err = list_tools(&entry).unwrap_err().to_string();
        assert!(err.contains("disabled"), "unexpected error: {err}");
    }

    /// A throwaway stdio MCP server, written to a temp file
    /// and run with python3. Modes: `normal` answers
    /// initialize and tools/list (after emitting a non-JSON
    /// line and a notification the client must skip), `error`
    /// answers every request with a JSON-RPC error, `sleep`
    /// never answers.
    #[cfg(unix)]
    fn fixture_server(name: &str, mode: &str) -> McpServer {
        const FIXTURE: &str = r##"
import json
import sys
import time

mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        request = json.loads(line)
    except ValueError:
        continue
    if "id" not in request:
        continue
    if mode == "sleep":
        time.sleep(30)
        continue
    if mode == "error":
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"],
                          "error": {"code": -32601, "message": "method not found"}}), flush=True)
        continue
    method = request.get("method")
    if method == "initialize":
        print("fixture server starting", flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress",
                          "params": {"progress": 0}}), flush=True)
        result = {"protocolVersion": "2024-11-05", "capabilities": {},
                  "serverInfo": {"name": "fixture", "version": "1.2.3"}}
    elif method == "tools/list":
        result = {"tools": [
            {"name": "echo", "description": "Echo text back",
             "inputSchema": {"type": "object"}},
            {"name": "noop"},
        ]}
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"],
                          "error": {"code": -32601, "message": "method not found"}}), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"##;
        let script = tmp_path("fixture_mcp_server.py");
        std::fs::write(&script, FIXTURE).unwrap();
        McpServer::new(
            name,
            "python3".to_string(),
            vec![
                "-u".to_string(),
                script.to_string_lossy().into_owned(),
                mode.to_string(),
            ],
            BTreeMap::new(),
        )
        .unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn fixture_ping_and_tools_list() {
        let entry = fixture_server("fixture", "normal");
        let info = ping(&entry).unwrap();
        assert_eq!(info.name.as_deref(), Some("fixture"));
        assert_eq!(info.version.as_deref(), Some("1.2.3"));

        let (tools, raw) = list_tools(&entry).unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "echo");
        assert_eq!(tools[0].description.as_deref(), Some("Echo text back"));
        assert_eq!(tools[1].name, "noop");
        assert_eq!(tools[1].description, None);
        // The raw JSON keeps fields McpTool does not model.
        assert_eq!(raw[0]["inputSchema"]["type"], "object");

        // The same server through the registry file helpers,
        // which is the path the GUI commands will take.
        let file = tmp_path("mcp_servers.json");
        add_server(&file, entry).unwrap();
        let info = ping_server(&file, "fixture").unwrap();
        assert_eq!(info.name.as_deref(), Some("fixture"));
        let (tools, _) = list_server_tools(&file, "fixture").unwrap();
        assert_eq!(tools.len(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn fixture_jsonrpc_error_is_reported() {
        let entry = fixture_server("broken", "error");
        let err = ping(&entry).unwrap_err().to_string();
        assert!(err.contains("-32601"), "unexpected error: {err}");
        assert!(err.contains("method not found"), "unexpected error: {err}");
    }

    #[cfg(unix)]
    #[test]
    fn fixture_timeout_kills_and_errors() {
        let entry = fixture_server("silent", "sleep");
        let mut session = StdioSession::spawn(&entry).unwrap();
        session.timeout = Duration::from_millis(200);
        let started = Instant::now();
        let err = session.initialize().unwrap_err().to_string();
        assert!(err.contains("timed out"), "unexpected error: {err}");
        // The 30s sleeper was killed, not waited out.
        assert!(started.elapsed() < Duration::from_secs(5));
        session.close();
    }
}
