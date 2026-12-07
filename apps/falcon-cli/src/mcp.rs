//! MCP server registry and a minimal JSON-RPC 2.0 client over stdio.
//!
//! Scope: registry + lifecycle + inspection only. FALCON does not
//! bridge MCP tools into chat or generation; that needs a product
//! decision and is not built here.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use falcon_core::error::{FalconError, Result};
use serde::{Deserialize, Serialize};

/// Where the MCP registry lives: `<data dir>/mcp_servers.json`.
pub fn default_mcp_registry_path() -> PathBuf {
    falcon_core::config::default_data_dir().join("mcp_servers.json")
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

    pub fn is_empty(&self) -> bool {
        self.servers.is_empty()
    }

    /// Write the registry to disk. Creates the parent directory
    /// when needed.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| FalconError::Io {
                path: Some(parent.to_path_buf()),
                source: e,
            })?;
        }
        let stored = StoredRegistry {
            servers: self.servers.values().cloned().collect(),
        };
        let text = serde_json::to_string_pretty(&stored).map_err(|e| {
            FalconError::Internal(format!("failed to render MCP registry JSON: {e}"))
        })?;
        std::fs::write(path, text).map_err(|e| FalconError::Io {
            path: Some(path.to_path_buf()),
            source: e,
        })?;
        Ok(())
    }

    /// Read the registry back. A missing file means an empty
    /// registry, not an error.
    pub fn load(path: &Path) -> Result<Self> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::new()),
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
        Ok(registry)
    }
}

/// What `initialize` reported about the server.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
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
            let line = match self.lines.recv_timeout(RPC_TIMEOUT) {
                Ok(line) => line,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return Err(FalconError::Internal(format!(
                        "timed out after 10s waiting for '{method}' from the MCP server"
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

    /// List the server's tools. The raw JSON is returned too, so
    /// `--json` can print it unchanged.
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

/// Spawn a server, run `initialize`, kill it. Reports the
/// server's name and version when present.
pub fn ping(server: &McpServer) -> Result<ServerInfo> {
    let mut session = StdioSession::spawn(server)?;
    let info = session.initialize();
    session.close();
    info
}

/// Spawn a server, run `initialize` then `tools/list`, kill it.
pub fn list_tools(server: &McpServer) -> Result<(Vec<McpTool>, serde_json::Value)> {
    let mut session = StdioSession::spawn(server)?;
    let outcome = session.initialize().and_then(|_| session.tools_list());
    session.close();
    outcome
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
}
