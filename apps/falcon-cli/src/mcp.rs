//! MCP server registry and stdio client, shared with the GUI.
//!
//! The implementation lives in `falcon_core::mcp` so the CLI
//! and the GUI read and write one registry file with the same
//! locking, merge and masking rules. This module only keeps
//! the names `main.rs` already uses.

pub use falcon_core::mcp::{
    McpRegistry, McpServer, default_registry_path as default_mcp_registry_path, list_tools, ping,
};
