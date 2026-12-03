//! Serving: bind, print the startup lines (including the admin
//! token when it was generated for this run), and serve until
//! shutdown. `run_server` is the blocking entry point the CLI
//! calls; tests use `serve_listener` with their own listener and
//! shutdown signal instead.

use std::future::Future;
use std::sync::Arc;

use axum::Router;
use falcon_core::config::FalconConfig;
use falcon_core::{FalconError, Result};
use tokio::net::TcpListener;

use crate::routes::router as build_router;
use crate::state::Runtime;

pub use crate::routes::router;

/// Serve an already-built runtime on an already-bound listener
/// until `shutdown` resolves. The listener's address is the one
/// clients use; tests bind port 0 and read it back.
pub async fn serve_listener(
    rt: Arc<Runtime>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let app = build_router(rt);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(|e| FalconError::Internal(format!("HTTP server failed: {e}")))
}

/// Serve the API for a config, blocking until Ctrl-C. Builds the
/// runtime with the default backends, binds the configured
/// address, prints the startup lines, and shuts down cleanly.
pub fn run_server(config: FalconConfig) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| FalconError::Internal(format!("failed to start the async runtime: {e}")))?;
    runtime.block_on(async move {
        let rt = Arc::new(Runtime::with_default_backends(config)?);
        let addr = format!("{}:{}", rt.config.api.host, rt.config.api.port);
        let listener = TcpListener::bind(&addr)
            .await
            .map_err(|e| FalconError::Io {
                path: None,
                source: e,
            })?;
        let bound = listener
            .local_addr()
            .map_err(|e| FalconError::Internal(format!("failed to read the bound address: {e}")))?;
        print_startup(&rt, bound);
        serve_listener(rt, listener, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
    })
}

fn print_startup(rt: &Runtime, bound: std::net::SocketAddr) {
    eprintln!("FALCON.rs API listening on http://{bound}");
    eprintln!("  models: {}", rt.config.model_dir.display());
    eprintln!("  read:   GET /health /v1/models /hardware /runtime /metrics");
    eprintln!("  generate: POST /v1/completions /v1/chat/completions");
    if rt.admin_token_generated() {
        eprintln!(
            "  admin token (generated for this run, printed once): {}",
            rt.admin_token()
        );
    } else {
        eprintln!("  admin token: from config (api.admin_token)");
    }
    eprintln!("  stop with Ctrl-C for a clean shutdown");
}

/// Build a router for a runtime. Kept here so callers do not
/// need to know which module owns the route table.
pub fn router_for(rt: Arc<Runtime>) -> Router {
    build_router(rt)
}
