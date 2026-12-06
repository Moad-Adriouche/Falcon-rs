#!/usr/bin/env bash
# FALCON.rs installer: system dependencies, release build, install.
#
# Usage: bash scripts/install.sh [--with-vulkan]
#   Run from the repo root, or by absolute path.
#   Default is the CPU build. --with-vulkan also installs the
#   Vulkan SDK and builds with the vulkan feature.
#
# Safe to re-run: each step checks first and skips what is done.
# It installs system packages with apt (Ubuntu/Debian only) and
# Rust with rustup when cargo is missing. It does not download
# models, does not touch shell rc files, and never runs
# cargo install.

set -euo pipefail

WITH_VULKAN=0
if [ "$#" -gt 1 ]; then
    echo "install: usage: bash scripts/install.sh [--with-vulkan]" >&2
    exit 1
fi
case "${1:-}" in
    --with-vulkan) WITH_VULKAN=1 ;;
    "") ;;
    *) echo "install: unknown option: $1 (only --with-vulkan is supported)" >&2; exit 1 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

step() { echo "install: $1"; }

# OS: Ubuntu/Debian only. Anything else gets the manual list.
step "checking OS"
if [ -f /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
else
    ID=""
fi
case "${ID:-}" in
    ubuntu|debian)
        echo "install: $PRETTY_NAME"
        ;;
    *)
        echo "install: unsupported distro: ${ID:-unknown}. This installer only handles Ubuntu/Debian."
        echo "install: install these by hand, then follow the build and install steps in docs/INSTALL.md:"
        echo "  build-essential cmake libclang-dev pkg-config git"
        exit 1
        ;;
esac

# Root or sudo for apt. sudo is validated once; no password
# prompt is bypassed, and a missing sudo prints the command.
if [ "$(id -u)" -eq 0 ]; then
    SUDO=""
elif command -v sudo >/dev/null 2>&1 && sudo -v 2>/dev/null; then
    SUDO="sudo"
else
    echo "install: need root or sudo to install system packages."
    echo "install: run this, then re-run the installer:"
    echo "  sudo apt-get update && sudo apt-get install -y build-essential cmake libclang-dev pkg-config git"
    exit 1
fi

# System packages: only install what is missing.
step "checking system packages"
PKGS="build-essential cmake libclang-dev pkg-config git"
if [ "$WITH_VULKAN" -eq 1 ]; then
    PKGS="$PKGS libvulkan-dev spirv-headers glslang-tools"
fi
MISSING=""
for p in $PKGS; do
    dpkg -s "$p" >/dev/null 2>&1 || MISSING="$MISSING $p"
done
if [ -n "$MISSING" ]; then
    step "installing missing packages:$MISSING"
    $SUDO apt-get update
    $SUDO apt-get install -y $MISSING
else
    echo "install: all packages already installed, skipping"
fi

# Rust: use cargo when it is there, else install with rustup.
step "checking Rust"
if ! command -v cargo >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/cargo" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
fi
if ! command -v cargo >/dev/null 2>&1; then
    if ! command -v curl >/dev/null 2>&1; then
        echo "install: cargo is missing and curl is missing, cannot fetch rustup. Install curl and re-run." >&2
        exit 1
    fi
    echo "install: cargo not found, installing Rust with rustup from https://sh.rustup.rs (non-interactive, default toolchain)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    # shellcheck disable=SC1091
    . "$HOME/.cargo/env"
fi
echo "install: $(cargo --version)"
RUSTC_VER="$(rustc --version | awk '{print $2}')"
if [ "$(printf '%s\n%s\n' "1.85.0" "$RUSTC_VER" | sort -V | head -n 1)" != "1.85.0" ]; then
    echo "install: rustc $RUSTC_VER is too old, need 1.85 or newer (see docs/INSTALL.md)" >&2
    exit 1
fi
echo "install: rustc $RUSTC_VER ok"

# Build: cargo is incremental, so a re-run only rebuilds changes.
# CARGO_BUILD_JOBS is honoured by cargo when set.
step "building falcon (release)"
echo "install: the first build compiles llama.cpp and takes several minutes"
if [ -n "${CARGO_BUILD_JOBS:-}" ]; then
    echo "install: CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS"
fi
FEATURES=""
if [ "$WITH_VULKAN" -eq 1 ]; then
    FEATURES="--features falcon-backends/vulkan"
    echo "install: Vulkan build: the C++ library takes much longer (about 45 minutes on this VM)"
fi
if ! cargo build --release -p falcon-cli $FEATURES; then
    echo "install: build failed. If the error mentions libclang or bindgen, see docs/INSTALL.md and docs/TROUBLESHOOTING.md" >&2
    exit 1
fi

# Install: copy the binary to ~/.local/bin.
step "installing binary to ~/.local/bin"
mkdir -p "$HOME/.local/bin"
cp "$ROOT/target/release/falcon" "$HOME/.local/bin/falcon"
chmod +x "$HOME/.local/bin/falcon"
case ":$PATH:" in
    *":$HOME/.local/bin:"*)
        echo "install: ~/.local/bin is on PATH"
        ;;
    *)
        echo "install: ~/.local/bin is not on your PATH, add this line to ~/.bashrc:"
        echo '  export PATH="$HOME/.local/bin:$PATH"'
        ;;
esac

# Verify: doctor must pass, and a failure is not hidden.
step "verifying with falcon doctor"
if command -v falcon >/dev/null 2>&1; then
    FALCON_BIN="falcon"
else
    FALCON_BIN="$HOME/.local/bin/falcon"
fi
"$FALCON_BIN" doctor

echo "install: done"
echo "install: binary: $HOME/.local/bin/falcon ($("$FALCON_BIN" --version))"
echo "install: next: put a GGUF model in ~/.local/share/falcon/models, then run:"
echo "  falcon run --model ~/.local/share/falcon/models/<name>.gguf --prompt \"The capital of France is\" --max-tokens 32"
