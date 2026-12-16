#!/usr/bin/env python3
"""Validate the local Flatpak manifest without building it.

This is a preflight check, not proof that the Flatpak builds or
runs. It catches stale source paths and accidental broad sandbox
permissions before a machine with flatpak-builder tries the real
build.
"""

from pathlib import Path
import sys

try:
    import yaml
except ImportError:
    print("FAIL: PyYAML is not available; manifest not checked")
    raise SystemExit(2)

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "rs.falcon.desktop.yml"
BROAD = {
    "--filesystem=home",
    "--filesystem=host",
    "--filesystem=host-os",
    "--filesystem=host-etc",
    "--talk-name=org.freedesktop.Flatpak",
}


def main() -> int:
    data = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    errors = []
    if data.get("app-id") != "rs.falcon.desktop":
        errors.append("app-id is not rs.falcon.desktop")
    if data.get("runtime") != "org.gnome.Platform":
        errors.append("runtime is not org.gnome.Platform")
    args = data.get("finish-args") or []
    broad = sorted(BROAD.intersection(args))
    if broad:
        errors.append("broad sandbox permissions present: " + ", ".join(broad))
    if "--env=FALCON_FLATPAK=1" not in args:
        errors.append("FALCON_FLATPAK gate env is missing")
    if "--filesystem=~/.local/share/falcon:create" not in args:
        errors.append("single data directory grant is missing")

    missing = []
    for module in data.get("modules") or []:
        for source in module.get("sources") or []:
            path = source.get("path")
            if path and not (HERE / path).resolve().exists():
                missing.append(path)
    # The release binary is built after this check in a clean tree,
    # so report it separately from packaging inputs that must exist.
    binary = "../../src-tauri/target/release/falcon-gui"
    if binary in missing:
        missing.remove(binary)
        print("note: release binary not built yet:", binary)
    if missing:
        errors.append("missing manifest sources: " + ", ".join(sorted(missing)))

    if errors:
        for error in errors:
            print("FAIL:", error)
        return 1
    print(
        "Flatpak manifest preflight OK:",
        data["app-id"],
        data["runtime"],
        data["runtime-version"],
        f"{len(args)} finish args",
    )
    print("Not proven: flatpak-builder build, install, launch, portals")
    return 0


if __name__ == "__main__":
    sys.exit(main())
