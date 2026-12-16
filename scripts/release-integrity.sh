#!/usr/bin/env bash
# FALCON.rs release integrity tooling. See docs/RELEASE_INTEGRITY.md.
#
# Subcommands:
#   sums   <SHA256SUMS-out> <artifact>...
#       Write a SHA256SUMS file for the given artifacts. Entries use
#       basenames only, sorted in byte order (LC_ALL=C), so the file
#       verifies with `sha256sum -c SHA256SUMS` in the directory that
#       holds the artifacts. Filenames with spaces are supported;
#       names containing a newline are refused.
#   verify <SHA256SUMS> [artifact-dir]
#       Recompute every hash and compare. artifact-dir defaults to
#       the directory containing the SHA256SUMS file. Exits nonzero
#       on any missing file, malformed line, or hash mismatch.
#   sbom   <out> [Cargo.lock...]
#       Write a dependency inventory parsed from Cargo.lock files.
#       With no lockfiles named, the three workspace lockfiles are
#       used (root, gui/src-tauri, talisman/src-tauri). This is a
#       flat name/version/source/checksum list, not SPDX or
#       CycloneDX. No network access.
#   deny
#       Run cargo-deny offline (bans, licenses, sources) when it is
#       installed. When it is not installed, print SKIPPED and exit
#       0; a skipped run is not a passed check.
#   all    <out-dir> <artifact>...
#       sums + verify + sbom + deny. Writes SHA256SUMS,
#       DEPENDENCIES.txt and cargo-deny.txt into out-dir.
#
# Output is deterministic: no timestamps, hostnames, or user names.
# Missing inputs are refused, never silently skipped (the one
# exception is cargo-deny above, which reports itself skipped).

set -u
export LC_ALL=C

prog=$(basename "$0")

die() {
    printf '%s: error: %s\n' "$prog" "$*" >&2
    exit 1
}

usage() {
    printf 'usage: %s sums <out> <artifact>...\n' "$prog" >&2
    printf '       %s verify <SHA256SUMS> [artifact-dir]\n' "$prog" >&2
    printf '       %s sbom <out> [Cargo.lock...]\n' "$prog" >&2
    printf '       %s deny\n' "$prog" >&2
    printf '       %s all <out-dir> <artifact>...\n' "$prog" >&2
    exit 2
}

# Print the SHA-256 hex digest of file $1.
sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -- "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -- "$1" | awk '{print $1}'
    else
        die "neither sha256sum nor shasum found in PATH"
    fi
}

cmd_sums() {
    [ $# -ge 2 ] || usage
    out=$1
    shift

    # Validate every input before writing anything.
    seen=""
    for f in "$@"; do
        [ -f "$f" ] || die "artifact not found or not a regular file: $f"
        base=$(basename -- "$f")
        case $base in
            *"
"*) die "artifact name contains a newline, refusing: $f" ;;
        esac
        [ "$base" != "SHA256SUMS" ] ||
            die "refusing to checksum a file named SHA256SUMS: $f"
        case "
$seen
" in
            *"
$base
"*) die "duplicate artifact basename, refusing: $base" ;;
        esac
        seen="$seen
$base"
        if [ -e "$out" ] && [ "$f" -ef "$out" ]; then
            die "output file is also an input artifact: $f"
        fi
    done

    out_dir=$(dirname -- "$out")
    [ -d "$out_dir" ] || die "output directory does not exist: $out_dir"
    tmp=$(mktemp "$out_dir/.SHA256SUMS.tmp.XXXXXX") ||
        die "cannot create temporary file in $out_dir"
    # shellcheck disable=SC2064
    trap "rm -f \"$tmp\"" EXIT INT TERM

    for f in "$@"; do
        base=$(basename -- "$f")
        hash=$(sha256_of "$f")
        [ ${#hash} -eq 64 ] || die "failed to hash: $f"
        printf '%s  %s\n' "$hash" "$base" >>"$tmp"
    done

    # Sort by filename (field 2 to end of line) for stable output
    # regardless of argument order.
    sort -k 2 "$tmp" >"$tmp.sorted" || die "sort failed"
    mv "$tmp.sorted" "$tmp"
    mv "$tmp" "$out"
    trap - EXIT INT TERM
    printf 'wrote %s (%s artifact(s))\n' "$out" "$#"
}

cmd_verify() {
    [ $# -ge 1 ] && [ $# -le 2 ] || usage
    sums=$1
    [ -f "$sums" ] || die "SHA256SUMS file not found: $sums"
    dir=${2:-$(dirname -- "$sums")}
    [ -d "$dir" ] || die "artifact directory does not exist: $dir"

    total=0
    failed=0
    while IFS= read -r line || [ -n "$line" ]; do
        [ -n "$line" ] || continue
        total=$((total + 1))
        hash=${line%% *}
        rest=${line#"$hash"}
        # Expect exactly the two-space separator this script writes
        # (sha256sum -c format). The name itself may contain spaces.
        case $rest in
            "  "*) name=${rest#  } ;;
            *) printf 'MALFORMED line %s: %s\n' "$total" "$line" >&2
               failed=$((failed + 1)); continue ;;
        esac
        case $hash in
            *[!0-9a-f]* | "")
                printf 'MALFORMED hash for: %s\n' "$name" >&2
                failed=$((failed + 1)); continue ;;
        esac
        if [ ${#hash} -ne 64 ] || [ -z "$name" ]; then
            printf 'MALFORMED line %s: %s\n' "$total" "$line" >&2
            failed=$((failed + 1)); continue
        fi
        case $name in
            */* | .. | .)
                printf 'REFUSED non-basename entry: %s\n' "$name" >&2
                failed=$((failed + 1)); continue ;;
        esac
        if [ ! -f "$dir/$name" ]; then
            printf 'MISSING %s\n' "$name" >&2
            failed=$((failed + 1)); continue
        fi
        actual=$(sha256_of "$dir/$name")
        if [ "$actual" = "$hash" ]; then
            printf 'OK %s\n' "$name"
        else
            printf 'FAILED %s (expected %s, got %s)\n' \
                "$name" "$hash" "$actual" >&2
            failed=$((failed + 1))
        fi
    done <"$sums"

    [ "$total" -gt 0 ] || die "no entries in $sums"
    if [ "$failed" -gt 0 ]; then
        printf 'verify: %s of %s entries FAILED\n' "$failed" "$total" >&2
        exit 1
    fi
    printf 'verify: all %s entries OK\n' "$total"
}

cmd_sbom() {
    [ $# -ge 1 ] || usage
    out=$1
    shift
    script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
    repo_root=$(dirname -- "$script_dir")

    if [ $# -eq 0 ]; then
        set -- "$repo_root/Cargo.lock" \
            "$repo_root/gui/src-tauri/Cargo.lock" \
            "$repo_root/talisman/src-tauri/Cargo.lock"
    fi
    for lock in "$@"; do
        [ -f "$lock" ] || die "lockfile not found: $lock"
    done
    out_dir=$(dirname -- "$out")
    [ -d "$out_dir" ] || die "output directory does not exist: $out_dir"

    tmp=$(mktemp "$out_dir/.dependencies.tmp.XXXXXX") ||
        die "cannot create temporary file in $out_dir"
    # shellcheck disable=SC2064
    trap "rm -f \"$tmp\" \"$tmp.sorted\"" EXIT INT TERM

    # Parse [[package]] blocks. Values in Cargo.lock are quoted
    # strings on single lines; strip the quotes. Path dependencies
    # have no source or checksum and are emitted with "-" there.
    for lock in "$@"; do
        awk '
            function flush() {
                if (name != "") {
                    printf "%s\t%s\t%s\t%s\n", name, version, \
                        (source == "" ? "-" : source), \
                        (checksum == "" ? "-" : checksum)
                }
                name = version = source = checksum = ""
            }
            /^\[\[package\]\]/ { flush(); inpkg = 1; next }
            /^\[/ { flush(); inpkg = 0; next }
            inpkg && /^name = /     { v = $0; sub(/^name = "/, "", v); sub(/"$/, "", v); name = v }
            inpkg && /^version = /  { v = $0; sub(/^version = "/, "", v); sub(/"$/, "", v); version = v }
            inpkg && /^source = /   { v = $0; sub(/^source = "/, "", v); sub(/"$/, "", v); source = v }
            inpkg && /^checksum = / { v = $0; sub(/^checksum = "/, "", v); sub(/"$/, "", v); checksum = v }
            END { flush() }
        ' "$lock" >>"$tmp" || die "failed to parse lockfile: $lock"
    done

    sort -u "$tmp" >"$tmp.sorted" || die "sort failed"
    count=$(wc -l <"$tmp.sorted" | tr -d ' ')

    {
        printf '# FALCON.rs dependency inventory\n'
        printf '# Generated by scripts/release-integrity.sh from Cargo.lock files.\n'
        printf '# Flat inventory only: not SPDX, not CycloneDX, no license data.\n'
        printf '# Columns: name<TAB>version<TAB>source<TAB>checksum\n'
        printf '# Lockfiles:'
        for lock in "$@"; do
            # Record the repo-relative path when possible so no
            # local home directory leaks into a release artifact.
            case $lock in
                "$repo_root"/*) printf ' %s' "${lock#"$repo_root"/}" ;;
                *) printf ' %s' "$(basename -- "$lock")" ;;
            esac
        done
        printf '\n# Packages: %s\n' "$count"
        cat "$tmp.sorted"
    } >"$tmp.out" || die "failed to write inventory"
    mv "$tmp.out" "$out"
    rm -f "$tmp" "$tmp.sorted"
    trap - EXIT INT TERM
    printf 'wrote %s (%s package(s) from %s lockfile(s))\n' \
        "$out" "$count" "$#"
}

cmd_deny() {
    [ $# -eq 0 ] || usage
    script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
    repo_root=$(dirname -- "$script_dir")
    if command -v cargo-deny >/dev/null 2>&1; then
        printf 'running: cargo deny --offline check bans licenses sources\n'
        printf '(advisories are not checked offline; they need the RustSec DB)\n'
        cd "$repo_root" || die "cannot enter repo root: $repo_root"
        cargo deny --offline check bans licenses sources
    else
        printf 'SKIPPED: cargo-deny is not installed; bans, licenses and\n'
        printf 'sources were NOT checked. Install cargo-deny and re-run\n'
        printf '"%s deny" before treating this as a passed check.\n' "$prog"
    fi
}

cmd_all() {
    [ $# -ge 2 ] || usage
    out_dir=$1
    shift
    mkdir -p "$out_dir" || die "cannot create output directory: $out_dir"
    cmd_sums "$out_dir/SHA256SUMS" "$@"
    # Artifacts may live elsewhere; verify against each artifact's
    # own directory by checking from a staging view is overkill.
    # Instead verify each entry by recomputing here via cmd_verify
    # only when all artifacts share one directory, else say so.
    first_dir=$(dirname -- "$1")
    same_dir=1
    for f in "$@"; do
        [ "$(dirname -- "$f")" = "$first_dir" ] || same_dir=0
    done
    if [ "$same_dir" -eq 1 ]; then
        cmd_verify "$out_dir/SHA256SUMS" "$first_dir"
    else
        printf 'note: artifacts span multiple directories; copy them next\n'
        printf 'to SHA256SUMS and run "%s verify" there to check them.\n' "$prog"
    fi
    cmd_sbom "$out_dir/DEPENDENCIES.txt"
    cmd_deny >"$out_dir/cargo-deny.txt" 2>&1
    deny_status=$?
    cat "$out_dir/cargo-deny.txt"
    [ "$deny_status" -eq 0 ] || exit "$deny_status"
    printf 'release integrity files in %s\n' "$out_dir"
}

case ${1:-} in
    sums) shift; cmd_sums "$@" ;;
    verify) shift; cmd_verify "$@" ;;
    sbom) shift; cmd_sbom "$@" ;;
    deny) shift; cmd_deny "$@" ;;
    all) shift; cmd_all "$@" ;;
    *) usage ;;
esac
