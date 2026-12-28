#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Repository hygiene scanner for Real-Time Object Detection Dual-Core DPU KV260.
# Verifies zero hardcoded secrets, private RFC1918 LAN addresses, or local workstation user paths.

set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_DIR="$SCRIPT_ROOT"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            ROOT_DIR="$(cd "${2:?missing value for --root}" && pwd)"
            shift 2
            ;;
        -h|--help)
            echo "Usage: tools/check_brand_and_secrets.sh [--root DIR]"
            exit 0
            ;;
        *)
            shift
            ;;
    esac
done

PYTHON_BIN=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys" >/dev/null 2>&1; then
        PYTHON_BIN="$cand"
        break
    fi
done
if [[ -z "$PYTHON_BIN" ]]; then
    echo "ERROR: Python 3 interpreter not found" >&2
    exit 2
fi

cd "$ROOT_DIR"

if [[ -e "$ROOT_DIR/.git" ]] && command -v git >/dev/null 2>&1; then
    mapfile -t TARGET_FILES < <(git -C "$ROOT_DIR" ls-files | tr -d '\r')
else
    mapfile -t TARGET_FILES < <(find . -type f ! -path './.git/*' ! -path './build/*' ! -path './hardware/build/*' ! -path './hardware/package/dist/*' | sed 's|^\./||' | sort | tr -d '\r')
fi

"$PYTHON_BIN" - "${TARGET_FILES[@]}" <<'PY_SCAN'
import pathlib
import re
import sys

files = sys.argv[1:]
BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ppm", ".mp4",
    ".o", ".ko", ".dtbo", ".bin", ".bit", ".pyc", ".caffemodel", ".onnx",
}

PATTERNS = [
    ("private_key", re.compile(r"BEGIN\s+(?:[A-Z0-9]+\s+)?PRIVATE\s+KEY")),  # scanner-pattern
    ("github_token", re.compile(r"(?:ghp_|github_pat_)[A-Za-z0-9_]{10,}")),  # scanner-pattern
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{10,}")),  # scanner-pattern
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{12,}")),  # scanner-pattern
    ("hardcoded_secret", re.compile(r"""(?:password|passwd|api_key|secret_key|auth_token)\s*[:=]\s*["'][^"']{6,}["']""", re.I)),  # scanner-pattern
    ("private_ip_192_168", re.compile(r"192\.168\.")),  # scanner-pattern
    ("windows_users_path", re.compile(r"C:(?:\\|/)Users(?:\\|/)", re.I)),  # scanner-pattern
    ("host_machine_name", re.compile(r"BOOK-1D2S707GFB", re.I)),  # scanner-pattern
]

hits = []
scanned = 0
for rel in files:
    p = pathlib.Path(rel)
    if not p.is_file() or p.suffix.lower() in BINARY_EXTS:
        continue
    raw = p.read_bytes()
    if b"\x00" in raw[:4096]:
        continue
    scanned += 1
    for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), start=1):
        if rel.endswith("check_brand_and_secrets.sh") and "# scanner-pattern" in line:
            continue
        for rule, rx in PATTERNS:
            if rx.search(line):
                hits.append((rel, lineno, rule))

print(f"[hygiene] Scanned {scanned} tracked text file(s)")
if hits:
    for rel, lineno, rule in hits:
        print(f"  [FAIL] {rel}:{lineno} [{rule}]", file=sys.stderr)
    print(f"[hygiene] FAILED: {len(hits)} violation(s) found.", file=sys.stderr)
    sys.exit(1)

print("[hygiene] PASS: zero secrets, private IPs, or host paths found.")
PY_SCAN
