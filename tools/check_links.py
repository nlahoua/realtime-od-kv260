#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Verify relative Markdown links and local image embeds across Git-tracked .md files."""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Iterable, List, Tuple

FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def collect_markdown_files(root: pathlib.Path) -> List[pathlib.Path]:
    if (root / ".git").exists() and shutil.which("git"):
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files", "*.md"],
            capture_output=True,
            text=True,
            check=True,
        )
        return [root / rel for rel in res.stdout.splitlines() if rel and (root / rel).is_file()]
    return [p for p in sorted(root.rglob("*.md")) if ".git" not in p.parts and "build" not in p.parts]


def check_file_links(root: pathlib.Path, md_path: pathlib.Path) -> List[Tuple[str, str]]:
    text = md_path.read_text(encoding="utf-8", errors="replace")
    stripped = INLINE_CODE_RE.sub("", FENCED_CODE_RE.sub("", text))

    broken: List[Tuple[str, str]] = []
    rel_md = md_path.relative_to(root).as_posix()
    for match in MD_LINK_RE.finditer(stripped):
        raw_target = match.group(1).strip()
        if not raw_target:
            continue
        target = raw_target.split()[0].strip("<>")
        if target.startswith(("http://", "https://", "mailto:", "tel:", "#")):
            continue
        path_part = target.split("#", 1)[0]
        if not path_part:
            continue
        resolved = (md_path.parent / path_part).resolve()
        if not resolved.exists():
            broken.append((rel_md, raw_target))
    return broken


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check relative Markdown links across repository .md files.")
    parser.add_argument("--root", default=".", help="Repository root (default: .)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = pathlib.Path(args.root).resolve()
    md_files = collect_markdown_files(root)
    all_broken: List[Tuple[str, str]] = []
    for md in md_files:
        all_broken.extend(check_file_links(root, md))

    print(f"[links] Checked {len(md_files)} Markdown file(s)")
    if all_broken:
        for rel_md, target in all_broken:
            print(f"  [FAIL] {rel_md} -> {target}", file=sys.stderr)
        print(f"[links] FAILED: {len(all_broken)} broken link(s).", file=sys.stderr)
        return 1

    print("[links] PASS: all relative Markdown links and embeds resolve cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
