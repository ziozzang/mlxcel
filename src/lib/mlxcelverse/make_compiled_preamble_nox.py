#!/usr/bin/env python3
"""Drop-in replacement for MLX's make_compiled_preamble.sh when xcrun metal is absent.
Resolves local #include "..." headers recursively inside SRC_DIR / JIT_INCLUDES in
inclusion order and emits the exact same C++ raw-string preamble file.
"""
import os
import re
import sys
from pathlib import Path

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"')
STRIP_RE = re.compile(r'(#include\s*".*\.h"|#pragma\s+once)')


def resolve_header(inc: str, current_file: Path, src_dir: Path, jit_dir: Path) -> Path | None:
    for base in (current_file.parent, src_dir, jit_dir):
        cand = (base / inc).resolve()
        if cand.is_file():
            try:
                cand.relative_to(src_dir)
                return cand
            except ValueError:
                pass
    return None


def collect_headers(entry: Path, src_dir: Path, jit_dir: Path) -> list[str]:
    visited: set[Path] = set()
    ordered: list[str] = []

    def dfs(path: Path):
        if path in visited:
            return
        visited.add(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            m = INCLUDE_RE.match(line)
            if m:
                target = resolve_header(m.group(1), path, src_dir, jit_dir)
                if target is not None:
                    dfs(target)
        ordered.append(path.relative_to(src_dir).as_posix())

    dfs(entry.resolve())
    return ordered


def main():
    output_dir = Path(sys.argv[1])
    # cc = sys.argv[2]
    src_dir = Path(sys.argv[3]).resolve()
    src_file = sys.argv[4]
    src_name = os.path.basename(src_file)
    jit_includes = src_dir / "mlx" / "backend" / "metal" / "kernels" / "jit"
    input_file = src_dir / "mlx" / "backend" / "metal" / "kernels" / f"{src_file}.h"
    output_file = output_dir / f"{src_name}.cpp"

    output_dir.mkdir(parents=True, exist_ok=True)
    headers = collect_headers(input_file, src_dir, jit_includes)

    parts = [
        "// Copyright © 2025 Apple Inc.",
        "",
        f"// Auto generated source for {input_file.relative_to(src_dir).as_posix()}",
        "",
    ]
    for hdr in headers:
        parts.append("///////////////////////////////////////////////////////////////////////////////")
        parts.append(f'// Contents from "{hdr}"')
        parts.append("///////////////////////////////////////////////////////////////////////////////")
        parts.append("")
        parts.append(f'#line 1 "{hdr}"')
        hdr_text = (src_dir / hdr).read_text(encoding="utf-8", errors="replace")
        for line in hdr_text.splitlines():
            if STRIP_RE.search(line):
                continue
            parts.append(line)
        parts.append("")
    parts.append("///////////////////////////////////////////////////////////////////////////////")
    content = "\n".join(parts)

    cpp = (
        "namespace mlx::core::metal {\n\n"
        f"const char* {src_name}() {{\n"
        f'  return R"preamble(\n{content}\n)preamble";\n'
        "}\n\n"
        "} // namespace mlx::core::metal\n"
    )
    output_file.write_text(cpp, encoding="utf-8")


if __name__ == "__main__":
    main()
