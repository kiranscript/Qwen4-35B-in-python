"""Count the engine's code lines (ADR-0007): Python + Triton and C, excluding blanks, comments and docstrings.

Run ``python -m bench.lines [package_dir]``. The 2,000 Python + Triton and 150 C figures are targets, not caps.
"""

from __future__ import annotations

import argparse
import ast
import io
import tokenize
from collections.abc import Sequence
from pathlib import Path

PYTHON_TARGET = 2000
C_TARGET = 150
DEFAULT_PACKAGE = Path(__file__).resolve().parent.parent / "qwen4_ssd"
_NON_CODE_TOKENS = frozenset(
    {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
)


def count_python_lines(source: str) -> int:
    """Count lines holding code: not blank, not comment-only, not inside a docstring or bare string statement."""
    code_lines: set[int] = set()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type not in _NON_CODE_TOKENS:
            code_lines.update(range(tok.start[0], tok.end[0] + 1))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            code_lines.difference_update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return len(code_lines)


def count_c_lines(source: str) -> int:
    """Count lines holding C code outside ``//`` and ``/* */`` comments (string literals are respected)."""
    code_lines: set[int] = set()
    line, i, n = 1, 0, len(source)
    in_block = False
    quote = ""
    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            if quote == "//":
                quote = ""
        elif in_block:
            if source.startswith("*/", i):
                in_block = False
                i += 1
        elif quote == "//":
            pass
        elif quote:
            code_lines.add(line)
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = ""
        elif source.startswith("/*", i):
            in_block = True
            i += 1
        elif source.startswith("//", i):
            quote = "//"
            i += 1
        elif ch in "\"'":
            quote = ch
            code_lines.add(line)
        elif not ch.isspace():
            code_lines.add(line)
        i += 1
    return len(code_lines)


def count_package(package_dir: Path) -> tuple[int, int]:
    """Return ``(python_and_triton_lines, c_lines)`` for every ``.py`` and ``.c``/``.h`` file under the package."""
    python_lines = sum(
        count_python_lines(p.read_text(encoding="utf-8")) for p in sorted(package_dir.rglob("*.py"))
    )
    c_files = [*sorted(package_dir.rglob("*.c")), *sorted(package_dir.rglob("*.h"))]
    c_lines = sum(count_c_lines(p.read_text(encoding="utf-8")) for p in c_files)
    return python_lines, c_lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Count the engine package's code lines (ADR-0007).")
    parser.add_argument("package", nargs="?", type=Path, default=DEFAULT_PACKAGE, help="Package directory to count.")
    args = parser.parse_args(argv)
    if not args.package.is_dir():
        parser.error(f"{args.package} is not a directory.")
    python_lines, c_lines = count_package(args.package)
    print(f"Python + Triton: {python_lines} lines (target {PYTHON_TARGET})")
    print(f"C: {c_lines} lines (target {C_TARGET})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
