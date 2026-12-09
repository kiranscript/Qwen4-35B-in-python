from __future__ import annotations

from pathlib import Path

import pytest

PY_SOURCE = '''\
"""Module docstring
spanning two lines."""

# a comment

import os


def f(x: int) -> int:
    """Docstring."""
    y = x + 1  # trailing comment still counts the line
    s = """multi
line string"""
    return y


class C:
    """Class docstring."""

    value = 1
'''

C_SOURCE = """\
/* block
   comment */
#include <stdio.h>

// line comment
int main(void) {
    const char *s = "// not a comment /* nor this */";
    return 0; /* trailing */
}
"""


def test_line_count_reports_python_and_c_code_lines_separately(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from bench.lines import main

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "a.py").write_text(PY_SOURCE, encoding="utf-8")
    (package / "native.c").write_text(C_SOURCE, encoding="utf-8")
    (package / "notes.txt").write_text("ignored\nignored\n", encoding="utf-8")

    assert main([str(package)]) == 0
    out = capsys.readouterr().out

    # Python code lines: import, def, y=, s= (2 lines), return, class, value = 8
    assert "Python + Triton: 8 lines" in out
    # C code lines: #include, int main, const char, return 0, closing brace = 5
    assert "C: 5 lines" in out


def test_line_count_default_package_is_the_engine_package(capsys: pytest.CaptureFixture[str]) -> None:
    from bench.lines import main

    assert main([]) == 0
    out = capsys.readouterr().out
    assert "Python + Triton:" in out and "C:" in out
