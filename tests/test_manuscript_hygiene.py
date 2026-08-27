"""The manuscript source must contain nothing a shell mangled on its way in.

A bash heredoc turns `\\bar` into a literal backspace, `\\t` into a tab, and
`\\n` into a newline, and the result is a LaTeX file that either fails to compile
or, worse, compiles into something subtly wrong. This has happened twice in this
project, so the source is checked for the characters that only arrive that way.
"""
import re
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1] / "paper_apen"
TEX = sorted(PAPER.glob("*.tex")) + sorted((PAPER / "sections").glob("*.tex")) \
    + sorted((PAPER / "figs").glob("*.tex"))
# The same accident reaches source files that carry LaTeX in string
# literals, and it reached tools/response_to_pdf.py, so they are checked too.
CODE = sorted((PAPER.parent / "tools").glob("*.py"))

# Backspace, form feed, vertical tab, bell, escape: none is legitimate in LaTeX
# source, and each is what a shell leaves behind for \b, \f, \v, \a, \e.
FORBIDDEN = {"\x07": r"\a", "\x08": r"\b", "\x0b": r"\v", "\x0c": r"\f",
             "\x1b": r"\e"}


@pytest.mark.parametrize("path", TEX, ids=lambda p: p.name)
def test_no_shell_mangled_control_characters(path):
    s = path.read_text(encoding="utf-8")
    for ch, escape in FORBIDDEN.items():
        assert ch not in s, (
            f"{path.name} contains {ch!r}, which is what a shell heredoc leaves "
            f"when it eats {escape}. Write LaTeX with a file-writing tool, not a "
            f"heredoc.")


@pytest.mark.parametrize("path", TEX, ids=lambda p: p.name)
def test_no_working_notes_in_submitted_source(path):
    """Reviewer-response bookkeeping belongs in the working notes, not the zip."""
    bad = re.compile(r"^%.*\b(TODO|FIXME|XXX|reviewer\s*#|!!!)", re.I | re.M)
    hits = [m.group(0)[:70] for m in bad.finditer(path.read_text(encoding="utf-8"))]
    assert not hits, f"{path.name}: {hits}"


def test_every_tex_file_is_utf8():
    for path in TEX:
        path.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", CODE, ids=lambda p: p.name)
def test_no_shell_mangled_control_characters_in_tools(path):
    """A tool that emits LaTeX carries the same escapes, and the same hazard."""
    text = path.read_text(encoding="utf-8")
    for ch, escape in FORBIDDEN.items():
        assert ch not in text, (
            f"{path.name} contains {ch!r}, which is what a shell heredoc leaves "
            f"when it eats {escape}. Edit such files with a file-writing tool.")
