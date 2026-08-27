"""Every Python file in the repository has to parse.

This exists because a shell heredoc turned a `\\n` inside a print into a real
newline and left an unterminated string in an experiment that a multi-hour
runner reaches near the end. Nothing else in the suite would have found it, and
`set -e` would have thrown away the run. The check is one second and it covers
the whole tree.
"""
import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SOURCES = sorted(
    p for d in ("src", "experiments", "tools", "tests")
    for p in (REPO / d).rglob("*.py")
    if "__pycache__" not in p.parts)


def test_the_tree_is_not_empty():
    assert len(SOURCES) > 40, "the source list stopped finding files"


@pytest.mark.parametrize("path", SOURCES,
                         ids=lambda p: str(p.relative_to(REPO)).replace("\\", "/"))
def test_parses(path):
    # Bytes, not text: a couple of files carry a byte-order mark, and the
    # interpreter strips it on the way in while `ast.parse` on a decoded string
    # would choke on it and report a syntax error that is not one.
    try:
        ast.parse(path.read_bytes(), filename=str(path))
    except SyntaxError as exc:
        pytest.fail(f"{path.relative_to(REPO)}:{exc.lineno}: {exc.msg}. A shell "
                    f"heredoc eats backslash escapes; write Python with a "
                    f"file-writing tool.")
