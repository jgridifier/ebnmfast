"""Run all ```python code blocks from README.md."""
import ast
import pathlib
import textwrap

import pytest

README = pathlib.Path(__file__).resolve().parents[1] / "README.md"


def _extract_blocks() -> list[tuple[str, int]]:
    """Return (code, start_line) for each ```python block in README.md."""
    text = README.read_text()
    blocks: list[tuple[str, int]] = []
    lines = text.splitlines()
    inside = False
    buf: list[str] = []
    start = 0
    for i, line in enumerate(lines, 1):
        if line.strip() == "```python":
            inside = True
            buf = []
            start = i + 1
        elif inside and line.strip() == "```":
            inside = False
            blocks.append((textwrap.dedent("\n".join(buf)), start))
        elif inside:
            buf.append(line)
    return blocks


BLOCKS = _extract_blocks()


@pytest.mark.parametrize("code,lineno", BLOCKS, ids=[f"L{ln}" for _, ln in BLOCKS])
def test_readme_block(code: str, lineno: int) -> None:
    # Syntax check first.
    try:
        ast.parse(code)
    except SyntaxError as exc:
        pytest.fail(f"README.md line {lineno}: syntax error: {exc}")
    # Execute in a fresh namespace.
    ns: dict = {}
    try:
        exec(compile(code, f"README.md:{lineno}", "exec"), ns)
    except Exception as exc:
        pytest.fail(f"README.md line {lineno}: {type(exc).__name__}: {exc}")
