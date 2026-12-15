"""Format the C emitted by the finite-field generators with clang-format.

Only clang-format 18.1.8 is accepted, from the active environment or PATH,
since another version can lay out the same source differently; pinning it
makes the committed finite-field sources reproducible from their generators.
The style is the repository's .clang-format. Builds of the library and the
Python package compile the committed files and never run clang-format.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@cache
def _formatter() -> str:
    """Find the pinned formatter in the active environment or on PATH."""
    sibling = Path(sys.executable).with_name("clang-format")
    executable = str(sibling) if sibling.is_file() else shutil.which("clang-format")
    if executable is None:
        raise RuntimeError("finite generation requires clang-format==18.1.8")
    version = subprocess.run(
        [executable, "--version"], capture_output=True, text=True, check=True
    ).stdout
    if "clang-format version 18.1.8" not in version:
        raise RuntimeError("finite generation requires clang-format==18.1.8")
    return executable


def format_c(source: str) -> str:
    """Format emitted C without changing tokens or the arithmetic schedule."""
    return subprocess.run(
        [_formatter(), f"--style=file:{ROOT / '.clang-format'}"],
        input=source,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
