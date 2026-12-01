"""Command-line interface for terminal-agent.

Phase 1.0 only needs the version flag.  The chat REPL is added in Phase 1.1.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="A terminal AI agent with read_file, write_file, and run_bash tools.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None, llm: object | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(f"terminal-agent {__version__}")
        return 0
    print("terminal-agent: chat REPL is not implemented yet", file=sys.stderr)
    return 1
