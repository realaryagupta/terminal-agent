"""Allow running the agent with ``python -m terminal_agent``."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
