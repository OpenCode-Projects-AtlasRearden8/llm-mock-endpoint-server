"""Allow ``python -m llm_mock``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
