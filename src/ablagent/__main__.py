"""Support ``python -m ablagent`` invocation."""

from __future__ import annotations

import sys

from ablagent.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
