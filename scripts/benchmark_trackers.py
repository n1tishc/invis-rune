#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from magicians_eraser.qualification_cli import qualification_main  # noqa: E402, I001


if __name__ == "__main__":
    raise SystemExit(qualification_main())
