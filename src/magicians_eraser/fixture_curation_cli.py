from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from magicians_eraser.recording import curate_development_fixture


def curation_main(arguments: Sequence[str] | None = None) -> int:
    """Deliberately move a consented personal fixture into shared test data."""

    parser = argparse.ArgumentParser(
        description="Copy one consented private development fixture into shared test data."
    )
    parser.add_argument("--source", type=Path, required=True, help="private fixture directory")
    parser.add_argument("--output", type=Path, required=True, help="new shared fixture directory")
    parser.add_argument(
        "--confirm-consent",
        action="store_true",
        help="confirm that every person and scene in the fixture may be shared",
    )
    options = parser.parse_args(arguments)
    try:
        curate_development_fixture(
            options.source,
            options.output,
            consent_confirmed=options.confirm_consent,
        )
    except (OSError, ValueError) as error:
        print(f"Fixture curation failed: {error}", file=sys.stderr)
        return 2
    print(f"Curated fixture: {options.output.resolve()}")
    return 0
