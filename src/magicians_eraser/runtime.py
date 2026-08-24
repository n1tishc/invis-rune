from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_IMPORTS = {
    "edgetam": "sam2",
    "mediapipe": "mediapipe",
    "numpy": "numpy",
    "opencv-contrib-python": "cv2",
    "pillow": "PIL",
    "timm": "timm",
    "torch": "torch",
    "torchvision": "torchvision",
}
COMPOSITOR_RUNTIME_DISTRIBUTIONS = ("numpy", "opencv-contrib-python", "pillow")


class RuntimeReadinessError(Exception):
    """The active interpreter does not match the pinned runtime."""


def verify_runtime() -> str:
    actual_python = _verify_python_version()
    _configure_writable_native_caches()
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies: list[str] = project["project"]["dependencies"]
    checked_distributions = 0

    for requirement in dependencies:
        if " @ " in requirement:
            distribution_name, source = requirement.split(" @ ", maxsplit=1)
            _verify_vcs_revision(distribution_name, source)
        elif "==" in requirement:
            distribution_name, expected_version = requirement.split("==", maxsplit=1)
            _verify_distribution_version(distribution_name, expected_version)
            checked_distributions += 1
        else:
            raise RuntimeReadinessError(f"runtime dependency is not exactly pinned: {requirement}")

        import_name = RUNTIME_IMPORTS.get(distribution_name.lower())
        if import_name is not None:
            _verify_import(distribution_name, import_name)

    return f"CPython {actual_python}; {checked_distributions} exact package pins"


def verify_compositor_runtime() -> str:
    """Verify only packages required by supplied-mask Clean Plate compositing."""

    actual_python = _verify_python_version()
    _configure_writable_native_caches()
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies: list[str] = project["project"]["dependencies"]
    exact_versions = {
        name.lower(): version
        for requirement in dependencies
        if "==" in requirement
        for name, version in (requirement.split("==", maxsplit=1),)
    }
    for distribution_name in COMPOSITOR_RUNTIME_DISTRIBUTIONS:
        try:
            expected_version = exact_versions[distribution_name]
        except KeyError as error:
            raise RuntimeReadinessError(
                f"compositor dependency is not exactly pinned: {distribution_name}"
            ) from error
        _verify_distribution_version(distribution_name, expected_version)
        _verify_import(distribution_name, RUNTIME_IMPORTS[distribution_name])

    return (
        f"CPython {actual_python}; {len(COMPOSITOR_RUNTIME_DISTRIBUTIONS)} compositor package pins"
    )


def _verify_python_version() -> str:
    expected_python = (PROJECT_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    actual_python = ".".join(str(part) for part in sys.version_info[:3])
    if actual_python != expected_python:
        raise RuntimeReadinessError(
            f"Python {actual_python} is active; recreate .venv with Python {expected_python}"
        )

    return actual_python


def _configure_writable_native_caches() -> None:
    cache_root = PROJECT_ROOT / ".runtime-cache"
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))


def _verify_distribution_version(distribution_name: str, expected_version: str) -> None:
    try:
        actual_version = importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeReadinessError(
            f"pinned dependency is missing: {distribution_name}; run uv sync --frozen"
        ) from error
    if actual_version != expected_version:
        raise RuntimeReadinessError(
            f"{distribution_name} {actual_version} is installed; "
            f"expected {expected_version}; run uv sync --frozen"
        )


def _verify_vcs_revision(distribution_name: str, source: str) -> None:
    expected_revision = source.rsplit("@", maxsplit=1)[-1]
    try:
        distribution = importlib.metadata.distribution(distribution_name)
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeReadinessError(
            f"pinned dependency is missing: {distribution_name}; run uv sync --frozen"
        ) from error

    direct_url_text = distribution.read_text("direct_url.json")
    direct_url: Any = json.loads(direct_url_text) if direct_url_text is not None else {}
    installed_revision = direct_url.get("vcs_info", {}).get("commit_id")
    if installed_revision != expected_revision:
        raise RuntimeReadinessError(
            f"{distribution_name} revision {installed_revision or 'unknown'} is installed; "
            f"expected {expected_revision}; run uv sync --frozen"
        )


def _verify_import(distribution_name: str, import_name: str) -> None:
    try:
        importlib.import_module(import_name)
    except Exception as error:
        raise RuntimeReadinessError(
            f"pinned dependency cannot be imported: {distribution_name}; run uv sync --frozen"
        ) from error
