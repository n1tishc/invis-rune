from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.request import urlopen

from magicians_eraser.runtime import RuntimeReadinessError, verify_runtime

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "config" / "model_assets.json"
DEFAULT_MODEL_DIRECTORY = PROJECT_ROOT / ".models"
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


class AssetError(Exception):
    """An operator-correctable model asset error."""


@dataclass(frozen=True)
class AssetSpec:
    name: str
    relative_path: Path
    url: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class BackendSpec:
    name: str
    revision: str
    assets: tuple[AssetSpec, ...]


def setup_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install explicitly requested, checksummed model assets."
    )
    parser.add_argument("--backend", required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIRECTORY)
    parser.add_argument(
        "--repair",
        action="store_true",
        help="replace an existing asset that fails verification",
    )
    options = parser.parse_args(arguments)

    try:
        backend = load_backend(options.manifest, options.backend)
        setup_backend(
            backend,
            options.model_dir,
            manifest_path=options.manifest,
            repair=options.repair,
        )
    except (AssetError, OSError) as error:
        print(f"Asset setup failed: {error}", file=sys.stderr)
        return 2
    return 0


def preflight_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify model assets without downloading or changing them."
    )
    parser.add_argument("--backend", required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIRECTORY)
    options = parser.parse_args(arguments)

    try:
        runtime_summary = verify_runtime()
        print(f"Runtime verified: {runtime_summary}")
        backend = load_backend(options.manifest, options.backend)
        return preflight_backend(
            backend,
            options.model_dir,
            manifest_path=options.manifest,
        )
    except (AssetError, RuntimeReadinessError, OSError) as error:
        print(f"Preflight failed: {error}", file=sys.stderr)
        return 2


def load_backend(manifest_path: Path, backend_name: str) -> BackendSpec:
    try:
        document: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        backend_document = document["backends"][backend_name]
        asset_documents = backend_document["assets"]
    except FileNotFoundError as error:
        raise AssetError(f"manifest not found: {manifest_path}") from error
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise AssetError(
            f"manifest {manifest_path} does not define backend {backend_name!r}"
        ) from error

    assets = tuple(_parse_asset(asset) for asset in asset_documents)
    if not assets:
        raise AssetError(f"backend {backend_name!r} has no requested assets")
    return BackendSpec(
        name=backend_name,
        revision=str(backend_document["revision"]),
        assets=assets,
    )


def setup_backend(
    backend: BackendSpec,
    model_directory: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    repair: bool,
) -> None:
    model_directory = model_directory.resolve()
    states = [(_asset_path(model_directory, asset), asset) for asset in backend.assets]
    pending: list[tuple[Path, AssetSpec]] = []

    print(f"Backend: {backend.name} @ {backend.revision}")
    for target, asset in states:
        if target.is_file() and _matches_manifest(target, asset):
            print(f"{asset.name}: already verified; no download needed")
            continue
        if target.exists() and not repair:
            raise AssetError(
                f"checksum-invalid asset: {target}; recover with "
                f"{_recovery_command(backend.name, model_directory, manifest_path)}"
            )
        pending.append((target, asset))

    print(f"Expected download: {format_bytes(sum(asset.size_bytes for _, asset in pending))}")
    for target, asset in pending:
        _download_verified(asset, target)
        print(f"Installed at: {target}")

    installed_bytes = sum(path.stat().st_size for path, _ in states if path.is_file())
    print(f"Disk usage: {format_bytes(installed_bytes)}")


def preflight_backend(
    backend: BackendSpec,
    model_directory: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> int:
    model_directory = model_directory.resolve()
    missing: list[Path] = []
    invalid: list[Path] = []

    for asset in backend.assets:
        target = _asset_path(model_directory, asset)
        if not target.exists():
            missing.append(target)
            print(f"MISSING: {target}", file=sys.stderr)
        elif not target.is_file() or not _matches_manifest(target, asset):
            invalid.append(target)
            print(f"CHECKSUM INVALID: {target}", file=sys.stderr)
        else:
            print(f"VERIFIED: {target}")

    if missing or invalid:
        command = _setup_command(
            backend.name,
            model_directory,
            manifest_path=manifest_path,
            repair=bool(invalid),
        )
        print(f"Assets are not ready; run: {command}", file=sys.stderr)
        return 2

    print(f"Preflight ready: {backend.name} assets are verified")
    return 0


def _parse_asset(document: Any) -> AssetSpec:
    try:
        relative_path = PurePosixPath(str(document["path"]))
        size_bytes = int(document["size_bytes"])
        sha256 = str(document["sha256"]).lower()
        name = str(document["name"])
        url = str(document["url"])
    except (KeyError, TypeError, ValueError) as error:
        raise AssetError("manifest contains an invalid asset entry") from error

    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise AssetError(f"asset path must stay inside the model directory: {relative_path}")
    if size_bytes < 0 or len(sha256) != 64:
        raise AssetError(f"asset metadata is invalid for {name}")
    return AssetSpec(name, Path(*relative_path.parts), url, size_bytes, sha256)


def _asset_path(model_directory: Path, asset: AssetSpec) -> Path:
    return model_directory / asset.relative_path


def _matches_manifest(path: Path, asset: AssetSpec) -> bool:
    return path.stat().st_size == asset.size_bytes and asset_sha256(path) == asset.sha256


def asset_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as asset_file:
        for chunk in iter(lambda: asset_file.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(asset: AssetSpec, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.part")
    partial.unlink(missing_ok=True)
    try:
        with urlopen(asset.url) as response, partial.open("wb") as destination:
            shutil.copyfileobj(response, destination, DOWNLOAD_CHUNK_BYTES)
        if not _matches_manifest(partial, asset):
            raise AssetError(
                f"downloaded checksum-invalid asset for {asset.name}; "
                "the partial download was removed"
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _recovery_command(backend_name: str, model_directory: Path, manifest_path: Path) -> str:
    return _setup_command(
        backend_name,
        model_directory,
        manifest_path=manifest_path,
        repair=True,
    )


def _setup_command(
    backend_name: str,
    model_directory: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    repair: bool,
) -> str:
    arguments = [
        "python",
        "scripts/setup_models.py",
        "--backend",
        backend_name,
        "--model-dir",
        str(model_directory),
    ]
    if manifest_path != DEFAULT_MANIFEST:
        arguments.extend(("--manifest", str(manifest_path)))
    if repair:
        arguments.append("--repair")
    return shlex.join(arguments)


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KiB", "MiB", "GiB"):
        value /= 1024
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
    raise AssertionError("unreachable")
