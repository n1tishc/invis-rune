from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from magicians_eraser.assets import (
    DEFAULT_MANIFEST,
    DEFAULT_MODEL_DIRECTORY,
    AssetSpec,
    load_backend,
    preflight_backend,
)
from magicians_eraser.live_io import (
    OpenCVCamera,
    OpenCVMaskSelector,
    OpenCVQualificationDisplay,
    PeakProcessMemory,
    PrefetchedFrameSource,
)
from magicians_eraser.qualification import (
    LiveQualificationConfig,
    LiveQualificationSession,
    QualificationEnvironment,
    write_qualification_report,
)
from magicians_eraser.runtime import verify_runtime
from magicians_eraser.trackers.edgetam_live import EdgeTAMLiveSegmenter

QUALIFICATION_SECONDS = 300.0
MEMORY_GROWTH_LIMIT_BYTES = 128 * 1024 * 1024
TEMPORAL_MEMORY_LIMIT_FRAMES = 16
WARMUP_FRAMES = 10
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAM21_TINY_CHECKPOINT = PROJECT_ROOT / ".models" / "sam2.1" / "sam2.1_hiera_tiny.pt"
SAM21_TINY_CONFIG = PROJECT_ROOT / "config" / "sam2.1_hiera_t.yaml"


def qualification_main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Qualify mask-seeded EdgeTAM on the actual M2 webcam and MPS pipeline."
    )
    parser.add_argument("--backend", choices=("edgetam", "sam2.1-tiny"), default="edgetam")
    parser.add_argument("--camera", type=int, default=0)
    mask_input = parser.add_mutually_exclusive_group(required=True)
    mask_input.add_argument("--initial-mask", type=Path)
    mask_input.add_argument(
        "--select-mask",
        action="store_true",
        help="freeze the first frame and trace an in-memory Target seed with the mouse",
    )
    parser.add_argument(
        "--selected-mask-output",
        type=Path,
        help="explicitly retain a selected binary seed for repeated development trials",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--target-id", required=True)
    parser.add_argument(
        "--inference-resolution",
        type=int,
        choices=(1024, 768, 512, 256),
        default=1024,
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=QUALIFICATION_SECONDS,
        help="run length; values below 300 seconds produce a blocked smoke report",
    )
    parser.add_argument(
        "--motion",
        action="append",
        choices=("translation", "rotation", "scale", "occlusion"),
        default=[],
        help="operator-observed motion exercised during this run; repeat for each motion",
    )
    parser.add_argument(
        "--identity-preserved",
        action="store_true",
        help="operator confirms the overlay stayed with the supplied physical Target",
    )
    options = parser.parse_args(arguments)

    try:
        if options.output.exists():
            raise FileExistsError(f"qualification report already exists: {options.output}")
        if options.selected_mask_output is not None and options.selected_mask_output.exists():
            raise FileExistsError(
                f"selected mask output already exists: {options.selected_mask_output}"
            )
        if options.selected_mask_output is not None and not options.select_mask:
            raise ValueError("--selected-mask-output requires --select-mask")
        verify_runtime()
        backend = load_backend(DEFAULT_MANIFEST, options.backend)
        if preflight_backend(backend, DEFAULT_MODEL_DIRECTORY, manifest_path=DEFAULT_MANIFEST):
            return 2
        model_asset = _model_asset(backend.assets)
        model_path = DEFAULT_MODEL_DIRECTORY / model_asset.relative_path
        environment = QualificationEnvironment(
            model_sha256=_sha256(model_path),
            backend_revision=backend.revision,
            python_version=".".join(str(part) for part in sys.version_info[:3]),
            dependency_versions=_dependency_versions(),
        )
        checkpoint_path, config_path = _backend_paths(options.backend)
        tracker = EdgeTAMLiveSegmenter.load(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            device="mps",
            inference_resolution=options.inference_resolution,
        )
        try:
            source = OpenCVCamera.open(options.camera)
        except Exception:
            tracker.close()
            raise
        live_source: OpenCVCamera | PrefetchedFrameSource = source
        if options.select_mask:
            first_frame = source.read()
            if first_frame is None:
                source.close()
                tracker.close()
                raise RuntimeError("webcam returned no frame for Target selection")
            try:
                initial_mask = OpenCVMaskSelector().select(first_frame)
            except Exception:
                source.close()
                tracker.close()
                raise
            if options.selected_mask_output is not None:
                options.selected_mask_output.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(initial_mask.astype(np.uint8) * 255, mode="L").save(
                    options.selected_mask_output
                )
            live_frame = source.read()
            if live_frame is None:
                source.close()
                tracker.close()
                raise RuntimeError("webcam returned no live frame after Target selection")
            live_source = PrefetchedFrameSource(live_frame, source)
        else:
            initial_mask = (
                np.asarray(Image.open(options.initial_mask).convert("L"), dtype=np.uint8) > 0
            )
        try:
            display = OpenCVQualificationDisplay()
        except Exception:
            live_source.close()
            tracker.close()
            raise
        report = LiveQualificationSession(
            source=live_source,
            tracker=tracker,
            display=display,
            memory=PeakProcessMemory(),
            environment=environment,
        ).run(
            LiveQualificationConfig(
                session_id=options.session_id,
                target_id=options.target_id,
                backend=(
                    "edgetam-pytorch" if options.backend == "edgetam" else "sam2.1-tiny-pytorch"
                ),
                compute_backend="mps",
                inference_resolution=options.inference_resolution,
                run_duration_seconds=options.duration_seconds,
                required_duration_seconds=QUALIFICATION_SECONDS,
                warmup_frames=WARMUP_FRAMES,
                minimum_displayed_fps=15.0,
                maximum_p95_end_to_end_ms=150.0,
                maximum_memory_growth_bytes=MEMORY_GROWTH_LIMIT_BYTES,
                temporal_memory_limit_frames=TEMPORAL_MEMORY_LIMIT_FRAMES,
                exercised_motions=tuple(dict.fromkeys(options.motion)),
                identity_preserved=options.identity_preserved,
            ),
            initial_mask,
        )
        write_qualification_report(report, options.output)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Live tracker qualification failed: {error}", file=sys.stderr)
        return 2

    print(f"Qualification status: {report.status}")
    print(f"Displayed FPS: {report.displayed_fps:.1f}")
    print(f"p95 end-to-end: {report.end_to_end_ms.p95:.1f} ms")
    print(f"p95 tracker inference: {report.steady_state_inference_ms.p95:.1f} ms")
    print(f"Peak process memory: {report.peak_process_memory_bytes} bytes")
    print(f"Report: {options.output.resolve()}")
    for blocker in report.blockers:
        print(f"BLOCKED: {blocker}")
    return 0 if report.status == "qualified" else 1


def _model_asset(assets: tuple[AssetSpec, ...]) -> AssetSpec:
    for asset in assets:
        if asset.relative_path.suffix == ".pt":
            return asset
    raise ValueError("tracker manifest does not contain its checkpoint")


def _backend_paths(backend: str) -> tuple[Path, Path]:
    if backend == "edgetam":
        from magicians_eraser.trackers.edgetam import DEFAULT_CHECKPOINT, DEFAULT_CONFIG

        return DEFAULT_CHECKPOINT, DEFAULT_CONFIG
    if backend == "sam2.1-tiny":
        return SAM21_TINY_CHECKPOINT, SAM21_TINY_CONFIG
    raise ValueError(f"unsupported temporal backend: {backend}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dependency_versions() -> dict[str, str]:
    names = (
        "edgetam",
        "hydra-core",
        "mediapipe",
        "numpy",
        "opencv-contrib-python",
        "pillow",
        "timm",
        "torch",
        "torchvision",
    )
    return {name: importlib.metadata.version(name) for name in names}
