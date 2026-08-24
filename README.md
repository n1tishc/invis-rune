# Magician's Eraser

Magician's Eraser is a local, fixed-camera illusion that makes one moving physical
Target disappear from the displayed scene. This repository currently contains the
explicit EdgeTAM environment and asset preparation delivered by Ticket 01.

## Prepare the pinned environment

The tested interpreter is CPython 3.12.6 on Apple Silicon macOS. The complete
transitive environment is frozen in `uv.lock`; EdgeTAM itself is installed from the
immutable upstream revision `7711e012a30a2402c4eaab637bdb00a521302c91`.

```bash
uv venv --python 3.12.6
uv sync --active --frozen
```

`uv sync` prepares Python packages but does not install model weights.

## Install EdgeTAM assets explicitly

Only this explicit command accesses the pinned asset URLs:

```bash
.venv/bin/python scripts/setup_models.py --backend edgetam
```

The command announces the expected transfer, installs the 53.5 MiB EdgeTAM checkpoint
under `.models/edgetam/edgetam.pt` and the 7.5 MiB Hand Landmarker task under
`.models/mediapipe/hand_landmarker.task`, verifies each pinned byte size and SHA-256
digest, and reports resulting disk usage. `.models/` is excluded from Git. Re-running
the command verifies and reuses valid assets without downloading them.

If an installed checkpoint is corrupt, setup leaves it untouched and prints a
recovery command using `--repair`. A downloaded file is promoted atomically only
after verification; an invalid partial file is removed.

## Run download-free preflight

Application startup must use this check before loading EdgeTAM:

```bash
.venv/bin/python scripts/preflight.py --backend edgetam
```

Preflight performs no download. It first checks CPython 3.12.6, exact installed
package versions, and imports for EdgeTAM, MediaPipe, PyTorch, and torchvision. It
also confirms that EdgeTAM's installed source metadata names the pinned immutable
commit. It then succeeds only when every requested asset is present and matches the
manifest. Otherwise it distinguishes a missing asset from a checksum-invalid asset
and prints the corrective setup command.

All inference and asset storage are local. The project has no upload, cloud
inference, telemetry, or automatic model-download path.

## Verify Ticket 01

The automated workflow tests use only temporary local files:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/mypy src scripts tests
.venv/bin/ruff check .
```
