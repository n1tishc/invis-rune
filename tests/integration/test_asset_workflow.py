from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = PROJECT_ROOT / "scripts" / "setup_models.py"
PREFLIGHT_SCRIPT = PROJECT_ROOT / "scripts" / "preflight.py"


class AssetWorkflowTests(unittest.TestCase):
    def test_setup_installs_and_reuses_a_verified_backend_asset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            payload = b"known EdgeTAM checkpoint fixture"
            source = workspace / "source.pt"
            source.write_bytes(payload)
            manifest = self._write_manifest(workspace, source, payload)
            model_directory = workspace / "models"

            first_run = self._run_setup(manifest, model_directory)

            self.assertEqual(first_run.returncode, 0, first_run.stderr)
            self.assertIn("Expected download: 32 B", first_run.stdout)
            self.assertIn(
                f"Installed at: {model_directory.resolve() / 'edgetam' / 'edgetam.pt'}",
                first_run.stdout,
            )
            self.assertIn("Disk usage: 32 B", first_run.stdout)
            self.assertEqual((model_directory / "edgetam" / "edgetam.pt").read_bytes(), payload)

            source.unlink()
            repeat_run = self._run_setup(manifest, model_directory)

            self.assertEqual(repeat_run.returncode, 0, repeat_run.stderr)
            self.assertIn("already verified; no download needed", repeat_run.stdout)
            self.assertIn("Expected download: 0 B", repeat_run.stdout)
            self.assertIn("Disk usage: 32 B", repeat_run.stdout)

    def test_preflight_reports_a_missing_asset_without_downloading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            payload = b"available only at the source"
            source = workspace / "source.pt"
            source.write_bytes(payload)
            manifest = self._write_manifest(workspace, source, payload)
            model_directory = workspace / "models"

            result = self._run_preflight(manifest, model_directory)

            self.assertEqual(result.returncode, 2)
            self.assertIn("MISSING", result.stderr)
            self.assertIn("run: python scripts/setup_models.py", result.stderr)
            self.assertFalse((model_directory / "edgetam" / "edgetam.pt").exists())

    def test_preflight_distinguishes_a_checksum_invalid_asset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            expected_payload = b"expected checkpoint"
            source = workspace / "source.pt"
            source.write_bytes(expected_payload)
            manifest = self._write_manifest(workspace, source, expected_payload)
            model_directory = workspace / "models"
            target = model_directory / "edgetam" / "edgetam.pt"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"corrupt checkpoint")

            result = self._run_preflight(manifest, model_directory)

            self.assertEqual(result.returncode, 2)
            self.assertIn("CHECKSUM INVALID", result.stderr)
            self.assertIn("--repair", result.stderr)
            self.assertEqual(target.read_bytes(), b"corrupt checkpoint")

    def test_preflight_confirms_the_pinned_runtime_and_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            payload = b"expected checkpoint"
            source = workspace / "source.pt"
            source.write_bytes(payload)
            manifest = self._write_manifest(workspace, source, payload)
            model_directory = workspace / "models"
            setup_result = self._run_setup(manifest, model_directory)

            result = self._run_preflight(manifest, model_directory)

            self.assertEqual(setup_result.returncode, 0, setup_result.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Runtime verified: CPython 3.12.6", result.stdout)
            self.assertIn("Preflight ready", result.stdout)

    def test_setup_rejects_a_download_with_the_wrong_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            source = workspace / "source.pt"
            source.write_bytes(b"tampered download")
            manifest = self._write_manifest(workspace, source, b"expected checkpoint contents")
            model_directory = workspace / "models"
            target = model_directory / "edgetam" / "edgetam.pt"

            result = self._run_setup(manifest, model_directory)

            self.assertEqual(result.returncode, 2)
            self.assertIn("downloaded checksum-invalid asset", result.stderr)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name("edgetam.pt.part").exists())

    def test_setup_repairs_an_invalid_existing_asset_only_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            expected_payload = b"expected checkpoint"
            source = workspace / "source.pt"
            source.write_bytes(expected_payload)
            manifest = self._write_manifest(workspace, source, expected_payload)
            model_directory = workspace / "models"
            target = model_directory / "edgetam" / "edgetam.pt"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"corrupt checkpoint")

            refused = self._run_setup(manifest, model_directory)
            repaired = self._run_setup(manifest, model_directory, "--repair")

            self.assertEqual(refused.returncode, 2)
            self.assertIn("checksum-invalid asset", refused.stderr)
            self.assertIn(f"--manifest {manifest}", refused.stderr)
            self.assertEqual(repaired.returncode, 0, repaired.stderr)
            self.assertEqual(target.read_bytes(), expected_payload)

    def _run_setup(
        self, manifest: Path, model_directory: Path, *extra_arguments: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(SETUP_SCRIPT),
                "--backend",
                "edgetam",
                "--manifest",
                str(manifest),
                "--model-dir",
                str(model_directory),
                *extra_arguments,
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
            text=True,
        )

    def _run_preflight(
        self, manifest: Path, model_directory: Path
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(PREFLIGHT_SCRIPT),
                "--backend",
                "edgetam",
                "--manifest",
                str(manifest),
                "--model-dir",
                str(model_directory),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
            text=True,
        )

    @staticmethod
    def _write_manifest(workspace: Path, source: Path, payload: bytes) -> Path:
        manifest = workspace / "assets.json"
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "backends": {
                        "edgetam": {
                            "revision": "fixture-revision",
                            "assets": [
                                {
                                    "name": "EdgeTAM checkpoint",
                                    "path": "edgetam/edgetam.pt",
                                    "url": source.as_uri(),
                                    "size_bytes": len(payload),
                                    "sha256": hashlib.sha256(payload).hexdigest(),
                                }
                            ],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        return manifest


if __name__ == "__main__":
    unittest.main()
