"""Bundle delivery: download, verify, swap, verify-serving, rollback.

The deployer is stdlib-only host code (deploy/bundle_deploy.py); these
tests drive it with a fake fetcher (descriptor/asset/health/metadata)
and a fake docker runner, so the verification and rollback paths run
without a server, registry, or network.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "deploy" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bundle_deploy = _load("bundle_deploy")
bundle_descriptor = _load("bundle_descriptor")

ASSET_URL = (
    "https://github.com/sanath-upadhya/cricket-predictor"
    "/releases/download/v9.9.9/cricket-serving-bundle-v9.zip"
)
DESCRIPTOR_URL = "https://example.invalid/bundle-release.json"
HEALTH_URL = "http://127.0.0.1:3400/api/healthz"


def make_bundle_zip(model: str, fmt: int, extra: dict | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        manifest = {"bundle_format_version": fmt, "model_version": model}
        manifest.update(extra or {})
        archive.writestr("serving-bundle/manifest.json", json.dumps(manifest))
        archive.writestr("serving-bundle/data/metadata.json", "{}")
    return buffer.getvalue()


def make_descriptor(payload: bytes, model: str = "model-new", fmt: int = 9) -> dict:
    return {
        "asset_url": ASSET_URL,
        "bundle_format_version": fmt,
        "bundle_id": f"v{fmt}-{model}",
        "expected_whatif_formats": ["ODI", "T20"],
        "model_version": model,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


class FakeServer:
    """Health/metadata reflect whichever bundle dir the 'container' reads."""

    def __init__(self, app_dir: Path, descriptor: dict, payload: bytes) -> None:
        self.app_dir = app_dir
        self.descriptor = descriptor
        self.payload = payload
        self.health_override: dict | None = None
        self.docker_calls: list[list[str]] = []
        self.compat_ok = True
        self.compose_ok = True

    def serving_model(self) -> str:
        manifest = self.app_dir / "artifacts/serving-bundle/manifest.json"
        return json.loads(manifest.read_text())["model_version"]

    def fetcher(self, url: str) -> bytes:
        if url == DESCRIPTOR_URL:
            return json.dumps(self.descriptor).encode()
        if url == ASSET_URL:
            return self.payload
        if url == HEALTH_URL:
            health = self.health_override or {
                "status": "ok",
                "model_version": self.serving_model(),
                "bundle_loaded": True,
            }
            return json.dumps(health).encode()
        if url.endswith("/api/metadata"):
            return json.dumps({"whatif_formats": ["ODI", "T20"]}).encode()
        raise AssertionError(f"unexpected fetch {url}")

    def runner(self, argv, **kwargs):
        self.docker_calls.append(list(argv))
        if argv[:2] == ["docker", "run"]:  # in-image check_bundle
            return subprocess.CompletedProcess(
                argv, 0 if self.compat_ok else 1, "", "unsupported format"
            )
        if argv[:2] == ["docker", "compose"]:
            return subprocess.CompletedProcess(
                argv, 0 if self.compose_ok else 1, "", "compose failed"
            )
        raise AssertionError(f"unexpected docker call {argv}")


@pytest.fixture()
def app_dir(tmp_path: Path) -> Path:
    bundle = tmp_path / "artifacts/serving-bundle"
    bundle.mkdir(parents=True)
    (bundle / "manifest.json").write_text(
        json.dumps({"bundle_format_version": 5, "model_version": "model-old"})
    )
    return tmp_path


def deployer(app_dir: Path, server: FakeServer, **overrides):
    return bundle_deploy.BundleDeployer(
        app_dir=app_dir,
        image="ghcr.io/sanath-upadhya/cricket-predictor:latest",
        image_id="sha256:image-1",
        health_url=HEALTH_URL,
        descriptor_url=DESCRIPTOR_URL,
        fetcher=server.fetcher,
        runner=server.runner,
        sleep=lambda _: None,
        **overrides,
    )


def test_successful_swap_verifies_serving_and_keeps_prev(app_dir: Path) -> None:
    payload = make_bundle_zip("model-new", 9)
    server = FakeServer(app_dir, make_descriptor(payload), payload)

    assert deployer(app_dir, server).run() == 0

    manifest = json.loads((app_dir / "artifacts/serving-bundle/manifest.json").read_text())
    assert manifest["model_version"] == "model-new"
    prev = json.loads((app_dir / "artifacts/serving-bundle.prev/manifest.json").read_text())
    assert prev["model_version"] == "model-old"
    marker = json.loads((app_dir / "artifacts/.bundle-deployed.json").read_text())
    assert marker["model_version"] == "model-new"
    assert marker["sha256"] == hashlib.sha256(payload).hexdigest()
    # Compat check ran in the image, and the swap force-recreated.
    assert any(call[:2] == ["docker", "run"] for call in server.docker_calls)
    assert any("--force-recreate" in call for call in server.docker_calls)
    # Second cycle is a quiet no-op: no download, no docker.
    server.docker_calls.clear()
    assert deployer(app_dir, server).run() == 0
    assert server.docker_calls == []


def test_verification_failure_rolls_back_to_previous_bundle(app_dir: Path) -> None:
    payload = make_bundle_zip("model-new", 9)
    server = FakeServer(app_dir, make_descriptor(payload), payload)
    # New bundle loads but health never reports it serving.
    server.health_override = {
        "status": "degraded",
        "model_version": "model-old",
        "bundle_loaded": False,
    }

    assert deployer(app_dir, server).run() == 1

    manifest = json.loads((app_dir / "artifacts/serving-bundle/manifest.json").read_text())
    assert manifest["model_version"] == "model-old"  # .prev restored
    bad = json.loads((app_dir / "artifacts/serving-bundle.bad/manifest.json").read_text())
    assert bad["model_version"] == "model-new"  # kept for forensics
    failed = json.loads((app_dir / "artifacts/.bundle-failed.json").read_text())
    assert failed["sha256"] == hashlib.sha256(payload).hexdigest()
    # Not retried on the same image.
    server.docker_calls.clear()
    server.health_override = None
    assert deployer(app_dir, server).run() == 0
    assert server.docker_calls == []


def test_sha_mismatch_swaps_nothing(app_dir: Path) -> None:
    payload = make_bundle_zip("model-new", 9)
    descriptor = make_descriptor(payload)
    descriptor["sha256"] = "0" * 64
    server = FakeServer(app_dir, descriptor, payload)

    assert deployer(app_dir, server).run() == 1
    assert server.serving_model() == "model-old"
    assert server.docker_calls == []


def test_manifest_mismatch_swaps_nothing(app_dir: Path) -> None:
    payload = make_bundle_zip("model-other", 9)
    server = FakeServer(app_dir, make_descriptor(payload), payload)

    assert deployer(app_dir, server).run() == 1
    assert server.serving_model() == "model-old"
    assert server.docker_calls == []


def test_image_that_cannot_read_bundle_blocks_swap(app_dir: Path) -> None:
    payload = make_bundle_zip("model-new", 9)
    server = FakeServer(app_dir, make_descriptor(payload), payload)
    server.compat_ok = False  # old image rejects the new format

    assert deployer(app_dir, server).run() == 1
    assert server.serving_model() == "model-old"
    assert not any("--force-recreate" in c for c in server.docker_calls)


def test_zip_slip_is_refused(app_dir: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("serving-bundle/manifest.json", "{}")
        archive.writestr("../escape.txt", "x")
    payload = buffer.getvalue()
    server = FakeServer(app_dir, make_descriptor(payload), payload)

    assert deployer(app_dir, server).run() == 1
    assert not (app_dir / "escape.txt").exists()
    assert server.serving_model() == "model-old"


def test_descriptor_fetch_failure_is_a_quiet_skip(app_dir: Path) -> None:
    payload = make_bundle_zip("model-new", 9)
    server = FakeServer(app_dir, make_descriptor(payload), payload)

    def broken_fetcher(url: str) -> bytes:
        raise OSError("network down")

    worker = deployer(app_dir, server)
    worker.fetcher = broken_fetcher
    assert worker.run() == 0
    assert server.serving_model() == "model-old"


def test_off_repo_asset_url_is_rejected(app_dir: Path) -> None:
    payload = make_bundle_zip("model-new", 9)
    descriptor = make_descriptor(payload)
    descriptor["asset_url"] = "https://example.com/evil.zip"
    server = FakeServer(app_dir, descriptor, payload)

    assert deployer(app_dir, server).run() == 0  # skipped, nothing touched
    assert server.serving_model() == "model-old"
    assert server.docker_calls == []


def test_dry_run_verifies_without_swapping(app_dir: Path) -> None:
    payload = make_bundle_zip("model-new", 9)
    server = FakeServer(app_dir, make_descriptor(payload), payload)

    assert deployer(app_dir, server, dry_run=True).run() == 0
    assert server.serving_model() == "model-old"
    assert not any("--force-recreate" in c for c in server.docker_calls)


def test_descriptor_helper_round_trips_a_zip(tmp_path: Path) -> None:
    payload = make_bundle_zip("model-new", 9)
    zip_path = tmp_path / "cricket-serving-bundle-v9.zip"
    zip_path.write_bytes(payload)

    descriptor = bundle_descriptor.descriptor_for(zip_path, "v9.9.9", ["ODI", "T20"])

    assert descriptor == make_descriptor(payload)
    bundle_deploy.validate_descriptor(descriptor)


def test_committed_descriptor_is_valid() -> None:
    descriptor = json.loads((REPO / "deploy/bundle-release.json").read_text())
    bundle_deploy.validate_descriptor(descriptor)
