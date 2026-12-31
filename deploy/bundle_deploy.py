#!/usr/bin/env python3
"""Automated serving-bundle delivery for the Cricket Predictor.

Run by deploy/auto-deploy.sh on every cricket-deploy.timer cycle, after
the image step. The desired bundle is declared in deploy/bundle-release.json
on main (fetched raw from GitHub each cycle, so merging a descriptor change
is the trigger -- the server checkout is deliberately never git-pulled by
the deployer). The bundle zip itself is a GitHub Release asset: it is built
where the training artifacts live, which is not CI, so publishing stays a
builder step (see DEPLOYMENT.md, "Automated bundle deploys"); everything
after publishing is automatic:

  fetch descriptor -> already serving it? stop
                   -> download asset to a .part file, verify SHA-256
                   -> safe-unzip to staging, manifest must match descriptor
                   -> prove the target image can read it (check_bundle
                      inside the image, so an old image never gets a
                      bundle format it rejects)
                   -> atomic swap (current becomes serving-bundle.prev)
                   -> docker compose up --force-recreate --wait
                   -> verify /api/healthz serves the descriptor's
                      model_version with bundle_loaded, and /api/metadata
                      carries the expected what-if formats
                   -> any failure: swap .prev back, force-recreate,
                      verify the old model, record the failed bundle so
                      it is not retried until the image or descriptor
                      changes

A deploy counts as done only when the new bundle is verified serving.
Stdlib only: this runs on the VPS host python3, outside the container.

Environment overrides (used by tests; production uses the defaults):
  CRICKET_APP_DIR               checkout/compose dir (default /opt/cricket)
  CRICKET_IMAGE                 image to run (default GHCR :latest)
  CRICKET_HEALTH_URL            default http://127.0.0.1:3400/api/healthz
  CRICKET_BUNDLE_DESCRIPTOR_URL desired-bundle descriptor on main
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_DESCRIPTOR_URL = (
    "https://raw.githubusercontent.com/sanath-upadhya/cricket-predictor"
    "/main/deploy/bundle-release.json"
)
MAX_BUNDLE_BYTES = 512 * 1024 * 1024
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

Runner = Callable[..., subprocess.CompletedProcess[str]]
Fetcher = Callable[[str], bytes]


def log(level: str, event: str, message: str, **fields: Any) -> None:
    """One JSON line per event, in the same shape as the app's logs.

    Stdlib only (this runs outside the container), so it repeats the few
    keys of cricket_predictor.logs instead of importing them. Events are
    listed in LOGGING.md.
    """
    line = {
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "level": level,
        "service": "cricket-bundle-deploy",
        "event": event,
        "msg": message,
        **fields,
    }
    print(json.dumps(line, default=str), flush=True)


class BundleDeployError(Exception):
    """A bundle deploy step failed; message is safe to log."""


def fetch_bytes(url: str, timeout: float = 120.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "cricket-bundle-deploy"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(MAX_BUNDLE_BYTES + 1)
    if len(data) > MAX_BUNDLE_BYTES:
        raise BundleDeployError(f"download from {url} exceeds {MAX_BUNDLE_BYTES} bytes")
    return data


def fetch_json(url: str, fetcher: Fetcher = fetch_bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(fetcher(url))
    except Exception as exc:  # network, HTTP, JSON: all "not this cycle"
        raise BundleDeployError(f"could not fetch JSON from {url}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BundleDeployError(f"JSON from {url} is not an object")
    return parsed


def validate_descriptor(descriptor: dict[str, Any]) -> dict[str, Any]:
    """Reject a malformed or off-repo descriptor before touching anything."""
    for field in ("bundle_id", "model_version", "asset_url", "sha256"):
        if not isinstance(descriptor.get(field), str) or not descriptor[field]:
            raise BundleDeployError(f"descriptor is missing a string {field!r}")
    if not isinstance(descriptor.get("bundle_format_version"), int):
        raise BundleDeployError("descriptor is missing an integer 'bundle_format_version'")
    if not SHA256_RE.match(descriptor["sha256"]):
        raise BundleDeployError("descriptor sha256 is not 64 lowercase hex chars")
    url = urlparse(descriptor["asset_url"])
    if (
        url.scheme != "https"
        or url.netloc != "github.com"
        or not url.path.startswith("/sanath-upadhya/cricket-predictor/releases/download/")
    ):
        raise BundleDeployError(
            "descriptor asset_url must be a cricket-predictor GitHub Release "
            f"asset, got {descriptor['asset_url']!r}"
        )
    formats = descriptor.get("expected_whatif_formats", [])
    if not isinstance(formats, list) or not all(isinstance(f, str) for f in formats):
        raise BundleDeployError("descriptor expected_whatif_formats must be a list of strings")
    return descriptor


def read_json_file(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def safe_extract(zip_path: Path, staging: Path) -> Path:
    """Unzip into staging, refusing path traversal; return bundle root."""
    staging.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = (staging / info.filename).resolve()
            if not str(target).startswith(str(staging.resolve()) + os.sep) and (
                target != staging.resolve()
            ):
                raise BundleDeployError(f"unsafe path in bundle zip: {info.filename!r}")
        archive.extractall(staging)
    if (staging / "manifest.json").is_file():
        return staging
    nested = staging / "serving-bundle"
    if (nested / "manifest.json").is_file():
        return nested
    raise BundleDeployError("bundle zip contains no manifest.json at its root")


def chmod_readable(root: Path) -> None:
    """a+rX: the container's non-root user must read every bundle file."""
    for path in [root, *root.rglob("*")]:
        mode = path.stat().st_mode
        path.chmod(mode | 0o444 | (0o111 if path.is_dir() or mode & 0o111 else 0))


def manifest_of(bundle_dir: Path) -> dict[str, Any]:
    manifest = read_json_file(bundle_dir / "manifest.json")
    if manifest is None:
        raise BundleDeployError(f"no readable manifest.json in {bundle_dir}")
    return manifest


class BundleDeployer:
    def __init__(
        self,
        app_dir: Path,
        image: str,
        image_id: str = "",
        health_url: str = "http://127.0.0.1:3400/api/healthz",
        descriptor_url: str = DEFAULT_DESCRIPTOR_URL,
        fetcher: Fetcher = fetch_bytes,
        runner: Runner = subprocess.run,
        sleep: Callable[[float], None] = time.sleep,
        dry_run: bool = False,
    ) -> None:
        self.app_dir = app_dir
        self.artifacts = app_dir / "artifacts"
        self.bundle_dir = self.artifacts / "serving-bundle"
        self.prev_dir = self.artifacts / "serving-bundle.prev"
        self.bad_dir = self.artifacts / "serving-bundle.bad"
        self.marker_file = self.artifacts / ".bundle-deployed.json"
        self.failed_file = self.artifacts / ".bundle-failed.json"
        self.image = image
        self.image_id = image_id or image
        self.health_url = health_url
        self.metadata_url = health_url.rsplit("/api/healthz", 1)[0] + "/api/metadata"
        self.descriptor_url = descriptor_url
        self.fetcher = fetcher
        self.runner = runner
        self.sleep = sleep
        self.dry_run = dry_run

    # -- serving verification -------------------------------------------------
    def serving_state(self) -> dict[str, Any] | None:
        try:
            return fetch_json(self.health_url, self.fetcher)
        except BundleDeployError:
            return None

    def verify_serving(self, model_version: str, whatif_formats: list[str]) -> bool:
        """Done means: health ok, bundle loaded, expected model serving."""
        for _ in range(6):
            health = self.serving_state()
            if (
                health is not None
                and health.get("status") == "ok"
                and health.get("bundle_loaded") is True
                and health.get("model_version") == model_version
            ):
                if not whatif_formats:
                    return True
                try:
                    metadata = fetch_json(self.metadata_url, self.fetcher)
                except BundleDeployError:
                    metadata = {}
                if set(whatif_formats) <= set(metadata.get("whatif_formats") or []):
                    return True
            self.sleep(5)
        return False

    # -- docker steps ----------------------------------------------------------
    def compose_recreate(self) -> bool:
        env = {**os.environ, "CRICKET_IMAGE": self.image}
        try:
            result = self.runner(
                ["docker", "compose", "up", "--detach", "--force-recreate", "--wait"],
                cwd=self.app_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=360,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log(
                "ERROR",
                "bundle_deploy.recreate_failed",
                "docker compose recreate failed to run",
                error=str(exc),
            )
            return False
        if result.returncode != 0:
            log(
                "ERROR",
                "bundle_deploy.recreate_failed",
                f"docker compose recreate exited {result.returncode}",
                exit_code=result.returncode,
                output=(result.stderr or result.stdout or "").strip().splitlines()[-5:],
            )
            return False
        return True

    def image_can_read(self, bundle_root: Path) -> bool:
        """Prove the target image's own loader accepts this bundle format."""
        code = "from cricket_predictor.api.bundle import check_bundle; check_bundle('/bundle')"
        try:
            result = self.runner(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "-v",
                    f"{bundle_root}:/bundle:ro",
                    "--entrypoint",
                    "python",
                    self.image,
                    "-c",
                    code,
                ],
                capture_output=True,
                text=True,
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log(
                "ERROR",
                "bundle_deploy.incompatible",
                "bundle compatibility check failed to run",
                error=str(exc),
            )
            return False
        if result.returncode != 0:
            log(
                "ERROR",
                "bundle_deploy.incompatible",
                "bundle compatibility check failed in target image",
                exit_code=result.returncode,
                output=(result.stderr or result.stdout or "").strip().splitlines()[-3:],
            )
            return False
        return True

    # -- swap / rollback --------------------------------------------------------
    def swap_in(self, bundle_root: Path) -> None:
        """Atomic-ish swap: current -> .prev, staged -> serving-bundle."""
        old_prev = self.artifacts / "serving-bundle.prev-old"
        shutil.rmtree(old_prev, ignore_errors=True)
        if self.prev_dir.exists():
            self.prev_dir.rename(old_prev)
        if self.bundle_dir.exists():
            self.bundle_dir.rename(self.prev_dir)
        bundle_root.rename(self.bundle_dir)
        shutil.rmtree(old_prev, ignore_errors=True)

    def rollback(self, previous_model: str | None) -> bool:
        shutil.rmtree(self.bad_dir, ignore_errors=True)
        if self.bundle_dir.exists():
            self.bundle_dir.rename(self.bad_dir)
        if not self.prev_dir.exists():
            log(
                "ERROR",
                "bundle_deploy.rollback_failed",
                "no previous bundle to roll back to; manual intervention needed",
            )
            return False
        self.prev_dir.rename(self.bundle_dir)
        chmod_readable(self.bundle_dir)
        if not self.compose_recreate():
            log(
                "ERROR",
                "bundle_deploy.rollback_failed",
                "rollback recreate failed; manual intervention needed",
            )
            return False
        if previous_model and not self.verify_serving(previous_model, []):
            log(
                "ERROR",
                "bundle_deploy.rollback_failed",
                "rollback did not verify the previous model serving",
            )
            return False
        log(
            "WARNING",
            "bundle_deploy.rolled_back",
            f"rollback OK: previous bundle ({previous_model}) serving again",
            model_version=previous_model,
        )
        return True

    def record_failed(self, descriptor: dict[str, Any], reason: str) -> None:
        write_json_atomic(
            self.failed_file,
            {
                "sha256": descriptor["sha256"],
                "image_id": self.image_id,
                "bundle_id": descriptor["bundle_id"],
                "reason": reason,
                "failed_at": datetime.now(UTC).isoformat(),
            },
        )

    # -- main flow ---------------------------------------------------------------
    def run(self) -> int:
        try:
            descriptor = validate_descriptor(fetch_json(self.descriptor_url, self.fetcher))
        except BundleDeployError as exc:
            # GitHub unreachable or descriptor broken: never block the image
            # deploy or churn the container; retry next cycle.
            log("WARNING", "bundle_deploy.check_skipped", "skipping bundle check", error=str(exc))
            return 0

        marker = read_json_file(self.marker_file) or {}
        if marker.get("sha256") == descriptor["sha256"]:
            if self.verify_serving(
                descriptor["model_version"],
                descriptor.get("expected_whatif_formats", []),
            ):
                return 0  # desired bundle already verified serving; stay quiet
            log(
                "WARNING",
                "bundle_deploy.not_serving",
                "deployed-bundle marker matches the descriptor but the "
                "expected model is not serving; redeploying the bundle",
            )

        failed = read_json_file(self.failed_file) or {}
        if failed.get("sha256") == descriptor["sha256"] and failed.get("image_id") == self.image_id:
            log(
                "WARNING",
                "bundle_deploy.skipped_failed",
                f"skipping bundle {descriptor['bundle_id']}: it failed a "
                "previous deploy on this image; publish a fixed bundle or "
                "release a new image to retry",
                bundle_id=descriptor["bundle_id"],
                reason=failed.get("reason"),
            )
            return 0

        previous_model: str | None = None
        if self.bundle_dir.exists():
            try:
                previous_model = manifest_of(self.bundle_dir).get("model_version")
            except BundleDeployError:
                previous_model = None

        log(
            "INFO",
            "bundle_deploy.started",
            f"new bundle {descriptor['bundle_id']} "
            f"(model {descriptor['model_version']}, format "
            f"v{descriptor['bundle_format_version']}); downloading",
            bundle_id=descriptor["bundle_id"],
        )
        self.artifacts.mkdir(parents=True, exist_ok=True)
        download = self.artifacts / ".bundle-download.zip.part"
        staging = self.artifacts / f".bundle-staging-{os.getpid()}"
        try:
            try:
                payload = self.fetcher(descriptor["asset_url"])
            except Exception as exc:
                # Asset not uploaded yet / GitHub down: retry next cycle
                # without recording a failure against the bundle itself.
                log(
                    "WARNING",
                    "bundle_deploy.download_failed",
                    "skipping bundle deploy: asset download failed",
                    bundle_id=descriptor["bundle_id"],
                    error=str(exc),
                )
                return 0
            digest = hashlib.sha256(payload).hexdigest()
            if digest != descriptor["sha256"]:
                self.record_failed(descriptor, "sha256 mismatch")
                log(
                    "ERROR",
                    "bundle_deploy.failed",
                    f"bundle sha256 mismatch (got {digest}, descriptor "
                    f"says {descriptor['sha256']}); not swapping anything",
                    bundle_id=descriptor["bundle_id"],
                    reason="sha256 mismatch",
                )
                return 1
            download.write_bytes(payload)
            shutil.rmtree(staging, ignore_errors=True)
            bundle_root = safe_extract(download, staging)
            manifest = manifest_of(bundle_root)
            if (
                manifest.get("model_version") != descriptor["model_version"]
                or manifest.get("bundle_format_version") != descriptor["bundle_format_version"]
            ):
                self.record_failed(descriptor, "manifest does not match descriptor")
                log(
                    "ERROR",
                    "bundle_deploy.failed",
                    "bundle manifest "
                    f"({manifest.get('model_version')}, format "
                    f"v{manifest.get('bundle_format_version')}) does not match "
                    "the descriptor; not swapping anything",
                    bundle_id=descriptor["bundle_id"],
                    reason="manifest does not match descriptor",
                )
                return 1
            chmod_readable(bundle_root)
            if not self.image_can_read(bundle_root):
                self.record_failed(descriptor, "target image cannot read bundle")
                log(
                    "ERROR",
                    "bundle_deploy.failed",
                    "target image cannot read this bundle; keeping the "
                    "current bundle (deploy a newer image first)",
                    bundle_id=descriptor["bundle_id"],
                    reason="target image cannot read bundle",
                )
                return 1
            if self.dry_run:
                log(
                    "INFO",
                    "bundle_deploy.dry_run",
                    f"dry run OK: bundle {descriptor['bundle_id']} verified, not swapped",
                )
                return 0

            self.swap_in(bundle_root)
            verified = self.compose_recreate() and self.verify_serving(
                descriptor["model_version"],
                descriptor.get("expected_whatif_formats", []),
            )
            if verified:
                write_json_atomic(
                    self.marker_file,
                    {
                        "bundle_id": descriptor["bundle_id"],
                        "sha256": descriptor["sha256"],
                        "model_version": descriptor["model_version"],
                        "bundle_format_version": descriptor["bundle_format_version"],
                        "image_id": self.image_id,
                        "deployed_at": datetime.now(UTC).isoformat(),
                    },
                )
                self.failed_file.unlink(missing_ok=True)
                log(
                    "INFO",
                    "bundle_deploy.completed",
                    f"bundle deploy OK: {descriptor['bundle_id']} verified "
                    f"serving (model {descriptor['model_version']}); previous "
                    "bundle kept at artifacts/serving-bundle.prev",
                    bundle_id=descriptor["bundle_id"],
                    model_version=descriptor["model_version"],
                )
                return 0

            log(
                "ERROR",
                "bundle_deploy.failed",
                f"bundle {descriptor['bundle_id']} did not verify as serving; rolling back",
                bundle_id=descriptor["bundle_id"],
                reason="post-swap verification failed",
            )
            self.record_failed(descriptor, "post-swap verification failed")
            self.rollback(previous_model)
            return 1
        except BundleDeployError as exc:
            self.record_failed(descriptor, str(exc))
            log(
                "ERROR",
                "bundle_deploy.failed",
                "bundle deploy failed before swap",
                bundle_id=descriptor["bundle_id"],
                reason=str(exc),
            )
            return 1
        finally:
            download.unlink(missing_ok=True)
            shutil.rmtree(staging, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app-dir",
        default=os.environ.get("CRICKET_APP_DIR", "/opt/cricket"),
    )
    parser.add_argument(
        "--image",
        default=os.environ.get("CRICKET_IMAGE", "ghcr.io/sanath-upadhya/cricket-predictor:latest"),
    )
    parser.add_argument("--image-id", default="")
    parser.add_argument(
        "--health-url",
        default=os.environ.get("CRICKET_HEALTH_URL", "http://127.0.0.1:3400/api/healthz"),
    )
    parser.add_argument(
        "--descriptor-url",
        default=os.environ.get("CRICKET_BUNDLE_DESCRIPTOR_URL", DEFAULT_DESCRIPTOR_URL),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    deployer = BundleDeployer(
        app_dir=Path(args.app_dir),
        image=args.image,
        image_id=args.image_id,
        health_url=args.health_url,
        descriptor_url=args.descriptor_url,
        dry_run=args.dry_run,
    )
    try:
        return deployer.run()
    except Exception as exc:  # disk full, corrupt zip, permissions...
        log(
            "ERROR",
            "bundle_deploy.crashed",
            "bundle deployer stopped on an unexpected error",
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
