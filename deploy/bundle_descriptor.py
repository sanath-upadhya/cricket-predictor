#!/usr/bin/env python3
"""Print the deploy/bundle-release.json descriptor for a built bundle zip.

Builder-side companion to deploy/bundle_deploy.py. After building a bundle
zip where the training artifacts live:

    python3 deploy/bundle_descriptor.py cricket-serving-bundle-v6.zip \
        --release-tag v0.9.0 --whatif-formats ODI,T20,TEST \
        > deploy/bundle-release.json

then upload the zip as a release asset with exactly the same filename
(GitHub release page for the tag, or `gh release upload v0.9.0 <zip>`),
and land the descriptor change through a PR. Merging it is what makes
the server's deploy timer download, verify, swap and verify-serving the
new bundle (see DEPLOYMENT.md, "Automated bundle deploys").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path


def descriptor_for(
    zip_path: Path, release_tag: str, whatif_formats: list[str]
) -> dict[str, object]:
    payload = zip_path.read_bytes()
    with zipfile.ZipFile(zip_path) as archive:
        manifest_name = next(
            (
                name
                for name in archive.namelist()
                if name in ("manifest.json", "serving-bundle/manifest.json")
            ),
            None,
        )
        if manifest_name is None:
            raise SystemExit(f"{zip_path} contains no manifest.json at its root")
        manifest = json.loads(archive.read(manifest_name))
    bundle_format = manifest["bundle_format_version"]
    model_version = manifest["model_version"]
    return {
        "asset_url": (
            "https://github.com/sanath-upadhya/cricket-predictor"
            f"/releases/download/{release_tag}/{zip_path.name}"
        ),
        "bundle_format_version": bundle_format,
        "bundle_id": f"v{bundle_format}-{model_version}",
        "expected_whatif_formats": whatif_formats,
        "model_version": model_version,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("--release-tag", required=True, help="e.g. v0.9.0")
    parser.add_argument(
        "--whatif-formats",
        default="",
        help="comma-separated formats /api/metadata must report, e.g. ODI,T20",
    )
    args = parser.parse_args(argv)
    formats = [f.strip() for f in args.whatif_formats.split(",") if f.strip()]
    descriptor = descriptor_for(args.zip_path, args.release_tag, formats)
    print(json.dumps(descriptor, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
