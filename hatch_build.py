"""Include only reviewed demo assets and the built local UI in release wheels."""

import hashlib
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        root = Path(self.root)
        dist = root / "web" / "dist"
        for asset in ("index.html", "mark.svg", "THIRD-PARTY-NOTICES.txt"):
            if not (dist / asset).is_file():
                raise RuntimeError("Run npm --prefix web run build before building the wheel.")
        include = build_data["force_include"]
        # Never recursively package an example folder from a working checkout.
        for line in (root / "assets.sha256").read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            asset = root / name
            if not asset.resolve().is_relative_to(root) or asset.is_symlink():
                raise RuntimeError(f"Unexpected asset path {name}")
            if hashlib.sha256(asset.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Unrecognized demo or projection data in {name}")
            if name.startswith("examples/"):
                include[str(asset)] = f"audiogrep/{name}"
        include[str(root / "examples" / "README.md")] = "audiogrep/examples/README.md"
        include[str(dist)] = "audiogrep/static"
