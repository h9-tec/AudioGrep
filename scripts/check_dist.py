"""Check the two distributions and run the installed wheel without model weights."""

import hashlib
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
NAME = f"audiogrep_studio-{VERSION}"


def check_docs(paths):
    """Check local Markdown links against files actually shipped in the source archive."""
    for name in sorted(p for p in paths if p.endswith(".md")):
        doc = ROOT / name
        content = re.sub(r"```.*?```", "", doc.read_text(), flags=re.DOTALL)
        for href in re.findall(r"\]\(([^\s)]+)\)", content):
            link = urlsplit(href)
            if link.scheme or link.netloc:
                continue
            dest = (doc.parent / unquote(link.path)).resolve() if link.path else doc
            assert dest.relative_to(ROOT).as_posix() in paths, (name, href)
            if link.fragment:
                headings = re.findall(r"^#+ (.+)$", dest.read_text(), re.MULTILINE)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert unquote(link.fragment) in anchors, (name, href)

    from audiogrep.api import create_app

    spec = create_app(engine=object()).openapi()
    actual = {(m.upper(), route) for route, methods in spec["paths"].items() for m in methods}
    api = (ROOT / "docs/api.md").read_text()
    documented = set(re.findall(r"`([A-Z]+) (/api/[^\s`]+)`", api))
    assert actual == documented, actual ^ documented


def check_artifacts():
    wheel = ROOT / "dist" / f"{NAME}-py3-none-any.whl"
    assets = {}
    for line in (ROOT / "assets.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        target = path[4:] if path.startswith("src/") else f"audiogrep/{path}"
        assets[target] = digest
    with ZipFile(wheel) as package:
        names = set(package.namelist())
        included = {n for n in names if n.endswith((".flac", ".npz"))}
        assert included == assets.keys(), included.symmetric_difference(assets)
        for name, digest in assets.items():
            assert hashlib.sha256(package.read(name)).hexdigest() == digest, name
        for file in ("LICENSE", "NOTICE"):
            assert package.read(f"{NAME}.dist-info/licenses/{file}") == (ROOT / file).read_bytes()
        assert "audiogrep/static/THIRD-PARTY-NOTICES.txt" in names
        assert not any(n.endswith((".sqlite", ".bin", ".safetensors", ".faiss")) for n in names)
    with tarfile.open(ROOT / "dist" / f"{NAME}.tar.gz") as sdist:
        paths = {n.partition("/")[2] for n in sdist.getnames()}
        required = {
            "web/dist/index.html",
            "README.md",
            "assets.sha256",
            "docs/api.md",
            "Dockerfile",
            ".dockerignore",
            "LICENSE",
            "NOTICE",
            "CONTRIBUTING.md",
            "SECURITY.md",
        }
        assert required <= paths, required - paths
        assert {p for p in paths if p.endswith((".npz", ".flac"))} == {
            line.split(maxsplit=1)[1] for line in (ROOT / "assets.sha256").read_text().splitlines()
        }
        blocked = ("benchmarks/results/", "benchmarks/data/", "web/node_modules/", ".venv")
        assert not any(p.startswith(blocked) for p in paths)
        check_docs(paths)
    return wheel


def smoke(wheel):
    # Dependencies are already installed by make setup. Force imports from
    # the wheel so the editable source checkout cannot mask missing files.
    with tempfile.TemporaryDirectory(prefix="audiogrep-wheel-") as tmp:
        target = Path(tmp) / "site"
        env = os.environ | {
            "PYTHONPATH": str(target),
            "AUDIOGREP_HOME": str(Path(tmp) / "library"),
            "HF_HUB_OFFLINE": "1",
            "AUDIOGREP_PRELOAD": "0",
        }

        def run(*command):
            subprocess.run(command, cwd=tmp, check=True, env=env)

        run(
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "--link-mode=copy",
            "--offline",
            "--target",
            str(target),
            "--no-deps",
            str(wheel),
        )
        run(sys.executable, target / "bin" / "audiogrep-studio", "--help")
        run(
            sys.executable,
            "-c",
            """
from pathlib import Path
import os

from fastapi.testclient import TestClient
import audiogrep
from audiogrep.api import create_app
from audiogrep.engine import examples_dir
from audiogrep.student import load

assert Path(audiogrep.__file__).resolve().is_relative_to(os.environ["PYTHONPATH"])
assert len(list(examples_dir().glob("*/*.flac"))) == 7
assert load().weight.shape == (1, 768, 64)
with TestClient(create_app(), base_url="http://127.0.0.1") as client:
    assert "<title>AudioGrep" in client.get("/").text
    assert client.get("/api/library").json()["files"] == []
    assert client.get("/api/examples/casa-branca").content.startswith(b"fLaC")
    assert client.post("/api/search/text", json={"query":"satellite"}).json()["results"] == []
    assert client.post("/api/search/text", json={"query":"!!"}).status_code == 400
""",
        )


if __name__ == "__main__":
    smoke(check_artifacts())
    print(
        "Verified source archive, documentation links, API routes, wheel, CLI and offline web app."
    )
