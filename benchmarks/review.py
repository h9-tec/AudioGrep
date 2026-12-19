"""Create an offline human review sheet adjacent to an existing label file."""

import argparse
import json
from pathlib import Path

from .corpus import PROFILES, ROOT


def render(folder: Path) -> Path:
    labels = json.loads((folder / "labels.json").read_text())
    data = json.dumps(labels, ensure_ascii=False).replace("<", r"\u003c")
    html = Path(__file__).with_name("review.html").read_text().replace("__LABELS__", data)
    path = folder / "review.html"
    path.write_text(html)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=[*PROFILES, "supplemental"], default="smoke")
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    print(render(args.root / args.profile))
