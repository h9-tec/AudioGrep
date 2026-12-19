"""Compare ungated and query-conditioned encoder passes on the same unindexed audio."""

import argparse
import json
from time import perf_counter

from audiogrep import direct, media
from audiogrep.cascade import Cascade
from audiogrep.cohere import CohereModel

from .corpus import ROOT
from .first_match import target
from .metrics import assignments


def measure(model, folder, probe, adaptive):
    start = perf_counter()
    query = media.query_samples(folder / "queries" / f"{probe['language']}_{probe['term']}.wav")
    if adaptive:
        scanner = Cascade(model, query)
        features = scanner.features
    else:
        scanner = model
        features = model.encode_fast([query])[0]
    first = None
    hits = []
    for path in sorted((folder / "media").glob("*.wav")):
        for _, results in direct.spoken(scanner, path, features, 0.59, lambda: False):
            hits.extend(dict(file=path.name, start=a, end=b, score=s) for a, b, s in results)
            if first is None and hits and assignments(probe["truth"], hits):
                first = round((perf_counter() - start) * 1000, 2)
    return dict(
        total_s=round(perf_counter() - start, 3),
        first_correct_ms=first,
        returned=len(hits),
        matched=len(assignments(probe["truth"], hits)),
        windows=getattr(scanner, "windows", None),
        verified=getattr(scanner, "verified", None),
        hits=hits,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["full", "calibration"], default="calibration")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "data" / args.profile
    labels = json.loads((folder / "labels.json").read_text())
    probe, _ = target(labels)
    model = CohereModel()
    if args.require_cuda and model.device != "cuda":
        parser.error("CUDA unavailable")
    model.preload()
    # Warm the 30-second inference shape, kernel compilation, and audio decoding.
    with media.decoded(sorted((folder / "media").glob("*.wav"))[0]) as chunks:
        model.encode_fast([next(chunks)[1]])
    results = dict(
        profile=args.profile,
        device=model.device,
        query=probe["term"],
        model=model.version,
        occurrences=len(probe["truth"]),
        verified=False,
        threshold=0.36,
    )
    for adaptive in (False, True):
        mode = "cascade" if adaptive else "full_depth"
        results[mode] = measure(model, folder, probe, adaptive)
        print(mode, results[mode], flush=True)
    out = ROOT / "results" / "release"
    out.mkdir(exist_ok=True, parents=True)
    (out / f"cascade-{args.profile}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
