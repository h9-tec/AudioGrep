"""Re-score a spoken-only engine change and preserve the original evaluation."""

import json

from audiogrep.engine import Engine

from .corpus import ROOT
from .labels import make_probes
from .metrics import summarize


def recheck(engine, path):
    frozen = json.loads(path.read_text())
    folder = ROOT / "data" / frozen["profile"]
    labels = json.loads((folder / "labels.json").read_text())
    make_probes(folder, labels)
    records = frozen["records"]
    if frozen["model"] != engine.version.split(":", 1)[1]:
        raise ValueError("Use the same model revision as the frozen run.")
    changed = []
    for row, q in zip(records, labels, strict=True):
        if any(row[k] != q[k] for k in ("term", "language", "truth")):
            raise ValueError("The evaluation labels changed.")
        hits = engine.search_audio(q["path"], limit=20)
        current = [{k: h[k] for k in ("file", "start", "end", "score")} for h in hits]
        before = row["hits"]["spoken_hybrid"]
        if current != before:
            changed.append(dict(term=q["term"], before=before, after=current))
        row["hits"]["spoken_hybrid"] = current
        row["ms"].pop("spoken_hybrid")
    summary = summarize(records, frozen["duration_h"])["overall"]["spoken_hybrid"]
    return {"metrics": summary, "changes": changed}


if __name__ == "__main__":
    out = ROOT / "results/release"
    engine = Engine(out / "full-index")
    if len(engine.files()) != 60 or any(f["status"] != "ready" for f in engine.files()):
        raise ValueError("The frozen index must have all 60 recordings ready.")
    for profile in ("full-final", "confirmation"):
        result = recheck(engine, out / f"{profile}.json")
        (out / f"{profile}-boundaries.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        print(profile, result["metrics"], len(result["changes"]), flush=True)
