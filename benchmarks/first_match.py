"""Measure import-to-first-hit latency for one fixed FLEURS query over the live API.

The default stops after a correct result or three completed recordings. --complete
continues through the entire archive. Each invocation creates an empty library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import soundfile as sf
from fastapi.testclient import TestClient

from audiogrep.api import create_app
from audiogrep.engine import Engine

from .corpus import ROOT
from .metrics import assignments

POLL_S = 0.05
CRITERION = "Earliest Arabic reference ordered by recording basename, start time, then term"


def target(labels):
    """Choose using the reference alone, independent of engine output."""
    pairs = ((q, t) for q in labels if q["language"] == "ar_eg" for t in q["truth"])
    return min(pairs, key=lambda p: (p[1]["file"], p[1]["start"], p[0]["term"]))


def response(request):
    request.raise_for_status()
    return request.json()


def cleanup(client, job_url, live_url):
    try:
        if live_url:
            deleted = client.delete(live_url)
            if deleted.status_code != 404:
                deleted.raise_for_status()
    finally:
        # Wait for the background writer before deleting its temporary library.
        job = response(client.get(job_url))
        if job["status"] == "running":
            client.post(job_url + "/cancel").raise_for_status()
            deadline = time.monotonic() + 120
            while response(client.get(job_url))["status"] == "running":
                if time.monotonic() >= deadline:
                    raise TimeoutError("The background import did not acknowledge cancellation")
                time.sleep(POLL_S)


def measure(client, folder, query, mode, complete, timeout, scan_all=False):
    term = query["term"]
    audio = None
    if mode == "audio":
        audio = (folder / "queries" / f"{query['language']}_{term}.wav").read_bytes()
    media = str((folder / "media").resolve(strict=True))
    summary = {
        "first_result_s": None,
        "first_result": None,
        "first_correct_s": None,
        "first_correct": None,
        "full_import_s": None,
    }
    started = time.perf_counter()
    job = response(client.post("/api/library/import", json={"path": media}))
    job_url = f"/api/jobs/{job['id']}"
    live_url = None
    try:
        if not job.get("folder_id"):
            raise RuntimeError("Import did not return the folder ID required for live search")
        scope = {"folder_id": job["folder_id"]}
        summary["search_submitted_s"] = round(time.perf_counter() - started, 4)
        if mode == "text":
            req = client.post("/api/search/text", json={**scope, "query": term})
        else:
            req = client.post(
                "/api/search/audio",
                data={"folder_id": str(job["folder_id"])},
                files={"audio": ("probe.wav", audio, "audio/wav")},
            )
        page = response(req)
        if page.get("live_id"):
            live_url = f"/api/search/live/{page['live_id']}"
        summary["live"] = bool(live_url)
        while True:
            elapsed = round(time.perf_counter() - started, 4)
            hits = page["results"]
            if hits and summary["first_result_s"] is None:
                summary.update(first_result_s=elapsed, first_result=hits[0])
            if summary["first_correct_s"] is None:
                matched = assignments(query["truth"], hits)
                if matched:
                    rank = min(matched.values())
                    summary.update(first_correct_s=elapsed, first_correct=hits[rank])
            job = response(client.get(job_url))
            if job.get("error") or page.get("error"):
                raise RuntimeError(job.get("error") or page["error"])
            if job["status"] == "done" and summary["full_import_s"] is None:
                summary["full_import_s"] = round(time.perf_counter() - started, 4)
            done = not live_url or page.get("done", False)
            if job["status"] in {"failed", "cancelled"}:
                raise RuntimeError(f"Unexpected import status: {job['status']}")
            if done and job["status"] == "done":
                reason = "complete"
            elif scan_all and done:
                reason = "scan_complete"
            elif scan_all and elapsed < timeout:
                time.sleep(POLL_S)
                page = response(client.get(live_url))
                continue
            elif not complete and summary["first_correct_s"] is not None:
                reason = "correct_hit"
            elif not complete and job["completed"] >= 3:
                reason = "three_recording_limit"
            elif not complete and done:
                reason = "search_finished"
            elif elapsed >= timeout:
                reason = "timeout"
            else:
                time.sleep(POLL_S)
                if not done:
                    page = response(client.get(live_url))
                continue
            summary.update(stop_reason=reason, files_completed=job["completed"], stopped_s=elapsed)
            summary["scanned_files"] = page.get("scanned_files")
            summary["returned_hits"] = len(hits)
            summary["correct_hits"] = len(assignments(query["truth"], hits))
            summary["labeled_occurrences"] = len(query["truth"])
            if scan_all and done and mode == "audio":
                again = time.perf_counter()
                repeat = response(
                    client.post(
                        "/api/search/audio",
                        data={"folder_id": str(job["folder_id"])},
                        files={"audio": ("probe.wav", audio, "audio/wav")},
                    )
                )
                repeat_live = repeat.get("live_id")
                if repeat_live:
                    try:
                        while not repeat.get("done"):
                            if time.perf_counter() - again > timeout:
                                raise TimeoutError("Repeat search deadline exceeded")
                            time.sleep(POLL_S)
                            repeat = response(client.get(f"/api/search/live/{repeat_live}"))
                            if repeat.get("error"):
                                raise RuntimeError(repeat["error"])
                    finally:
                        client.delete(f"/api/search/live/{repeat_live}")
                summary["repeat_s"] = round(time.perf_counter() - again, 4)
                summary["repeat_correct_hits"] = len(assignments(query["truth"], repeat["results"]))
                summary["repeat_hits"] = len(repeat["results"])
            return summary
    finally:
        cleanup(client, job_url, live_url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["text", "audio"], default="text")
    parser.add_argument("--complete", action="store_true", help="Wait for the full 10-hour import")
    parser.add_argument(
        "--scan-all", action="store_true", help="Wait for the live search to complete"
    )
    parser.add_argument(
        "--preload", action="store_true", help="Load local GPU weights before timing"
    )
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--timeout", type=float, help="Wall seconds, excluding cleanup")
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="Output directory")
    args = parser.parse_args()
    folder = (args.root / "full").resolve()
    labels = (folder / "labels.json").read_bytes()
    query, earliest = target(json.loads(labels))
    tracks = sorted((folder / "media").glob("*.wav"))
    if not tracks or earliest["file"] not in {p.name for p in tracks[:3]}:
        parser.error("Prepare the FLEURS full profile and labels first")
    duration = sum(sf.info(path).duration for path in tracks)
    timeout = args.timeout or (21600 if args.complete else 900)
    with tempfile.TemporaryDirectory(prefix="audiogrep-first-match-") as temp:
        engine = Engine(data_dir=Path(temp))
        if args.require_cuda and engine.model.device != "cuda":
            parser.error("CUDA is required by --require-cuda")
        if args.preload:
            engine.model.preload()
        with TestClient(create_app(engine), base_url="http://127.0.0.1") as client:
            timings = measure(
                client, folder, query, args.mode, args.complete, timeout, args.scan_all
            )
        report = {
            "mode": args.mode,
            "model": engine.model.version,
            "device": engine.model.device,
            "cold_library": True,
            "preload_requested": args.preload,
            "clock_origin": "Immediately before POST /api/library/import in TestClient",
            "poll_s": POLL_S,
            "audio_s": duration,
            "recordings": len(tracks),
            "requested_complete": args.complete,
            "query": query["term"],
            "selection": CRITERION,
            "first_reference": earliest,
            "manually_verified": all(s["verified"] for s in [query["probe"], *query["truth"]]),
            "correctness": "Same file and temporal IoU >= 0.30 with any labeled occurrence",
            "labels_sha256": hashlib.sha256(labels).hexdigest(),
            **timings,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "-complete" if args.complete else ""
    if args.scan_all:
        suffix += "-scan"
    if args.preload:
        suffix += "-preload"
    path = args.out / f"first-match-{args.mode}{suffix}.json"
    content = json.dumps(report, ensure_ascii=False, indent=2)
    path.write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
