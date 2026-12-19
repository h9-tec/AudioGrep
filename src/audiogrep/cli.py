"""AudioGrep command line and local app entrypoint."""

import argparse
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path

from .engine import Engine, examples_dir

DEFAULT_PORT = 8766


def _preload(engine):
    try:
        engine.model.preload()
        if not engine.retrieval.index and not engine._writing.locked():
            engine.prepare_lookup()
    except Exception as exc:
        print(f"Model preload skipped: {exc}", file=sys.stderr)


def _print_hit(hit):
    ms = round(hit["start"] * 1000)
    stamp = f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"
    print(f"{hit['file']}\t{stamp}\t{hit['score']:.3f}\t{hit['text']}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        prog="audiogrep-studio", description="Search recordings on this computer."
    )
    parser.add_argument("--data-dir", type=Path, help="Index location (defaults to AUDIOGREP_HOME)")
    actions = parser.add_subparsers(dest="action")
    serve = actions.add_parser("serve", help="Open the local browser workspace")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--no-browser", action="store_true")
    serve.add_argument("--demo", action="store_true", help="Index the four public examples first")
    index = actions.add_parser("index", help="Import or rescan a folder")
    index.add_argument("folder", type=Path)
    search = actions.add_parser(
        "search", help="Find a phrase by text or a 0.3–8 second audio example"
    )
    search.add_argument("query", nargs="?")
    search.add_argument("--audio", type=Path)
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--json", action="store_true")
    search.add_argument(
        "--ctc", action="store_true", help="Enable experimental CTC matching (text only)"
    )
    search.add_argument("--broad", action="store_true", help="Include weaker spoken matches")
    search.add_argument("--fuzzy", action="store_true", help="Include similar spellings")
    search.add_argument("--acoustic-only", action="store_true", help="Skip decoding the example")
    scan = actions.add_parser("scan", help="Search a file or folder now, without building an index")
    scan.add_argument("path", type=Path)
    scan.add_argument("query", nargs="?")
    scan.add_argument("--audio", type=Path, help="Scan directly for this pronunciation")
    scan.add_argument(
        "--limit", type=int, default=20, help="Stop after this many hits in scan order"
    )
    scan.add_argument("--json", action="store_true", help="Print one JSON object per match")
    scan.add_argument(
        "--captions-only", action="store_true", help="Search only local SRT and VTT captions"
    )
    scan.add_argument(
        "--cascade", action="store_true", help="Experimental layer-8 gate for spoken scans"
    )
    actions.add_parser("list", help="Inspect the library as JSON")
    args = parser.parse_args()
    if args.action == "scan":
        from .scan import scan_media

        if (
            bool(args.audio) == bool(args.query)
            or args.limit < 1
            or (args.audio and args.captions_only)
        ):
            parser.error(
                "Choose a phrase or --audio CLIP. Use a positive --limit and captions only for text."
            )
        try:
            if args.cascade and not args.audio:
                parser.error("--cascade requires an audio example.")
            hits = scan_media(args.path, args.query, args.audio, args.captions_only, args.cascade)
            found = 0
            for hit in hits:
                if args.json:
                    print(json.dumps(hit, ensure_ascii=False), flush=True)
                else:
                    _print_hit(hit)
                found += 1
                if found >= args.limit:
                    hits.close()
                    break
            if not found and not args.json:
                print("No matches.")
            return 0 if found else 1
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    engine = Engine(args.data_dir)
    if args.action in (None, "serve"):
        import uvicorn

        from .api import create_app

        port = getattr(args, "port", DEFAULT_PORT)
        if os.getenv("AUDIOGREP_PRELOAD", "1") != "0":
            threading.Thread(target=_preload, args=(engine,), daemon=True).start()
        if getattr(args, "demo", False):
            try:
                result = engine.index(examples_dir() / "Recordings")
            except (ValueError, OSError) as exc:
                parser.error(str(exc))
            if result["errors"]:
                parser.error(result["errors"][0])
        if not getattr(args, "no_browser", False):
            timer = threading.Timer(1, webbrowser.open, args=[f"http://127.0.0.1:{port}/"])
            timer.daemon = True
            timer.start()
        uvicorn.run(create_app(engine), host="127.0.0.1", port=port)
        return
    if args.action == "list":
        print(json.dumps(engine.files(), ensure_ascii=False, indent=2))
        return
    try:
        if args.action == "index":
            result = engine.index(
                args.folder,
                progress=lambda p, n, t: print(f"[{n}/{t}] {p}", file=sys.stderr, flush=True),
            )
            print(json.dumps(result, ensure_ascii=False))
            return 1 if result["errors"] else 0
        if bool(args.audio) == bool(args.query) or not 1 <= args.limit <= 1000:
            parser.error("Supply either QUERY or --audio CLIP, with a limit between 1 and 1000.")
        if args.audio:
            results = engine.search_audio(
                args.audio,
                args.limit,
                min_score=0.43 if args.broad else 0.59,
                hybrid=not args.acoustic_only,
            )
        else:
            results = engine.search_text(args.query, args.limit, ctc=args.ctc, fuzzy=args.fuzzy)
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
        elif not results:
            print("No matches.")
        else:
            for hit in results:
                _print_hit(hit)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
