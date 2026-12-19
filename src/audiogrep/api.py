"""Loopback-only API and bundled creator workspace."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import media, text
from .engine import Cancelled, Engine, examples_dir
from .live import Feed, LiveSearch


class ImportRequest(BaseModel):
    path: str | None = None
    folder_id: int | None = None


class Priority(BaseModel):
    file_id: int | None


class TextSearch(BaseModel):
    query: str = Field(min_length=1, max_length=256)
    broad: bool = False
    limit: int = Field(default=20, ge=1, le=100)
    folder_id: int | None = None
    file_id: int | None = None


class Export(BaseModel):
    file_id: int
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    format: Literal["mp3", "wav", "mp4"]


def pick_folder():
    if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise ValueError("No desktop available. Paste a local folder path instead.")
    try:
        result = subprocess.run(
            ["zenity", "--file-selection", "--directory", "--title=Add a media folder"],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Folder picker unavailable. Paste a folder path instead.") from exc
    if result.returncode and result.stderr:
        raise ValueError("Could not open folder picker. Paste a local folder path instead.")
    return result.stdout.rstrip("\n") or None


class Jobs:
    """One writer. Rescanning the same folder after cancellation resumes it."""

    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.current = None
        self.thread = None
        self.feed = None
        self.searches = {}

    def snapshot(self, job_id=None):
        with self.lock:
            if job_id is not None and (not self.current or self.current["id"] != job_id):
                raise KeyError("Unknown job.")
            return self.current | self.feed.snapshot() if self.current else None

    def check_idle(self):
        if self.current and self.current["status"] == "running":
            raise HTTPException(409, "An import is in progress. Wait or cancel it first.")

    def start(self, path):
        with self.lock:
            self.check_idle()
            root = self.engine.validate_root(path)
            self.cancel = threading.Event()
            folder_id = self.engine.register(root)
            self.feed = Feed(folder_id, self.cancel)
            self.current = dict(
                id=uuid.uuid4().hex,
                folder_id=folder_id,
                status="running",
                completed=0,
                total=0,
                current="Scanning…",
                error=None,
            )
            self.thread = threading.Thread(target=self.run, args=(root,), daemon=True)
            self.thread.start()
            return self.snapshot()

    def update(self, **kwargs):
        with self.lock:
            if "status" in kwargs:
                self.feed.close()
            self.current.update(kwargs)

    def subscribe(self, *, folder_id, file_id, limit, archive=False, **options):
        with self.lock:
            feed = self.feed
            if (
                not self.current
                or self.current["status"] != "running"
                or (folder_id is not None and folder_id != self.feed.folder_id)
            ):
                if not archive:
                    return None
                feed = Feed(folder_id, threading.Event())
                feed.scanned([])
                feed.close()
            self.searches = {k: v for k, v in self.searches.items() if not v.expired()}
            if len(self.searches) >= 8:
                raise HTTPException(429, "Too many active searches. Clear an older search first.")
            sid = uuid.uuid4().hex
            search = LiveSearch(self.engine, feed, limit, folder_id, file_id)
            self.searches[sid] = search
            search.start(**options)
            return {"live_id": sid, "results": []}

    def run(self, path):
        try:
            result = self.engine.index(
                path,
                progress=lambda name, n, total: self.update(current=name, completed=n, total=total),
                cancel=self.cancel,
                feed=self.feed,
            )
            errors = result["errors"]
            self.update(
                status="failed" if errors and not result["indexed"] else "done",
                current="",
                error=errors[0] if errors else None,
            )
        except Cancelled:
            self.update(status="cancelled", current="")
        except Exception as exc:
            self.update(status="failed", error=str(exc)[:500], current="")


def create_app(engine=None, static_dir=None):
    engine = engine if engine is not None else Engine()
    jobs = Jobs(engine)
    preview_lock = threading.Lock()

    @asynccontextmanager
    async def lifetime(_):
        yield
        jobs.cancel.set()
        for search in jobs.searches.values():
            search.stop.set()
        for search in jobs.searches.values():
            search.thread.join(5)
        if jobs.thread:
            jobs.thread.join(5)

    app = FastAPI(title="AudioGrep Studio", lifespan=lifetime, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Don't permit another website to operate a creator's local library.
        origin = request.headers.get("origin")
        host = request.headers.get("host", "")
        if (origin and origin not in {f"http://{host}", f"https://{host}"}) or (
            request.headers.get("sec-fetch-site", "") in {"cross-site", "same-site"}
        ):
            return JSONResponse({"detail": "Open the app directly on localhost."}, status_code=403)
        if (
            request.url.path == "/api/search/audio"
            and int(request.headers.get("content-length") or 0) > 17 * 1024 * 1024
        ):
            return JSONResponse({"detail": "Choose a smaller audio sample."}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(KeyError)
    async def missing(_request, exc):
        return JSONResponse({"detail": str(exc.args[0])}, 404)

    @app.exception_handler(ValueError)
    async def invalid(_request, exc):
        return JSONResponse({"detail": str(exc)}, 400)

    @app.exception_handler(OSError)
    async def io_error(_request, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    @app.get("/api/library")
    def library():
        folders = engine.folders()
        for folder in folders:
            if Path(folder["path"]) == examples_dir() / "Recordings":
                folder["demo"] = True
        files = engine.files()
        if jobs.feed:
            jobs.feed.decorate(files)
        return dict(
            files=files,
            folders=folders,
            job=jobs.snapshot(),
            model_ready=engine.model.available,
            cascade=os.getenv("AUDIOGREP_CASCADE") == "1",
            device=engine.model.device,
        )

    @app.get("/api/examples/casa-branca")
    def demo_query():
        path = examples_dir() / "Queries" / "Casa-Branca.flac"
        if not path.is_file() or path.resolve() != path:
            raise KeyError("Demo file unavailable.")
        return FileResponse(path, media_type="audio/flac")

    @app.post("/api/library/import", status_code=202)
    def add_folder(body: ImportRequest):
        if body.folder_id is not None:
            path = next((x["path"] for x in engine.folders() if x["id"] == body.folder_id), None)
            if not path:
                raise KeyError("Unknown folder.")
        else:
            path = body.path or pick_folder()
        if not path:
            return Response(status_code=204)
        return jobs.start(path)

    @app.delete("/api/library/{folder_id}", status_code=204)
    def remove(folder_id: int):
        with jobs.lock:
            jobs.check_idle()
            engine.remove(folder_id)
        return Response(status_code=204)

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        return jobs.snapshot(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        with jobs.lock:
            prev = jobs.snapshot(job_id)
            jobs.cancel.set()
            return prev

    @app.post("/api/jobs/{job_id}/priority")
    def priority(job_id: str, body: Priority):
        with jobs.lock:
            current = jobs.snapshot(job_id)
            if current["status"] == "running":
                jobs.feed.set_priority(body.file_id)
            return jobs.snapshot(job_id)

    @app.get("/api/search/live/{sid}")
    def poll_search(sid: str):
        with jobs.lock:
            search = jobs.searches.get(sid)
            if not search or search.expired():
                raise KeyError("Search expired. Submit the phrase again.")
            return search.snapshot()

    @app.delete("/api/search/live/{sid}", status_code=204)
    def release_search(sid: str):
        with jobs.lock:
            search = jobs.searches.pop(sid, None)
            if search:
                search.stop.set()

    @app.post("/api/search/text")
    def search(body: TextSearch):
        if not text.normalize(body.query) or len(text.normalize(body.query)) > 256:
            raise ValueError("Enter a word or phrase of up to 256 characters.")
        options = dict(
            **body.model_dump(exclude={"broad"}),
            fuzzy=body.broad,
            ctc=os.getenv("AUDIOGREP_CTC") == "1",
        )
        return jobs.subscribe(**options) or {"results": engine.search_text(**options)}

    @app.post("/api/search/audio")
    def search_audio(
        audio: UploadFile,
        folder_id: int | None = Form(None),
        file_id: int | None = Form(None),
        limit: int = Form(20, ge=1, le=100),
        broad: bool = Form(False),
        cascade: bool | None = Form(None),
    ):
        if audio.size and audio.size > 16 * 1024 * 1024:
            raise HTTPException(413, "Audio examples must be less than 16 MB.")
        with tempfile.TemporaryDirectory() as temp:
            suffix = Path(audio.filename or "").suffix.lower()
            path = Path(temp) / ("example" + (suffix if suffix in {".wav", ".flac"} else ""))
            with path.open("wb") as f:
                shutil.copyfileobj(audio.file, f)
            job = jobs.snapshot()
            archive = False
            if file_id is None:
                with engine.db() as db:
                    count, seconds = db.execute(
                        """SELECT count(*),coalesce(sum(duration),0) FROM files WHERE status='ready'
                           AND (? IS NULL OR folder_id=?)""",
                        (folder_id, folder_id),
                    ).fetchone()
                archive = (count > 256 or seconds > 36000) and (
                    engine.retrieval.index is None or count != len(engine.retrieval.signatures)
                )
            if archive or job and job["status"] == "running":
                result = jobs.subscribe(
                    archive=archive,
                    folder_id=folder_id,
                    file_id=file_id,
                    limit=limit,
                    cascade=cascade,
                    samples=media.query_samples(path),
                    min_score=0.43 if broad else 0.59,
                )
                if result:
                    return result
            return {
                "results": engine.search_audio(
                    path,
                    limit,
                    folder_id=folder_id,
                    file_id=file_id,
                    min_score=0.43 if broad else 0.59,
                )
            }

    def preview_cache(row):
        folder = engine.data / "preview" / str(row["id"])
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @app.get("/api/media/{file_id}")
    def stream(file_id: int):
        row = engine.get_file(file_id)
        ext = ".mp4" if row["video"] else ".mp3"
        with preview_lock:
            path = media.playback(
                Path(row["path"]), preview_cache(row) / ("proxy" + ext), row["duration"]
            )
        return FileResponse(path, headers={"Content-Disposition": "inline"})

    @app.get("/api/waveform/{file_id}")
    def peaks(file_id: int):
        import json

        row = engine.get_file(file_id)
        with preview_lock:
            cached = preview_cache(row) / "peaks.json"
            if not cached.exists():
                data = media.waveform(Path(row["path"]), row["duration"])
                tmp = cached.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(peaks=data, duration=row["duration"])))
                tmp.replace(cached)
        return FileResponse(cached, media_type="application/json")

    @app.post("/api/clips/export")
    def export(body: Export):
        row = engine.get_file(body.file_id)
        if body.start >= body.end or body.end > row["duration"] + 0.001:
            raise ValueError("Select a region inside the recording.")
        if body.format == "mp4" and not row["video"]:
            raise ValueError("Choose an audio format for an audio recording.")
        source = Path(row["path"])
        temp = Path(tempfile.mkdtemp(prefix="audiogrep-clip-"))
        filename = (
            f"{source.stem}-{round(body.start * 1000)}-{round(body.end * 1000)}.{body.format}"
        )
        try:
            path = temp / ("clip." + body.format)
            media.render(source, path, body.start, body.end, body.format)
            return FileResponse(
                path,
                filename=filename,
                media_type=media.MIME[body.format],
                background=BackgroundTask(shutil.rmtree, temp, ignore_errors=True),
            )
        except Exception:
            shutil.rmtree(temp, ignore_errors=True)
            raise

    if static_dir is None:
        bundled = Path(__file__).with_name("static")
        static_dir = (
            bundled if bundled.exists() else Path(__file__).resolve().parents[2] / "web" / "dist"
        )
    if Path(static_dir).is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="workspace")
    else:

        @app.get("/")
        def not_built():
            return Response(
                "Build the workspace first with npm --prefix web run build.",
                media_type="text/plain",
                status_code=503,
            )

    return app
