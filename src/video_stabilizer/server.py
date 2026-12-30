"""The web interface: a small server that only this computer can reach.

One video per browser tab. Uploads and results live in a temporary folder that is deleted
when the server stops. Only one job uses the processor at a time; others wait their turn.
"""
from __future__ import annotations

import json
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, media, metrics, motion, path, pipeline

WEB = Path(__file__).parent / "web"
CHART_POINTS = 1500
PREFIX, OWNER = "video-stabilizer-", "owner.json"  # temporary folders
# Typical rendering time divided by analysis time, for estimates before rendering starts.
_RENDER_SHARE = {"fast": 1.7, "balanced": 1.3, "quality": 2.0}


class Cancelled(Exception):
    pass


class Settings(BaseModel):
    strength: float = Field(50, ge=0, le=100)
    max_crop: float = Field(path.DEFAULT_CROP, ge=0, le=50)
    mode: Literal["fast", "balanced", "quality"] = "balanced"
    gpu: bool = True


class Video:
    """An uploaded file and the state of its latest job."""

    def __init__(self, folder: Path, name: str):
        self.id = secrets.token_urlsafe(16)
        self.folder = folder / self.id
        self.folder.mkdir()
        self.name = Path(name.replace("\\", "/")).name or "video.mp4"
        self.source = self.folder / f"source{Path(self.name).suffix.lower()[:6]}"
        self.info: media.VideoInfo | None = None
        self.result: pipeline.Result | None = None
        self.analysis: pipeline.Analysis | None = None
        self.measured: dict | None = None
        self.max_crop = 0.0  # the limit used for the result
        self.state = {"status": "idle"}
        self.run = 0
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.preview_lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    @property
    def output_name(self) -> str:
        suffix = Path(self.name).suffix.lower()
        return f"{Path(self.name).stem}_stabilized{self.output_suffix(suffix)}"

    @staticmethod
    def output_suffix(suffix: str) -> str:
        return suffix if suffix in pipeline.FORMATS else ".mp4"


class Jobs:
    def __init__(self) -> None:
        self._turn = threading.Lock()

    def start(self, video: Video, work) -> None:
        """Run `work(video)` in the background, after any other job."""
        video.cancel.clear()

        def body() -> None:
            while not self._turn.acquire(timeout=0.2):
                if video.cancel.is_set():
                    video.state = {"status": "cancelled"}
                    return
            try:
                work(video)
            except Cancelled:
                video.state = {"status": "cancelled"}
            except (media.MediaError, OSError) as e:
                video.state = {"status": "error", "message": str(e)}
            except Exception as e:  # a bug: show something and keep the server alive
                video.state = {"status": "error", "message": f"Unexpected error: {e!r}"}
                raise
            finally:
                self._turn.release()

        video.state = {"status": "waiting"}
        video.thread = threading.Thread(target=body, daemon=True)
        video.thread.start()


class _Progress:
    """Turn the engine's frame counts into a share done and the time left."""

    def __init__(self, video: Video, mode: str, reused: bool):
        self.video, self.share = video, _RENDER_SHARE[mode]
        self.reused, self.stage, self.start, self.spent = reused, "", 0.0, 0.0

    def __call__(self, stage: str, done: int, total: int | None) -> None:
        if self.video.cancel.is_set():
            raise Cancelled
        now = time.perf_counter()
        if stage != self.stage:
            if self.stage:
                self.spent = now - self.start
            self.stage, self.start = stage, now
        elapsed = now - self.start
        part = min(done / total, 1) if total else None
        overall = left = None
        if part:
            expected = elapsed / part
            if stage == "Analysing":
                overall = part / (1 + self.share)
                left = expected - elapsed + expected * self.share
            else:
                before = 0 if self.reused else 1 / (1 + self.share)
                overall = before + part * (1 - before)
                left = expected - elapsed
        self.video.state = {
            "status": "running", "stage": stage, "done": done, "total": total,
            "fps": done / elapsed if elapsed > 0.3 else None, "progress": overall,
            # The first moments say little about the speed.
            "seconds_left": left if elapsed > 1 else None}


def _stabilize(settings: Settings):
    def work(video: Video) -> None:
        mode = pipeline.MODES[settings.mode]
        reuse = (video.analysis is not None
                 and video.analysis.suits(video.source, mode, settings.gpu))
        video.run += 1
        output = video.folder / f"result{video.run}{Video.output_suffix(video.source.suffix)}"
        video.state = {"status": "running", "stage": "Starting", "progress": 0}
        progress = _Progress(video, settings.mode, reuse)
        result = pipeline.stabilize(video.source, output, settings.strength, settings.max_crop,
                                    mode=settings.mode, gpu=settings.gpu, progress=progress,
                                    analysis=video.analysis)
        old = video.result
        video.result, video.analysis, video.measured = result, result.analysis, None
        video.max_crop = settings.max_crop
        if old:
            _remove(old.output)
        video.state = {"status": "done"}
    return work


def _measure(video: Video) -> None:
    video.state = {"status": "measuring"}
    video.measured = metrics.report(video.result)
    video.state = {"status": "done"}


def _remove(file: Path) -> None:
    for f in (file, file.with_name(f"{file.stem}.preview.mp4")):
        try:
            f.unlink(missing_ok=True)
        except OSError:  # Windows: still being played; removed with the folder later
            pass


def _chart(r: pipeline.Result) -> dict:
    """Sideways and up-down camera position over time, in pixels, before and after."""
    scale = motion.half_diagonal(r.info.width, r.info.height)
    before = np.cumsum(r.track.steps[:, :2], axis=0) * scale
    after = before + r.plan.corrections[:, :2] * scale
    keep = slice(None, None, -(-len(before) // CHART_POINTS))
    seconds = r.timing.seconds - r.timing.seconds[0]
    return {"seconds": seconds[keep].round(3).tolist(),
            "x": [before[keep, 0].round(2).tolist(), after[keep, 0].round(2).tolist()],
            "y": [before[keep, 1].round(2).tolist(), after[keep, 1].round(2).tolist()]}


def _describe_result(video: Video) -> dict | None:
    r = video.result
    if r is None:
        return None
    total = r.analysis_seconds + r.render_seconds
    planned = path.corrected_steps(r.track.steps, r.plan.corrections, r.info.width, r.info.height)
    after = motion.MotionTrack(planned, r.track.cuts, 0, 0)
    size = r.timing.mean_fps, r.info.width, r.info.height
    shake = [metrics.path_metrics(x, *size)["shake_px"] for x in (r.track, after)]
    notes = []
    if (video.max_crop - r.plan.crop_percent < 0.5 and video.max_crop < 40
            and shake[1] > 0.15 * shake[0] and shake[1] > 1):
        notes.append("The crop limit is holding this video back. A higher limit would make "
                     "it steadier.")
    if r.fallback:
        notes.append("The graphics encoder failed, so the software encoder was used.")
    if r.info.high_bit_depth:
        notes.append("The source has more than 8 bits per colour (often HDR). "
                     "The result has 8, so it may look different.")
    if r.track.missing:
        notes.append(f"{r.track.missing} frames had too little detail to follow; "
                     "their motion was filled in from neighbouring frames.")
    return {
        "run": video.run, "name": video.output_name, "bytes": r.output.stat().st_size,
        "frames": r.frames, "seconds": total, "fps": r.frames / total,
        "speed": r.frames / total / r.timing.mean_fps,
        "analysis_seconds": r.analysis_seconds, "render_seconds": r.render_seconds,
        "crop": r.plan.crop_percent, "audio": r.audio,
        "cpu": r.resources["cpu_percent"], "ram_mb": r.resources["peak_ram_mb"],
        "decoder": r.decoder, "warp": r.warp, "encoder": r.encoder,
        "readout": r.local.readout if r.local else None,
        "shake": shake,
        "measured": video.measured, "notes": notes, "chart": _chart(r)}


def _preview(video: Video, file: Path) -> Path:
    """A copy that every browser can play, made once and only when asked for."""
    target = file.with_name(f"{file.stem}.preview.mp4")
    with video.preview_lock:
        if not target.exists():
            partial = target.with_suffix(".partial.mp4")
            p = subprocess.run(
                [media.ffmpeg_exe(), "-v", "error", "-nostdin", "-y", "-i", str(file),
                 "-map", "0:v:0", "-map", "0:a:0?", "-vf", "scale=-2:'min(720,trunc(ih/2)*2)'",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-movflags", "+faststart", str(partial)], capture_output=True)
            if p.returncode:
                partial.unlink(missing_ok=True)
                raise HTTPException(500, "Could not make a preview of this video")
            partial.replace(target)
    return target


def create_app(folder: Path) -> FastAPI:
    app = FastAPI(title="Video Stabilizer", version=__version__, docs_url=None, redoc_url=None,
                  openapi_url=None)
    videos: dict[str, Video] = {}
    jobs = Jobs()

    @app.middleware("http")
    async def only_this_page(request: Request, call_next):
        """Other websites open in the same browser must not be able to use this server."""
        host = urlsplit(f"//{request.headers.get('host', '')}").hostname
        if host not in ("127.0.0.1", "localhost", "::1"):
            return JSONResponse({"detail": "This server is only for this computer"}, 403)
        # Browsers do not let another site send this header without asking us first.
        if request.method not in ("GET", "HEAD") and "x-video-stabilizer" not in request.headers:
            return JSONResponse({"detail": "Request did not come from the interface"}, 403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    def find(id: str) -> Video:
        if id not in videos:
            raise HTTPException(404, "This video is no longer open. Please add it again.")
        return videos[id]

    def finished(id: str) -> Video:
        video = find(id)
        if video.result is None:
            raise HTTPException(404, "There is no result yet")
        return video

    @app.post("/api/videos")
    async def upload(request: Request, name: str):
        size = int(request.headers.get("content-length") or 0)
        # Room is needed for the upload, the result and previews.
        if size * 2.5 > shutil.disk_usage(folder).free:
            raise HTTPException(507, "There is not enough free disk space for this video")
        video = Video(folder, name)
        try:
            with open(video.source, "wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
            video.info = await run_in_threadpool(media.probe, video.source)
        except media.MediaError:
            shutil.rmtree(video.folder, ignore_errors=True)
            raise HTTPException(
                415, f"{video.name} could not be read as a video. MP4, MOV, MKV and AVI work best."
            ) from None
        except BaseException:  # including a closed browser tab
            shutil.rmtree(video.folder, ignore_errors=True)
            raise
        videos[video.id] = video
        i = video.info
        return {"id": video.id, "name": video.name, "width": i.width, "height": i.height,
                "fps": i.declared_fps, "duration": i.duration, "audio": i.has_audio}

    @app.delete("/api/videos/{id}")
    def remove(id: str):
        video = videos.pop(id, None)
        if video:
            video.cancel.set()
            if video.thread:
                video.thread.join(timeout=10)
            shutil.rmtree(video.folder, ignore_errors=True)
        return {}

    @app.get("/api/videos/{id}")
    def status(id: str):
        return find(id).state

    @app.post("/api/videos/{id}/stabilize", status_code=202)
    def start(id: str, settings: Settings):
        video = find(id)
        if video.busy:
            raise HTTPException(409, "This video is already being processed")
        jobs.start(video, _stabilize(settings))
        return {}

    @app.post("/api/videos/{id}/measure", status_code=202)
    def measure(id: str):
        video = finished(id)
        if video.busy:
            raise HTTPException(409, "This video is already being processed")
        jobs.start(video, _measure)
        return {}

    @app.post("/api/videos/{id}/cancel")
    def cancel(id: str):
        find(id).cancel.set()
        return {}

    @app.get("/api/videos/{id}/result")
    def result(id: str):
        return _describe_result(finished(id))

    @app.get("/api/videos/{id}/result/video")
    def result_video(id: str, download: bool = False):
        video = finished(id)
        return FileResponse(video.result.output,
                            filename=video.output_name if download else None)

    @app.get("/api/videos/{id}/{which}/preview")
    def preview(id: str, which: Literal["original", "result"]):
        video = finished(id) if which == "result" else find(id)
        file = video.result.output if which == "result" else video.source
        return FileResponse(_preview(video, file))

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


def _free_port(wanted: int) -> int:
    for port in (wanted, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("No free network port")


def _claim(folder: Path) -> None:
    """Note which process uses this folder, so a later start can tell if it was abandoned."""
    me = psutil.Process()
    (folder / OWNER).write_text(json.dumps([me.pid, me.create_time()]))


def _remove_abandoned(parent: Path) -> None:
    """Delete videos left behind by a server that was killed instead of stopped."""
    for note in parent.glob(f"{PREFIX}*/{OWNER}"):
        try:
            pid, started = json.loads(note.read_text())
            if abs(psutil.Process(pid).create_time() - started) < 1:
                continue  # still running
        except psutil.NoSuchProcess:
            pass
        except (OSError, ValueError, TypeError, psutil.Error):
            continue  # not certain, so leave it alone
        shutil.rmtree(note.parent, ignore_errors=True)


def serve(port: int = 8765, open_browser: bool = True) -> int:
    import uvicorn
    port = _free_port(port)
    url = f"http://127.0.0.1:{port}"
    _remove_abandoned(Path(tempfile.gettempdir()))
    with tempfile.TemporaryDirectory(prefix=PREFIX, ignore_cleanup_errors=True) as d:
        _claim(Path(d))
        print(f"Video Stabilizer is running at {url}\nPress Ctrl+C to stop.", flush=True)
        if open_browser:
            threading.Timer(0.8, webbrowser.open, [url]).start()
        uvicorn.run(create_app(Path(d)), host="127.0.0.1", port=port, log_level="warning")
    return 0
