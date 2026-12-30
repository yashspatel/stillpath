"""Run the two passes: measure the camera path, then render the corrected frames."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import hardware, local, media, metrics, motion, path
from .threads import WriteBehind, read_ahead
from .warp import Warper

FORMATS = (".mp4", ".mov", ".m4v", ".mkv", ".avi")

Progress = Callable[[str, int, "int | None"], None]  # stage, frames done, total if known


@dataclass(frozen=True)
class Mode:
    analysis_size: int  # shorter side of the frames used for tracking, in pixels
    hardware_encoder: bool
    preset: str  # for the software encoder
    local: bool = False  # also correct rolling shutter, perspective and parallax


MODES = {"fast": Mode(360, True, "veryfast"),
         "balanced": Mode(540, True, "faster"),
         "quality": Mode(540, False, "medium", True)}

MESH_MINIMUM = 0.1  # pixels; a mesh that moves nothing further than this is left out


@dataclass(frozen=True)
class Analysis:
    """What pass 1 found. It can be reused to try other settings on the same file."""
    info: media.VideoInfo
    decoder: tuple[str, ...]
    track: motion.MotionTrack
    timing: media.Timing
    matches: "list | None"  # only kept when Quality mode needs them
    analysis_size: int
    gpu: bool

    def suits(self, source: Path, settings: Mode, gpu: bool) -> bool:
        return (self.info.path == source and self.analysis_size == settings.analysis_size
                and self.gpu == gpu and (self.matches is not None or not settings.local))


@dataclass(frozen=True)
class Result:
    output: Path
    info: media.VideoInfo
    timing: media.Timing
    track: motion.MotionTrack
    plan: path.Plan
    local: "local.LocalMotion | None"  # only in Quality mode
    audio: str
    analysis_seconds: float
    render_seconds: float
    decoder: str
    warp: str
    encoder: str
    fallback: str | None  # why a hardware encoder was abandoned, if it was
    resources: dict
    analysis: Analysis

    @property
    def frames(self) -> int:
        return len(self.track.steps)


def analysis_size(info: media.VideoInfo, shorter_side: int = 540) -> tuple[int, int]:
    s = min(1.0, shorter_side / min(info.width, info.height))
    return round(info.width * s), round(info.height * s)


def stabilize(source: Path, output: Path, strength: float = 50, max_crop: float = path.DEFAULT_CROP,
              crf: int = 18, mode: str = "balanced", preset: str | None = None,
              overwrite: bool = False, gpu: bool = True,
              progress: Progress = lambda *_: None,
              analysis: Analysis | None = None) -> Result:
    """Stabilize one file. Giving `preset` or `gpu=False` selects the software encoder.

    `analysis` from an earlier Result skips pass 1 if it suits the new settings. An
    exception raised by `progress` cancels the run and leaves no output."""
    _check_output(source, output, overwrite)
    settings = MODES[mode]
    with metrics.ResourceMonitor() as monitor:
        start = time.perf_counter()
        if analysis is None or not analysis.suits(source, settings, gpu):
            info = media.probe(source)
            decoder = hardware.choose_decoder(info) if gpu else ()
            matches = [] if settings.local else None
            track, timing = _analyse(info, settings.analysis_size, decoder, progress, matches)
            analysis = Analysis(info, decoder, track, timing, matches,
                                settings.analysis_size, gpu)
        info, decoder, timing = analysis.info, analysis.decoder, analysis.timing
        track = analysis.track
        if timing.rate is None and output.suffix.lower() == ".avi":
            raise media.MediaError("AVI cannot store this video's variable frame rate; "
                                   "use an .mp4 or .mkv output")
        size = info.width, info.height
        found, mesh, border = None, None, 0.0
        if settings.local and strength > 0 and max_crop > 0:
            found = local.measure(track, analysis.matches,
                                  *analysis_size(info, settings.analysis_size))
            track = found.track
            mesh, border = local.corrections(found, timing.mean_fps, strength, *size)
            mesh *= motion.half_diagonal(*size)
            if np.abs(mesh).max(initial=0) < MESH_MINIMUM:
                mesh, border = None, 0.0
        plan = path.plan(track, timing.mean_fps, *size, strength, max_crop, border)
        middle = time.perf_counter()

        software = hardware.software_encoder(crf, preset or settings.preset)
        encoder = software
        if gpu and settings.hardware_encoder and not preset:
            encoder = hardware.choose_encoder(info.width, info.height, crf, settings.preset)
        warper = Warper(*size, gpu and mesh is None)
        job = (info, timing, plan, mesh, output, decoder, warper, progress)
        fallback = None
        try:
            audio = _render(*job, encoder)
        except media.EncodeError as e:
            if not encoder.hardware:
                raise
            fallback = f"{encoder.name} failed, so the software encoder was used. {e}"
            encoder = software  # a hardware encoder can fail part way; start again without it
            audio = _render(*job, encoder)
        end = time.perf_counter()
    return Result(output, info, timing, track, plan, found, audio, middle - start, end - middle,
                  "hardware" if decoder else "software", warper.name, encoder.name,
                  fallback, monitor.result(), analysis)


def _check_output(source: Path, output: Path, overwrite: bool) -> None:
    if output.suffix.lower() not in FORMATS:
        raise media.MediaError(f"Output must end in one of: {', '.join(FORMATS)}")
    if output.exists():
        if source.exists() and output.samefile(source):
            raise media.MediaError("The output would replace the input; choose another name")
        if not overwrite:
            raise media.MediaError(f"{output} already exists")
    if not output.parent.is_dir():
        raise media.MediaError(f"Folder not found: {output.parent}")


def _analyse(info: media.VideoInfo, shorter_side: int, decoder: tuple[str, ...],
             progress: Progress, matches: list | None) -> tuple[motion.MotionTrack, media.Timing]:
    done = 0

    def count(k: int) -> None:
        nonlocal done
        done += k
        progress("Analysing", done, info.frame_estimate)

    with media.FrameReader(info, "gray", analysis_size(info, shorter_side), decoder) as frames:
        track = motion.analyse(frames, progress=count, matches=matches)
        n = len(track.steps)
        if n == 0:
            raise media.MediaError("The video contains no frames")
        timing = frames.timing()
    if len(timing.seconds) != n:
        raise media.MediaError(f"Read {n} frames but {len(timing.seconds)} timestamps")
    return track, timing


def _render(info: media.VideoInfo, timing: media.Timing, plan: path.Plan,
            mesh: "np.ndarray | None", output: Path, decoder: tuple[str, ...], warper: Warper,
            progress: Progress, encoder: hardware.Encoder) -> str:
    """Decode, warp and encode at the same time. Returns what happened to the audio."""
    n = len(plan.corrections)
    # Render beside the destination and rename at the end, so a failed or cancelled run
    # never leaves a broken file under the final name.
    partial = output.with_name(f"{output.stem}.{os.getpid()}.partial{output.suffix}")
    try:
        with (media.FrameReader(info, "nv12", decoder=decoder) as reader,
              media.VideoWriter(info, timing, partial, encoder) as writer):
            done = 0
            with WriteBehind(writer.write) as write:
                for frame in read_ahead(reader):
                    if done == n:
                        done += 1
                        break
                    m = path.output_matrix(plan.corrections[done], plan.zoom,
                                           info.width, info.height)
                    write(*warper(frame, m, None if mesh is None else mesh[done]))
                    done += 1
                    progress("Rendering", done, n)
            if done != n:
                raise media.MediaError("The two passes read different numbers of frames")
            writer.finish()
        os.replace(partial, output)
        return writer.audio
    finally:
        partial.unlink(missing_ok=True)
