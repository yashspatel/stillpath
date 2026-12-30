"""Measure how steady a video is, what stabilizing cost, and what the run used.

Distances are in pixels of the full-size video. All of this is plain signal processing;
no trained quality model (such as VMAF) is involved.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Iterable, Iterator

import cv2
import numpy as np
import psutil
from scipy.signal import butter, sosfiltfilt

from . import media, motion, path

SHAKE_HZ = 0.7  # movement faster than this counts as shake


def high_pass(x: np.ndarray, fps: float, hz: float = SHAKE_HZ) -> np.ndarray:
    """The part of each column that changes faster than `hz`, without delay."""
    if len(x) < 8 or hz >= fps / 2:
        return np.zeros_like(x)
    sos = butter(2, hz, "highpass", fs=fps, output="sos")
    return sosfiltfilt(sos, x, axis=0, padlen=min(len(x) - 1, int(2 * fps / hz)))


def rms(x: np.ndarray) -> float:
    """Root mean square length of the rows."""
    return float(np.sqrt((x ** 2).sum(axis=1).mean())) if len(x) else 0.0


def path_metrics(track: motion.MotionTrack, fps: float, width: int, height: int) -> dict:
    """Steadiness of a camera path. Lower is steadier.

    shake_px:        size of movement faster than SHAKE_HZ
    acceleration_px: change of speed per frame
    jerk_px:         change of acceleration per frame
    """
    r = motion.half_diagonal(width, height)
    shake, acceleration, jerk = [], [], []
    for a, b in motion.segments(len(track.steps), track.cuts):
        steps = track.steps[a + 1:b] * r  # the first step of a scene is not a movement
        if len(steps) < 3:
            continue
        shake.append(high_pass(np.cumsum(steps, axis=0), fps))
        acceleration.append(np.diff(steps, axis=0))
        jerk.append(np.diff(steps, 2, axis=0))
    return {name: rms(np.concatenate(x)) if x else 0.0 for name, x in
            (("shake_px", shake), ("acceleration_px", acceleration), ("jerk_px", jerk))}


def local_shake(matches: list, cuts, fps: float, width: int, height: int) -> float:
    """Shake measured separately in a 4 x 3 grid, so wobble in one region counts too.

    `matches` are point pairs from motion.analyse on frames of the given size. The result
    is in pixels of those frames. Objects that move by themselves add to it.
    """
    n = len(matches)
    steps = np.full((n, 12, 2), np.nan)
    for t, m in enumerate(matches):
        if m is not None:
            p, q = m
            cell = (p[:, 0] * 4 // width + 4 * (p[:, 1] * 3 // height)).astype(int)
            for k in range(12):
                if (cell == k).sum() >= 4:
                    steps[t, k] = np.median((q - p)[cell == k], axis=0)
    rows = []
    for a, b in motion.segments(n, cuts):
        t = np.arange(b - a - 1)
        for k in range(12):
            s = steps[a + 1:b, k]
            ok = np.isfinite(s[:, 0])
            if len(s) >= 8 and ok.mean() > 0.6:
                s = np.stack([np.interp(t, t[ok], s[ok, i]) for i in (0, 1)], 1)
                rows.append(high_pass(np.cumsum(s, axis=0), fps))
    return rms(np.concatenate(rows)) if rows else 0.0


class FrameStats:
    """Collect picture measurements while frames stream past.

    itf_db:    mean PSNR between neighbouring frames; higher is steadier
    sharpness: mean variance of the Laplacian; compare only within one scene
    """

    def __init__(self) -> None:
        self._mse: list[float] = []
        self._sharp: list[float] = []

    def watch(self, frames: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        previous = None
        for f in frames:
            if previous is not None:
                self._mse.append(cv2.norm(previous, f, cv2.NORM_L2SQR) / f.size)
            self._sharp.append(float(cv2.Laplacian(f, cv2.CV_32F).var()))
            previous = f
            yield f

    def result(self) -> dict:
        mse = np.maximum(self._mse, 0.01)
        return {"itf_db": float(np.mean(10 * np.log10(255 ** 2 / mse))) if len(mse) else None,
                "sharpness": float(np.mean(self._sharp)) if self._sharp else None}


def measure_file(file, size: tuple[int, int]) -> tuple[dict, motion.MotionTrack]:
    info = media.probe(file)
    stats = FrameStats()
    with media.FrameReader(info, "gray", size) as reader:
        matches: list = []
        track = motion.analyse(stats.watch(reader), matches=matches)
        fps = reader.timing().mean_fps
    regional = local_shake(matches, track.cuts, fps, *size) * info.width / size[0]
    return {**path_metrics(track, fps, info.width, info.height),
            "regional_shake_px": regional, **stats.result()}, track


def report(result) -> dict:
    """Compare the source and output of a finished run by measuring both files again."""
    from .pipeline import analysis_size
    info = result.info
    size = analysis_size(info)
    before, _ = measure_file(info.path, size)
    after, seen = measure_file(result.output, size)

    # What the plan meant to leave, against what is really in the output file.
    planned = path.corrected_steps(result.track.steps, result.plan.corrections,
                                   info.width, info.height)
    planned[:, :2] *= result.plan.zoom
    skip = np.zeros(len(planned), bool)
    skip[[0, *result.track.cuts, *seen.cuts]] = True
    residual = (seen.steps - planned)[~skip] * motion.half_diagonal(info.width, info.height)

    total = result.analysis_seconds + result.render_seconds
    return {
        "video": {"width": info.width, "height": info.height, "frames": result.frames,
                  "fps": result.timing.mean_fps},
        "before": before, "after": after,
        "shake_removed_percent": (100 * (1 - after["shake_px"] / before["shake_px"])
                                  if before["shake_px"] else None),
        "residual_px_per_frame": rms(residual),
        "rolling_shutter_readout": result.local.readout if result.local else None,
        "crop_percent": result.plan.crop_percent,
        "sharpness_kept_percent": (100 * after["sharpness"] / before["sharpness"]
                                   if before["sharpness"] else None),
        "performance": {
            "seconds": total, "fps": result.frames / total,
            "analysis_seconds": result.analysis_seconds,
            "render_seconds": result.render_seconds, **result.resources,
            "decoder": result.decoder, "warp": result.warp, "encoder": result.encoder},
    }


class ResourceMonitor:
    """Sample CPU and memory use of this process and the FFmpeg programs it starts."""

    def __init__(self, interval: float = 0.2) -> None:
        self._interval = interval
        self._cpu: dict[tuple, float] = {}
        self._peak = 0
        self._stop = threading.Event()
        self._me = psutil.Process()

    def _sample(self) -> None:
        memory = 0
        try:
            processes = [self._me, *self._me.children(recursive=True)]
        except psutil.Error:
            return
        for p in processes:
            try:
                t = p.cpu_times()
                self._cpu[p.pid, p.create_time()] = t.user + t.system
                memory += p.memory_info().rss
            except psutil.Error:  # it ended while being read
                pass
        self._peak = max(self._peak, memory)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self) -> "ResourceMonitor":
        self._sample()
        self._first = sum(self._cpu.values())
        self._start = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()
        self._elapsed = time.perf_counter() - self._start

    def result(self) -> dict:
        used = sum(self._cpu.values()) - self._first
        return {"cpu_percent": 100 * used / self._elapsed / (os.cpu_count() or 1),
                "peak_ram_mb": self._peak / 2 ** 20}
