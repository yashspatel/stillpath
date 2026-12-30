"""Estimate camera motion between consecutive frames.

Each motion is a similarity transform about the frame centre, stored as four numbers:

    (dx, dy, rotation, log scale)

Shifts are divided by half the frame diagonal. That makes every value independent of
resolution, and makes a change of 0.01 in any of them move a frame corner by a similar
distance, so later stages can treat the four alike.
"""
from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable

import cv2
import numpy as np

POINTS = 300
GRID = (4, 6)  # rows, columns: points are shared between cells
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.35
MAX_ROTATION = 0.5  # radians between two frames; more is a failed estimate
MAX_LOG_SCALE = 0.3
RANSAC_PIXELS = 1.0
# Rolling shutter or strong depth can bend the picture so much that few points agree to
# within a pixel. A rough motion is far better than none, so a looser fit is tried next.
LOOSE_PIXELS, LOOSE_INLIER_RATIO = 4.0, 0.5
CUT_CORRELATION = 0.6

_LK = dict(winSize=(15, 15), maxLevel=3,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))


@dataclass(frozen=True)
class MotionTrack:
    """`steps[t]` is the motion from frame t-1 to frame t; `steps[0]` is zero."""
    steps: np.ndarray
    cuts: tuple[int, ...]  # frames that start a new scene
    recovered: int  # frames that needed the ORB fallback
    missing: int  # frames whose motion was filled in from neighbours


def half_diagonal(width: int, height: int) -> float:
    return float(np.hypot(width, height)) / 2


def to_matrix(params: np.ndarray, width: int, height: int) -> np.ndarray:
    """Turn (dx, dy, rotation, log scale) into a 3x3 pixel transform."""
    dx, dy, angle, log_scale = params
    r = half_diagonal(width, height)
    cx, cy = (width - 1) / 2, (height - 1) / 2
    c, s = np.exp(log_scale) * np.cos(angle), np.exp(log_scale) * np.sin(angle)
    return np.array([[c, -s, cx + dx * r - c * cx + s * cy],
                     [s, c, cy + dy * r - s * cx - c * cy],
                     [0.0, 0.0, 1.0]])


def from_matrix(m: np.ndarray, width: int, height: int) -> np.ndarray:
    """Inverse of `to_matrix`."""
    r = half_diagonal(width, height)
    cx, cy = (width - 1) / 2, (height - 1) / 2
    x = m[0, 0] * cx + m[0, 1] * cy + m[0, 2] - cx
    y = m[1, 0] * cx + m[1, 1] * cy + m[1, 2] - cy
    return np.array([x / r, y / r, np.arctan2(m[1, 0], m[0, 0]),
                     np.log(np.hypot(m[0, 0], m[1, 0]))])


def detect(grey: np.ndarray) -> np.ndarray:
    """Shi-Tomasi corners, found per cell so one busy object cannot take them all."""
    h, w = grey.shape
    rows, cols = GRID
    per_cell = -(-POINTS // (rows * cols))
    found = []
    for i in range(rows):
        for j in range(cols):
            y0, y1 = h * i // rows, h * (i + 1) // rows
            x0, x1 = w * j // cols, w * (j + 1) // cols
            p = cv2.goodFeaturesToTrack(grey[y0:y1, x0:x1], per_cell, 0.02, 10)
            if p is not None:
                found.append(p.reshape(-1, 2) + np.float32([x0, y0]))
    return np.concatenate(found) if found else np.empty((0, 2), np.float32)


def _fit(p: np.ndarray, q: np.ndarray, shape: tuple[int, int],
         pixels: float = RANSAC_PIXELS, ratio: float = MIN_INLIER_RATIO) -> np.ndarray | None:
    """RANSAC similarity from p to q, or None if it is not believable."""
    if len(p) < MIN_INLIERS:
        return None
    m, inliers = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC,
                                             ransacReprojThreshold=pixels)
    if m is None or not np.isfinite(m).all():
        return None
    if inliers.sum() < max(MIN_INLIERS, ratio * len(p)):
        return None
    if np.hypot(m[0, 0], m[1, 0]) < 1e-6:
        return None
    params = from_matrix(m, shape[1], shape[0])
    if abs(params[2]) > MAX_ROTATION or abs(params[3]) > MAX_LOG_SCALE:
        return None
    return params


def _track(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, tuple | None]:
    """Lucas-Kanade there and back; points that do not return are dropped.

    Returns the motion and the point pairs behind it, moving objects included."""
    p = detect(a)
    if len(p) < MIN_INLIERS:
        return None, None
    q, ok1, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **_LK)
    r, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **_LK)
    good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(p - r).max(axis=1) < 0.5)
    if good.sum() < 0.2 * len(p):
        return None, None
    p, q = p[good], q[good]
    params = _fit(p, q, a.shape)
    if params is None:
        params = _fit(p, q, a.shape, LOOSE_PIXELS, LOOSE_INLIER_RATIO)
    return params, (p, q)


def _match(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """ORB matching: less precise, but copes with jumps too large for Lucas-Kanade."""
    orb = cv2.ORB_create(1000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    matches = [m for m in matches if m.distance < 50]
    if len(matches) < MIN_INLIERS:
        return None
    p = np.float32([ka[m.queryIdx].pt for m in matches])
    q = np.float32([kb[m.trainIdx].pt for m in matches])
    return _fit(p, q, a.shape)


def _looks_different(a: np.ndarray, b: np.ndarray) -> bool:
    ha, hb = (cv2.GaussianBlur(cv2.calcHist([x], [0], None, [64], [0, 256]), (1, 5), 0)
              for x in (a, b))
    return cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL) < CUT_CORRELATION


def estimate_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Return the motion from a to b and how it was found."""
    return _estimate(a, b)[:2]


def _estimate(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, str, tuple | None]:
    params, points = _track(a, b)
    if params is not None:
        return params, "tracked", points
    params = _match(a, b)
    if params is not None:
        return params, "recovered", None
    return None, "cut" if _looks_different(a, b) else "missing", None


def analyse(frames: Iterable[np.ndarray], workers: int | None = None,
            progress: Callable[[int], None] | None = None,
            matches: list | None = None) -> MotionTrack:
    """Estimate every step. Pairs are independent, so threads do not affect the result.

    If `matches` is a list, the tracked point pairs of each step are added to it (about
    5 kB per frame), or None for steps without any."""
    workers = workers or min(8, os.cpu_count() or 4)
    # OpenCV's own threads would compete with ours and halve the speed.
    opencv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        return _analyse(frames, workers, progress, matches)
    finally:
        cv2.setNumThreads(opencv_threads)


def _analyse(frames: Iterable[np.ndarray], workers: int,
             progress: Callable[[int], None] | None, matches: list | None) -> MotionTrack:
    results: list[tuple[np.ndarray | None, str]] = []
    pending: deque = deque()

    def collect(params, how, points) -> None:
        results.append((params, how))
        if matches is not None:
            matches.append(points)

    if matches is not None:
        matches.append(None)  # nothing leads to the first frame
    previous = None
    with ThreadPoolExecutor(workers) as pool:
        for frame in frames:
            if previous is not None:
                pending.append(pool.submit(_estimate, previous, frame))
            previous = frame
            if len(pending) > 2 * workers:  # keeps memory use constant
                collect(*pending.popleft().result())
            if progress:
                progress(1)
        for f in pending:
            collect(*f.result())

    n = len(results) + 1 if previous is not None else 0
    steps = np.zeros((n, 4))
    known = np.ones(n, bool)
    cuts = []
    for t, (params, how) in enumerate(results, 1):
        if params is not None:
            steps[t] = params
        elif how == "cut":
            cuts.append(t)
        else:
            known[t] = False
    # Fill gaps from neighbours in the same scene.
    for start, end in segments(n, cuts):
        good = np.flatnonzero(known[start + 1:end]) + start + 1
        gap = np.flatnonzero(~known[start:end]) + start
        if len(gap) and len(good):
            for k in range(4):
                steps[gap, k] = np.interp(gap, good, steps[good, k])
    return MotionTrack(steps, tuple(cuts), sum(h == "recovered" for _, h in results),
                       int((~known).sum()))


def segments(n: int, cuts: Iterable[int]) -> list[tuple[int, int]]:
    edges = [0, *cuts, n]
    return list(zip(edges, edges[1:]))
