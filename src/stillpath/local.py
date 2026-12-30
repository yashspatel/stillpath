"""Corrections that differ across the picture: rolling shutter, perspective and parallax.

The main path (path.py) moves each frame as a whole. What that cannot explain is measured
here from the tracked points and described by a small mesh of displacements:

1. Rolling shutter. Rows are exposed one after another, so a point at relative height
   s in [-1/2, 1/2] is displaced by  readout * s * velocity(t).  Between two frames that
   leaves  readout * s * (velocity(t) - velocity(t-1)),  which grows with acceleration.
   Parallax grows with velocity instead, so the two can be told apart. One readout is fitted
   to the whole clip and used only if the evidence is strong.
2. Perspective. When a homography fits a frame pair clearly better than the similarity, the
   difference between the two is added to the mesh.
3. Parallax. What remains is averaged around each mesh vertex, ignoring outliers.

Parts 2 and 3 are summed over time into one path per vertex. Only its fast changes are
removed, with the same smoother as the main path, so natural slow parallax is untouched.
Coordinates are measured from the frame centre in half-diagonals, as in motion.py.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from .motion import MotionTrack, half_diagonal, segments
from .path import _penalties, _solve

ROWS, COLUMNS = 9, 16  # mesh cells
REACH = 0.16  # radius of influence of a tracked point
FAR = 0.010  # points off the main motion by more than this move by themselves
MESH_FAR = 0.006  # the same, after perspective; tighter, so the mesh ignores passers-by
LIMIT = 0.015  # largest displacement allowed at the border (about 16 px at 1080p)
TRUST = 3.0  # points needed near a vertex before its measurement counts fully
HOMOGRAPHY_GAIN = 0.7  # a homography must lower the error to this share
READOUT_RANGE = (0.1, 1.05)
READOUT_EVIDENCE = 8.0  # standard errors


@dataclass(frozen=True)
class LocalMotion:
    track: MotionTrack  # main motion, re-measured without rolling shutter
    mesh_steps: np.ndarray  # (frames, rows+1, columns+1, 2): motion the main path misses
    readout: float  # 0 if no rolling shutter was found
    axis: int  # 1: rows are read top to bottom; 0: columns (phone held upright)
    homographies: int  # frame pairs that used one


def vertices(width: int, height: int) -> np.ndarray:
    r = half_diagonal(width, height)
    x, y = np.meshgrid(np.linspace(0, width - 1, COLUMNS + 1), np.linspace(0, height - 1, ROWS + 1))
    return np.stack([x - (width - 1) / 2, y - (height - 1) / 2], -1) / r


def _field(step: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Displacement at x for a small motion (dx, dy, rotation, log scale)."""
    dx, dy, a, s = step
    return np.stack([dx - a * x[..., 1] + s * x[..., 0], dy + a * x[..., 0] + s * x[..., 1]], -1)


def _move(step: np.ndarray, x: np.ndarray) -> np.ndarray:
    dx, dy, a, s = step
    c, n = np.exp(s) * np.cos(a), np.exp(s) * np.sin(a)
    return np.stack([c * x[..., 0] - n * x[..., 1] + dx, n * x[..., 0] + c * x[..., 1] + dy], -1)


def _fit_similarity(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Least-squares similarity, in closed form with complex numbers."""
    a, b = p[:, 0] + 1j * p[:, 1], q[:, 0] + 1j * q[:, 1]
    ma, mb = a.mean(), b.mean()
    k = np.vdot(a - ma, b - mb) / max(np.vdot(a - ma, a - ma).real, 1e-12)
    shift = mb - k * ma
    return np.array([shift.real, shift.imag, np.angle(k), np.log(max(abs(k), 1e-6))])


def _velocities(steps: np.ndarray, cuts) -> np.ndarray:
    """Motion per frame at the moment of each frame: the slope of a spline through the path.

    Averaging the two neighbouring steps would be simpler, but at 8 Hz and 30 fps it finds
    only 60% of the real velocity, and the shutter readout would come out too large.
    """
    v = np.zeros_like(steps)
    for a, b in segments(len(steps), cuts):
        if b - a > 1:
            c = np.cumsum(steps[a:b], axis=0)  # its starting value does not matter
            v[a:b] = CubicSpline(np.arange(b - a), c, axis=0)(np.arange(b - a), 1)
    return v


class _Points:
    """Tracked point pairs of one step, in normalised coordinates."""

    def __init__(self, p, q, width, height):
        r = half_diagonal(width, height)
        centre = np.array([(width - 1) / 2, (height - 1) / 2])
        self.p, self.q = (p - centre) / r, (q - centre) / r


def _undo_readout(points, t, readout, axis, extent, v):
    p = points.p - readout * points.p[:, axis:axis + 1] / extent * _field(v[t - 1], points.p)
    q = points.q - readout * points.q[:, axis:axis + 1] / extent * _field(v[t], points.q)
    return p, q


def _measure_readout(pairs, steps, v, readout, axis, extent, near):
    """Least-squares change of readout, and how many standard errors it is from zero."""
    num, den = [], []
    for t, points in pairs.items():
        p, q = _undo_readout(points, t, readout, axis, extent, v)
        r = q - _move(steps[t], p)
        ok = np.hypot(*r.T) < near
        if ok.sum() < 20:
            continue
        x, r = p[ok], r[ok].ravel()
        g = (x[:, axis:axis + 1] / extent * _field(v[t] - v[t - 1], x)).ravel()
        one, zero = np.ones(len(x)), np.zeros(len(x))
        basis = np.stack([np.stack([one, zero], 1).ravel(), np.stack([zero, one], 1).ravel(),
                          np.stack([-x[:, 1], x[:, 0]], 1).ravel(), x.ravel(), (x * x[:, :1]).ravel(), (x * x[:, 1:]).ravel()], 1)
        # What a similarity or perspective could explain says nothing about the shutter.
        Q, _ = np.linalg.qr(basis)
        g, r = g - Q @ (Q.T @ g), r - Q @ (Q.T @ r)
        num.append(g @ r)
        den.append(g @ g)
    num, den = np.array(num), np.array(den)
    if len(num) < 15 or den.sum() < 1e-12:
        return 0.0, 0.0
    change = num.sum() / den.sum()
    error = np.sqrt(((num - change * den) ** 2).sum()) / den.sum()
    return change, abs(change) / max(error, 1e-9)


def _refit(pairs, steps, v, readout, axis, extent, near):
    out = steps.copy()
    for t, points in pairs.items():
        p, q = _undo_readout(points, t, readout, axis, extent, v)
        ok = np.hypot(*(q - _move(steps[t], p)).T) < near
        if ok.sum() >= 20:
            out[t] = _fit_similarity(p[ok], q[ok])
    return out


def _find_readout(pairs, track, width, height, near):
    r = half_diagonal(width, height)
    best = (0.0, 1, track.steps)
    best_evidence = READOUT_EVIDENCE
    for axis, extent in ((1, height / r), (0, width / r)):
        steps, readout, evidence = track.steps, 0.0, 0.0
        for i in range(4):
            v = _velocities(steps, track.cuts)
            change, e = _measure_readout(pairs, steps, v, readout, axis, extent, near)
            evidence = evidence if i else e
            readout = float(np.clip(readout + change, -1.2, 1.2))
            steps = _refit(pairs, steps, v, readout, axis, extent, near)
        if evidence > best_evidence and READOUT_RANGE[0] <= abs(readout) <= READOUT_RANGE[1]:
            best, best_evidence = (readout, axis, steps), evidence
    return best


def _homography(p, q, step, pixel):
    """A homography, if it explains the points clearly better than the similarity."""
    if len(p) < 40:
        return None
    H, _ = cv2.findHomography(p, q, cv2.RANSAC, pixel)
    if H is None or not np.isfinite(H).all():
        return None

    def apply(x):
        w = x @ H[2, :2] + H[2, 2]
        return (x @ H[:2, :2].T + H[:2, 2]) / w[..., None]

    def cost(e):  # squared error that outliers cannot dominate
        return np.minimum((e ** 2).sum(1), (3 * pixel) ** 2).mean()
    if cost(q - apply(p)) > HOMOGRAPHY_GAIN * cost(q - _move(step, p)):
        return None
    return apply


def _spread(x, r, at, pixel):
    """Robust weighted average of the leftover motion r around each mesh vertex."""
    flat = at.reshape(-1, 2)
    d2 = ((flat[:, None] - x[None]) ** 2).sum(-1)
    k = np.exp(-d2 / (2 * (REACH / 2) ** 2))
    value = np.zeros_like(flat)
    for width in (6 * pixel, 3 * pixel, 2 * pixel):
        e2 = ((r[None] - value[:, None]) ** 2).sum(-1)
        w = k / (1 + e2 / width ** 2) ** 2
        value = (w @ r) / (w.sum(1, keepdims=True) + 1e-9)
    # With few points nearby, fall back to the main motion.
    support = w.sum(1, keepdims=True)
    return (value * support / (support + TRUST)).reshape(at.shape)


def measure(track: MotionTrack, matches: list, width: int, height: int, *,
            shutter: bool = True, homography: bool = True, mesh: bool = True) -> LocalMotion:
    """`matches[t]` holds the points tracked from frame t-1 to t, or None."""
    pixel = 1 / half_diagonal(width, height)
    pairs = {t: _Points(*m, width, height) for t, m in enumerate(matches) if m is not None}
    at = vertices(width, height)
    extents = (width * pixel, height * pixel)
    readout, axis, steps = 0.0, 1, track.steps
    if shutter:
        readout, axis, steps = _find_readout(pairs, track, width, height, FAR)
    v = _velocities(steps, track.cuts)
    out = np.zeros((len(steps), *at.shape), np.float32)
    used = 0
    for t, points in pairs.items():
        p, q = _undo_readout(points, t, readout, axis, extents[axis], v)
        near = np.hypot(*(q - _move(steps[t], p)).T) < FAR
        p, q = p[near], q[near]
        if len(p) < 20:
            continue
        base = apply = None
        if homography and (apply := _homography(p, q, steps[t], pixel)):
            used += 1
            base = apply(at) - _move(steps[t], at)
            out[t] = np.clip(base, -FAR, FAR)
        if mesh:
            left = q - (apply(p) if apply else _move(steps[t], p))
            same = np.hypot(*left.T) < MESH_FAR
            if same.sum() >= 20:
                out[t] += _spread(p[same], left[same], at, pixel)
    return LocalMotion(replace(track, steps=steps), out, readout, axis, used)


def corrections(local: LocalMotion, fps: float, strength: float,
                width: int, height: int) -> tuple[np.ndarray, float]:
    """Displacement of every mesh vertex in every frame, and the border it needs."""
    n = len(local.mesh_steps)
    at = vertices(width, height)
    e = np.zeros_like(local.mesh_steps)
    if strength <= 0:
        return e, 0.0
    b, g = _penalties(fps, strength)
    for a, z in segments(n, local.track.cuts):
        if z - a >= 3:
            c = np.cumsum(local.mesh_steps[a:z].reshape(z - a, -1).astype(float), axis=0)
            e[a:z] = _solve(c, None, np.ones(z - a), b, g, None).reshape(z - a, *at.shape)
    if local.readout:
        v = _velocities(local.track.steps, local.track.cuts)
        extent = (width, height)[local.axis] / half_diagonal(width, height)
        s = local.readout * at[..., local.axis:local.axis + 1] / extent
        for t in range(n):
            e[t] -= s * _field(v[t], at)
    # Border vertices may move only as far as the crop allows for.
    edge = np.ones(at.shape[:2], bool)
    edge[1:-1, 1:-1] = False
    reach = np.abs(e[:, edge]).max(axis=(1, 2))
    border = float(min(reach.max(initial=0), LIMIT))
    e *= np.minimum(1, border / np.maximum(reach, 1e-12))[:, None, None, None]
    return e, border
