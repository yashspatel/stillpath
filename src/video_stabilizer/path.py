"""Find a smooth camera path that stays within the crop limit.

Let c be the measured path (the running sum of the frame-to-frame motions) and d the
correction applied to each frame, so the new path is p = c + d. We minimise

    sum_t w_t |d_t|^2  +  b |D2 p|^2  +  g |D3 p|^2
    subject to  G d_t <= margin   (the crop window stays inside the source frame, and
                                   is never smaller than the crop limit allows)

D2 and D3 are second and third differences: the acceleration and jerk of the camera.
Constant-speed movement costs nothing, so pans and orbits are kept without lag.

Without limits, a motion of angular frequency f (radians per frame) is scaled by
1 / (1 + b f^4 + g f^6). Choosing b and g so that this is 1/2 at the cutoff gives the
strength setting a physical meaning: movement slower than the cutoff is kept.

The limits are handled with an interior point method. Each of its few dozen steps solves a
banded linear system, so time and memory grow linearly with the number of frames.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded

from .motion import MotionTrack, from_matrix, half_diagonal, segments, to_matrix

WEAKEST_HZ = 1.5  # cutoff as strength approaches 0
STRONGEST_HZ = 0.1  # cutoff at strength 100
JOLT = 0.03  # corrections beyond this size count progressively less
ROUNDS = 4  # repeats for the jolt weights and for exact composition of transforms
DEFAULT_CROP = 20  # percent; walking footage rarely gains from more
ZOOM_SLACK = 1e-3  # log scale kept free below the crop limit, so the solver has room to move
SAFETY = 0.9995  # keep the crop window slightly inside the frame


@dataclass(frozen=True)
class Plan:
    corrections: np.ndarray  # one (dx, dy, rotation, log scale) per frame
    zoom: float  # constant enlargement that hides the moving borders

    @property
    def crop_percent(self) -> float:
        """Largest share of width (and of height) that is cut away in any frame."""
        return 100 * max(0.0, 1 - 1 / _largest_zoom(self.corrections, self.zoom))


def _largest_zoom(d: np.ndarray, zoom: float) -> float:
    return zoom * float(np.exp(d[:, 3].max(initial=-np.inf))) if len(d) else zoom


def cutoff_hz(strength: float) -> float:
    return WEAKEST_HZ * (STRONGEST_HZ / WEAKEST_HZ) ** (strength / 100)


def _penalties(fps: float, strength: float) -> tuple[float, float]:
    f = 2 * np.pi * cutoff_hz(strength) / fps
    # The cap keeps the system well conditioned at very high frame rates.
    return 0.5 * f ** -4, 0.5 * min(f ** -6, 1e10)


def _difference_penalty(n: int, b: float, g: float) -> np.ndarray:
    """Bands of b D2'D2 + g D3'D3; row k holds the k-th diagonal below the main one."""
    bands = np.zeros((4, n))
    for weight, stencil in ((b, (1, -2, 1)), (g, (-1, 3, -3, 1))):
        k, rows = len(stencil), n - len(stencil) + 1
        if rows <= 0:
            continue
        for i in range(k):
            for j in range(i + 1):
                bands[i - j, j:j + rows] += weight * stencil[i] * stencil[j]
    return bands


def _apply_penalty(x: np.ndarray, b: float, g: float) -> np.ndarray:
    """(b D2'D2 + g D3'D3) x, computed through differences to limit rounding error."""
    out = np.zeros_like(x)
    for order, weight in ((2, b), (3, g)):
        if len(x) > order:
            y = np.diff(x, order, axis=0)
            for _ in range(order):  # transpose of one difference
                y = -np.diff(y, axis=0, prepend=0, append=0)
            out += weight * y
    return out


def _limits(width: int, height: int, zoom: float,
            border: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """Linearised condition G d <= m that all crop corners stay inside the frame.

    The last row stops corrections from zooming in further. Zooming in always makes room at
    the borders, so without it a camera that walks forward would be "steadied" by an
    ever-growing zoom.

    An output corner x comes from the source point x - shift - scale*x + rotation*(y, -x).
    """
    r = half_diagonal(width, height)
    half = np.array([width, height]) / 2 / r
    rows, margin = [], []
    for sx in (1, -1):
        for sy in (1, -1):
            x, y = sx * half[0] / zoom, sy * half[1] / zoom
            rows.append([-sx, 0, sx * y, -abs(x)])
            rows.append([0, -sy, -sy * x, -abs(y)])
            margin += [half[0] * SAFETY - border - abs(x), half[1] * SAFETY - border - abs(y)]
    rows.append([0, 0, 0, 1])
    margin.append(ZOOM_SLACK)
    return np.array(rows, float), np.array(margin)


def _solve(c: np.ndarray, d0: np.ndarray, w: np.ndarray, b: float, g: float,
           limits: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """Minimise over d, with p = c + d. `d0` is the starting point."""
    n = len(c)
    smooth = _difference_penalty(n, b, g)
    if limits is None:
        smooth[0] += w
        return cho_solve_banded((cholesky_banded(smooth, lower=True), True),
                                -_apply_penalty(c, b, g))

    G, m = limits
    m = np.maximum(m, 1e-6)
    base = np.zeros((13, 4 * n))  # the four parameters of a frame sit side by side
    for k in range(4):
        base[4 * k] = np.repeat(smooth[k], 4)
    base[0] += np.repeat(w, 4)
    w = w[:, None]

    # Interior point method (Mehrotra's predictor and corrector). `s` is the room left to
    # each limit and `v` the force with which that limit pushes back; both stay positive
    # while their product is driven to zero.
    d = d0
    s = np.maximum(m - d @ G.T, 0.05 * m)
    force = _apply_penalty(c + d, b, g)
    v = np.full_like(s, max(np.abs(force).mean(), 1e-9))

    def longest(x: np.ndarray, dx: np.ndarray) -> float:
        shrinking = dx < 0
        return min(1.0, 0.995 * float((-x[shrinking] / dx[shrinking]).min(initial=np.inf)))

    for _ in range(60):
        force = _apply_penalty(c + d, b, g)
        unbalanced = w * d + force + v @ G
        outside = d @ G.T + s - m
        gap = float((s * v).sum())
        cost = 0.5 * float((w * d * d).sum() + ((c + d) * force).sum())
        if gap < 1e-4 * abs(cost) + 1e-10 and np.abs(outside).max() < 1e-6:
            break
        a = base.copy()
        blocks = np.einsum("ki,tk,kj->tij", G, v / s, G)
        for i in range(4):
            for j in range(i + 1):
                a[i - j, j::4] += blocks[:, i, j]
        try:
            chol = cholesky_banded(a, lower=True)
        except np.linalg.LinAlgError:  # as exact as the arithmetic allows
            break

        def step(product: np.ndarray):
            rhs = -unbalanced - ((v * outside - product) / s) @ G
            dd = cho_solve_banded((chol, True), rhs.ravel()).reshape(n, 4)
            ds = -outside - dd @ G.T
            return dd, ds, (-product - v * ds) / s

        _, ds, dv = step(s * v)
        ahead = float(((s + longest(s, ds) * ds) * (v + longest(v, dv) * dv)).sum())
        centre = (ahead / gap) ** 3 * gap / s.size
        dd, ds, dv = step(s * v + ds * dv - centre)
        # One length for all parts, because the balance of forces links them.
        length = min(longest(s, ds), longest(v, dv))
        d, s, v = d + length * dd, s + length * ds, v + length * dv
    return d


def _corners(width: int, height: int) -> np.ndarray:
    x, y = width - 1, height - 1
    return np.array([[0, 0, 1], [x, 0, 1], [0, y, 1], [x, y, 1]], float).T


def output_matrix(correction: np.ndarray, zoom: float, width: int, height: int) -> np.ndarray:
    """Source pixel to output pixel: the correction, then the constant zoom."""
    enlarge = to_matrix(np.array([0, 0, 0, np.log(zoom)]), width, height)
    return enlarge @ to_matrix(correction, width, height)


def covers(correction: np.ndarray, zoom: float, width: int, height: int,
           border: float = 0) -> bool:
    """True if every output pixel comes from inside the source frame.

    `border` (in half-diagonals) keeps a margin free for local corrections."""
    m = output_matrix(correction, zoom, width, height)
    p = np.linalg.solve(m, _corners(width, height))[:2]
    eps = 1e-6 - border * half_diagonal(width, height)
    return bool((p >= -eps).all() and (p[0] <= width - 1 + eps).all()
                and (p[1] <= height - 1 + eps).all())


def _needed_zoom(d: np.ndarray, width: int, height: int, limit: float,
                 border: float = 0) -> float:
    """Smallest zoom up to `limit` that hides the borders in every frame."""
    zoom = 1.0
    for x in d:
        if covers(x, zoom, width, height, border):
            continue
        if not covers(x, limit, width, height, border):
            return limit
        lo, hi = zoom, limit
        while hi - lo > 1e-5:
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if covers(x, mid, width, height, border) else (mid, hi)
        zoom = hi
    return zoom


def _clamp(d: np.ndarray, zoom: float, width: int, height: int,
           border: float = 0) -> np.ndarray:
    """Final guarantee: shrink any correction that would still show a border."""
    d = d.copy()
    d[:, 3] = np.minimum(d[:, 3], ZOOM_SLACK)
    for t in range(len(d)):
        if not covers(d[t], zoom, width, height, border):
            lo, hi = 0.0, 1.0
            for _ in range(20):
                mid = (lo + hi) / 2
                fits = covers(mid * d[t], zoom, width, height, border)
                lo, hi = (mid, hi) if fits else (lo, mid)
            d[t] *= lo
    return d


def corrected_steps(steps: np.ndarray, d: np.ndarray, width: int, height: int) -> np.ndarray:
    """Exact frame-to-frame motion after applying corrections d."""
    out = np.zeros_like(steps)
    before = to_matrix(d[0], width, height)
    for t in range(1, len(steps)):
        now = to_matrix(d[t], width, height)
        m = now @ to_matrix(steps[t], width, height) @ np.linalg.inv(before)
        out[t] = from_matrix(m, width, height)
        before = now
    return out


def _smooth_scene(steps: np.ndarray, fps: float, strength: float, width: int, height: int,
                  zoom: float | None, border: float) -> np.ndarray:
    d = np.zeros_like(steps)
    if len(steps) < 3:
        return d
    b, g = _penalties(fps, strength)
    limits = None if zoom is None else _limits(width, height, zoom, border)
    w = np.ones(len(steps))
    for _ in range(ROUNDS):
        # Adding parameters is only approximately composing transforms. Re-measuring the
        # corrected motion and solving again removes that error.
        c = np.cumsum(corrected_steps(steps, d, width, height), axis=0) - d
        d = _solve(c, d, w, b, g, limits)
        w = 1 / np.sqrt(1 + (np.abs(d).max(axis=1) / JOLT) ** 2)
    return d


def plan(track: MotionTrack, fps: float, width: int, height: int,
         strength: float = 50, max_crop: float = DEFAULT_CROP, border: float = 0) -> Plan:
    """Choose corrections and one zoom for the whole clip, leaving `border` free all round."""
    n = len(track.steps)
    if strength <= 0 or max_crop <= 0 or n < 3:
        return Plan(np.zeros((n, 4)), 1.0)
    scenes = segments(n, track.cuts)
    limit = 1 / (1 - max_crop / 100)

    def smooth(zoom: float | None) -> np.ndarray:
        return np.concatenate([_smooth_scene(track.steps[a:b], fps, strength, width, height,
                                             zoom, border)
                               for a, b in scenes])

    d = smooth(None)
    zoom = _needed_zoom(d, width, height, limit, border)
    if max(zoom, _largest_zoom(d, zoom)) >= limit:  # smoothing must give way to the crop limit
        zoom = limit * np.exp(-ZOOM_SLACK)
        d = _clamp(smooth(zoom), zoom, width, height, border)
    return Plan(d, float(zoom))
