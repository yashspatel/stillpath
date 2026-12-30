"""Simpler smoothers to compare against. All get the same motion data and crop limit.

A filter cannot respect a crop limit by itself. When its result would need more crop than
allowed, its cutoff is raised until it fits, which is how it would sensibly be used.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_coeffs, savgol_filter

from video_stabilizer import motion, path


def _pad(c, k):
    """Extend both ends by point reflection so that a pan continues past the edge."""
    k = min(k, len(c) - 1)
    return np.concatenate([2 * c[0] - c[k:0:-1], c, 2 * c[-1] - c[-2:-k - 2:-1]]), k


def gaussian(c, f):
    """f is the cutoff in cycles per frame, where the response is one half."""
    sigma = np.sqrt(np.log(2) / 2) / (np.pi * f)
    p, k = _pad(c, int(4 * sigma) + 1)
    return gaussian_filter1d(p, sigma, axis=0, mode="nearest")[k:k + len(c)]


def savitzky_golay(c, f):
    def response(window):
        h = savgol_coeffs(window, 3)
        return (h * np.cos(2 * np.pi * f * (np.arange(window) - window // 2))).sum()
    window = 5
    while response(window) > 0.5 and window < 2001:
        window += 2
    p, k = _pad(c, window // 2)
    window = min(window, (len(p) - 1) // 2 * 2 + 1)
    return savgol_filter(p, window, 3, axis=0)[k:k + len(c)] if window > 3 else c


def kalman(c, f):
    """Causal constant-velocity Kalman filter: uses past frames only, as in live video."""
    q = (2 * np.pi * f) ** 4  # process noise; measurement noise is 1
    F, Q = np.array([[1., 1], [0, 1]]), np.array([[0., 0], [0, q]])
    x = np.stack([c[0], np.zeros_like(c[0])])
    P = np.diag([1.0, 1.0])
    out = np.empty_like(c)
    for t, z in enumerate(c):
        if t:
            x, P = F @ x, F @ P @ F.T + Q
        gain = P[:, 0] / (P[0, 0] + 1)
        x = x + np.outer(gain, z - x[0])
        P = P - np.outer(gain, P[0])
        out[t] = x[0]
    return out


FILTERS = {"Gaussian": gaussian, "Savitzky-Golay": savitzky_golay, "Kalman (live)": kalman}


def filter_plan(smooth, steps, fps, w, h, strength=50, max_crop=path.DEFAULT_CROP):
    limit = 1 / (1 - max_crop / 100)
    hz = path.cutoff_hz(strength)
    while True:
        d = np.zeros_like(steps)
        for _ in range(path.ROUNDS):
            c = np.cumsum(path.corrected_steps(steps, d, w, h), axis=0) - d
            d = smooth(c, hz / fps) - c
        zoom = path._needed_zoom(d, w, h, limit)
        if max(zoom, path._largest_zoom(d, zoom)) < limit or hz > 4:
            return path.Plan(path._clamp(d, zoom, w, h), zoom)
        hz *= 1.15


def our_plan(steps, fps, w, h, strength=50, max_crop=path.DEFAULT_CROP):
    return path.plan(motion.MotionTrack(steps, (), 0, 0), fps, w, h, strength, max_crop)
