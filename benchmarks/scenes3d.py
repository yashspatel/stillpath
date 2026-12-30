"""3D scenes filmed by a pinhole camera with known shake, depth and rolling shutter.

Unlike scenarios.py, shake here is real camera rotation and movement, so near objects move
more than far ones, turning the camera distorts perspective, and with a rolling shutter each
row is exposed at a slightly different moment.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from compare import texture
from scenarios import FPS, _noise, _wave

W, H = 640, 360
F = 0.8 * W  # focal length in pixels: a 64 degree view
PX = 110  # texture pixels per metre at 1 m, scaled by depth


class Plane:
    """A textured upright rectangle at depth z, or the ground when `ground` is set."""

    def __init__(self, seed, z, x=(-1e3, 1e3), y=(-1e3, 1e3), move=None, contrast=1.0):
        self.z, self.x, self.y, self.move = z, x, y, move
        self.scale = F / z * 1.0
        t = texture(seed, 2400, 1400).astype(np.float32)
        self.tex = (t.mean() + contrast * (t - t.mean()))

    def draw(self, img, origin, rays, t):
        s = (self.z - origin[..., 2]) / rays[..., 2]
        x = origin[..., 0] + s * rays[..., 0]
        y = origin[..., 1] + s * rays[..., 1]
        if self.move:
            mx, my = self.move(t)
            x, y = x - mx, y - my
        u = (x * self.scale + 1200).astype(np.float32)
        v = (y * self.scale + 700).astype(np.float32)
        colour = cv2.remap(self.tex, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        edge = np.minimum.reduce([x - self.x[0], self.x[1] - x, y - self.y[0], self.y[1] - y])
        a = np.clip(edge * self.scale + 0.5, 0, 1).astype(np.float32)
        return img * (1 - a) + colour * a


class Ground:
    def __init__(self, seed, y):
        self.y, self.tex = y, texture(seed, 2400, 2400).astype(np.float32)

    def draw(self, img, origin, rays, t):
        dy = np.maximum(rays[..., 1], 1e-3)
        s = (self.y - origin[..., 1]) / dy
        x, z = origin[..., 0] + s * rays[..., 0], origin[..., 2] + s * rays[..., 2]
        colour = cv2.remap(self.tex, (x * 90 + 1200).astype(np.float32),
                           (z * 90 + 200).astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
        a = ((rays[..., 1] > 1e-3) & (z < 11.9)).astype(np.float32)
        return img * (1 - a) + colour * a


_X, _Y = np.meshgrid((np.arange(W) - (W - 1) / 2) / F, (np.arange(H) - (H - 1) / 2) / F)


def view(planes, pose, t, readout):
    """`pose` is a spline over frame number giving x, y, z, yaw, pitch, roll."""
    rows = t + readout * (np.arange(H) / H - 0.5)
    p = pose(rows)
    yaw, pitch, roll = p[:, 3:].T
    cr, sr = np.cos(roll)[:, None], np.sin(roll)[:, None]
    x, y = cr * _X - sr * _Y, sr * _X + cr * _Y
    cp, sp = np.cos(pitch)[:, None], np.sin(pitch)[:, None]
    y, z = cp * y - sp, sp * y + cp
    cy, sy = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    rays = np.stack([cy * x + sy * z, y, -sy * x + cy * z], -1)
    origin = p[:, None, :3]
    img = np.zeros((H, W), np.float32)
    for q in planes:
        img = q.draw(img, origin, rays, t)
    return img


def rotation(rng, n, size):
    t = np.arange(n) / FPS
    s = np.zeros((n, 6))
    s[:, 3:] = _noise(rng, n, 0.9, 7, (size, size, size, 0))[:, :3]
    s[:, 4] += _wave(rng, t, 1.9, size)
    return s


def bob(rng, n, metres):
    t = np.arange(n) / FPS
    s = np.zeros((n, 6))
    s[:, 0] = _wave(rng, t, 0.95, metres)
    s[:, 1] = _wave(rng, t, 1.9, metres) + _wave(rng, t, 3.8, metres / 4)
    s[:, 2] = _wave(rng, t, 1.9, metres / 2)
    return s


def drift(n, x=0.0, yaw=0.0):
    t = (np.arange(n) - n / 2) / FPS
    out = np.zeros((n, 6))
    out[:, 0], out[:, 3] = x * t, yaw * t
    return out


def street(seed):
    """A wall, the ground and a car-sized object 4 m away."""
    return [Plane(seed, 12), Ground(seed + 1, 1.5),
            Plane(seed + 2, 4, x=(-1.3, 1.3), y=(-0.1, 1.2))]


def person(t):
    t = t / FPS
    return 0.5 * (t - 2.5), 0.06 * np.sin(2 * np.pi * 2.1 * t)


# name: (planes, intended movement, shake, rolling-shutter readout as a share of a frame)
def make(name, seed, n):
    r = np.random.default_rng(seed)
    wall = [Plane(seed, 10)]
    if name == "Flat, shift and roll only":
        s = bob(r, n, 0.12)
        s[:, 2] = 0
        s[:, 5] = rotation(r, n, 0.006)[:, 3]
        return wall, drift(n, 0.2), s, 0
    if name == "Turning camera":
        return wall, drift(n, yaw=0.03), rotation(r, n, 0.012), 0
    if name == "Parallax walk":
        return street(seed), drift(n, 0.3), bob(r, n, 0.035) + rotation(r, n, 0.003), 0
    if name == "Rolling shutter":
        s = rotation(r, n, 0.006)
        s[:, 3:] += _noise(r, n, 6, 11, (.004, .004, .002, 0))[:, :3]
        return wall, drift(n, yaw=0.03), s, 0.7
    if name == "Orbit, all effects":
        return street(seed), drift(n, 0.5, -0.12), bob(r, n, 0.035) + rotation(r, n, 0.004), 0.6
    if name == "Person walking by":
        p = Plane(seed + 3, 5, x=(-0.45, 0.45), y=(-0.9, 1.0), move=person)
        return wall + [p], drift(n), rotation(r, n, 0.008), 0
    if name == "Little texture":
        return [Plane(seed, 10, contrast=0.15)], drift(n), rotation(r, n, 0.008), 0
    raise KeyError(name)


ALL = ("Flat, shift and roll only", "Turning camera", "Parallax walk", "Rolling shutter",
       "Orbit, all effects", "Person walking by", "Little texture")


def film(name, seed, n=120):
    """Clean and shaky frames. Rendering is slow, so the result is kept in benchmarks/out."""
    key = hashlib.sha1(Path(__file__).read_bytes() + repr((name, seed, n)).encode()).hexdigest()
    file = Path(__file__).parent / "out" / "scenes" / f"{key[:16]}.npy"
    if file.exists():
        clean, shaky = np.load(file)
        return list(clean), list(shaky)
    planes, intended, shake, readout = make(name, seed, n)
    k = np.arange(n)
    calm = CubicSpline(k, intended)
    real = CubicSpline(k, intended + shake)
    rng = np.random.default_rng(seed + 50)
    clean, shaky = [], []
    for t in k:
        clean.append(np.clip(view(planes, calm, t, 0), 0, 255).astype(np.uint8))
        noise = rng.normal(0, 2, (H, W)).astype(np.float32)
        shaky.append(np.clip(view(planes, real, t, readout) + noise, 0, 255).astype(np.uint8))
    file.parent.mkdir(parents=True, exist_ok=True)
    np.save(file, np.array([clean, shaky]))
    return clean, shaky
