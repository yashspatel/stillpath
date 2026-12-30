"""Make a shaky demo clip, for trying the stabilizer without a video at hand.

Usage: python benchmarks/demo.py demo.mp4 [seconds]

A drawn landscape in layers that move at different speeds, filmed by an unsteady hand while
the camera moves slowly to the right and gently up and down.
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from video_stabilizer.media import ffmpeg_exe

W, H, FPS = 1280, 720, 30
MARGIN = 160


def hills(rng, width, base, height, roughness):
    """A ridge line: a sum of waves with random phases."""
    x = np.arange(width)
    y = sum(height / k ** roughness * np.sin(x * k * 2 * np.pi / 2600 + rng.uniform(0, 6.3))
            for k in range(1, 40))
    return base - y


def tree(picture, inside, x, y, size, colour):
    """A fir: three tiers, lit from the left."""
    for bottom, top, half in ((0, 1.1, 0.42), (0.55, 1.6, 0.33), (1.1, 2.1, 0.23)):
        tip, foot = (x, y - top * size), y - bottom * size
        for side, light in ((-half, 1.25), (half, 0.8)):
            shape = np.array([tip, (x + side * size, foot), (x, foot + 0.08 * size)])
            shape = np.round(shape * 16).astype(np.int32)  # sixteenths, for smooth edges
            cv2.fillPoly(picture, [shape], (colour * light).tolist(), cv2.LINE_8, 4)
            cv2.fillPoly(inside, [shape], 1, cv2.LINE_8, 4)


def layers():
    """Pictures (with opacity) from far to near, and how fast each one moves."""
    rng = np.random.default_rng(7)
    w, h = W * 2, H + 2 * MARGIN
    shade = np.linspace(0, 1, h)[:, None, None]
    sky = (1 - shade) * (150, 92, 52) + shade * (150, 196, 250)
    sky = np.broadcast_to(sky, (h, w, 3)).copy()
    cloud = sum(cv2.resize(rng.random((c, 3 * c)), (w, h), interpolation=cv2.INTER_CUBIC) / c
                for c in (4, 8, 16, 32)) / sum(1 / c for c in (4, 8, 16, 32))
    sky += (np.clip(cloud - 0.5, 0, 0.3) * 260)[..., None]
    out = [(sky, np.ones((h, w)), 0.15)]
    rows = np.arange(h)[:, None]
    for base, height, rough, colour, speed in (
            (560, 80, 1.1, (150, 120, 105), 0.35), (650, 55, 1.2, (105, 100, 62), 0.6),
            (760, 38, 1.3, (52, 84, 48), 1.0)):
        ridge = hills(rng, w, base, height, rough)
        grain = sum(cv2.resize(rng.normal(0, 1, (h // s, w // s)), (w, h)) for s in (3, 9, 30))
        picture = np.array(colour, float) * (1 + 0.11 * grain[..., None])
        inside = (rows > ridge).astype(np.uint8)
        trees = [(ridge[x] + rng.uniform(0, 1) ** 2 * 190 * speed, x)
                 for x in rng.integers(0, w, int(330 * speed))]
        for y, x in sorted(trees):  # far ones first, so near ones cover them
            tree(picture, inside, x, y, rng.uniform(34, 62) * speed + 6,
                 np.array(colour) * rng.uniform(0.5, 0.75))
        out.append((picture, cv2.GaussianBlur(inside.astype(float), (3, 3), 0), speed))
    return [(np.clip(p, 0, 255).astype(np.float32), a.astype(np.float32), s) for p, a, s in out]


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "demo.mp4"
    n = int(float(sys.argv[2] if len(sys.argv) > 2 else 8) * FPS)
    rng = np.random.default_rng(3)
    t = np.arange(n) / FPS
    shake = np.zeros((3, n))
    for k, size in enumerate((17, 21, 0.017)):  # sideways, up and down, tilt
        for hz in (1.3, 2.1, 3.4, 5.9):
            shake[k] += size / hz ** 0.5 * np.sin(2 * np.pi * (hz * t + rng.random()))
    shake[1] += 42 * np.sin(2 * np.pi * 0.13 * t)  # slow, so this one is meant
    world = layers()
    p = subprocess.Popen(
        [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
         f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt",
         "yuv420p", target], stdin=subprocess.PIPE)

    def draw(i):
        frame = np.zeros((H, W, 3), np.float32)
        for picture, opacity, speed in world:
            m = cv2.getRotationMatrix2D((W / 2, H / 2), np.degrees(shake[2, i]), 1)
            m[:, 2] += m[:, :2] @ (-MARGIN - 110 * t[i] * speed, -MARGIN)
            m[:, 2] += shake[0, i], shake[1, i]
            a = cv2.warpAffine(opacity, m, (W, H), borderMode=cv2.BORDER_REPLICATE)[..., None]
            frame += a * (cv2.warpAffine(picture, m, (W, H), borderMode=cv2.BORDER_REPLICATE) - frame)
        return np.clip(frame, 0, 255).astype(np.uint8).tobytes()

    with ThreadPoolExecutor(4) as pool:
        for i in range(0, n, 8):  # a few at a time, to keep memory use low
            for frame in pool.map(draw, range(i, min(i + 8, n))):
                p.stdin.write(frame)
    p.stdin.close()
    if p.wait():
        sys.exit("could not write the clip")


if __name__ == "__main__":
    main()
