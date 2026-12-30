"""Synthetic clips: a textured scene filmed along a known path with known shake."""
import subprocess

import cv2
import numpy as np
import pytest

from video_stabilizer.media import ffmpeg_exe
from video_stabilizer.motion import to_matrix


def make_scene(seed=0, size=1400):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    for cells, amp in ((10, 100), (50, 70), (220, 50)):
        img += amp * cv2.resize(rng.random((cells, cells), np.float32), (size, size),
                                interpolation=cv2.INTER_CUBIC)
    return np.clip(img, 0, 255).astype(np.uint8)


def shaky_pose(n, fps=30, seed=1, amount=1.0):
    """Camera pose per frame (intended, shaken) as motion parameters."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fps
    intended = np.stack([0.10 * t, 0.02 * np.sin(2 * np.pi * 0.08 * t), 0.02 * t, 0 * t], 1)
    shake = np.zeros((n, 4))
    for k, size in enumerate((0.012, 0.016, 0.006, 0.003)):
        for hz in (1.9, 3.7, 7.1):
            shake[:, k] += size / 1.8 * np.sin(2 * np.pi * (hz * t + rng.random()))
    return intended, intended + amount * shake


def render(scene, pose, w, h):
    # Centre the view on the scene, then apply the pose.
    centre = np.array([[1, 0, (w - scene.shape[1]) / 2], [0, 1, (h - scene.shape[0]) / 2],
                       [0, 0, 1.0]])
    m = to_matrix(pose, w, h) @ centre
    return cv2.warpAffine(scene, m[:2], (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def run_ffmpeg(*args, stdin=None):
    p = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", *map(str, args)], input=stdin,
                       capture_output=True)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    return p.stdout


def write_clip(path, frames, fps="30", audio=("-c:a", "aac"), extra=()):
    h, w = frames[0].shape
    n = len(frames)
    sound = ["-f", "lavfi", "-i", "sine=440:sample_rate=48000"] if audio else []
    run_ffmpeg("-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", fps, "-i", "-",
               *sound, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
               "-pix_fmt", "yuv420p", *(audio or ()), "-t", str(n / eval(fps)), *extra, path,
               stdin=b"".join(f.tobytes() for f in frames))


@pytest.fixture(scope="session")
def scene():
    return make_scene()


@pytest.fixture(scope="session")
def shaky_frames(scene):
    _, pose = shaky_pose(90)
    return [render(scene, p, 640, 360) for p in pose]


@pytest.fixture(scope="session")
def shaky_clip(tmp_path_factory, shaky_frames):
    path = tmp_path_factory.mktemp("clips") / "shaky clip é.mp4"  # space and accent on purpose
    write_clip(path, shaky_frames)
    return path
