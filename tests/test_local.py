"""Rolling shutter, perspective and parallax, on point sets whose true motion is known."""
import cv2
import numpy as np
import pytest
from conftest import make_scene

from video_stabilizer import local, metrics, motion, path
from video_stabilizer.pipeline import stabilize
from video_stabilizer.warp import split, warp, warp_mesh

W, H, FPS, N = 960, 540, 30, 120
R = motion.half_diagonal(W, H)
CENTRE = np.array([(W - 1) / 2, (H - 1) / 2])


def shake(seed, size, hz=(1.9, 4.3, 7.0)):
    """A smooth function of time, in frames."""
    phase = np.random.default_rng(seed).random(len(hz))
    return lambda t: size * sum(np.sin(2 * np.pi * (f * t / FPS + p)) for f, p in zip(hz, phase))


def tracked(place, n=N, noise=0.05, seed=0):
    """Point pairs and main motion for points moved by place(points, t), in pixels."""
    rng = np.random.default_rng(seed)
    matches, steps = [None], np.zeros((n, 4))
    for t in range(1, n):
        x = rng.uniform((0, 0), (W, H), (300, 2))
        p = place(x, t - 1) + rng.normal(0, noise, x.shape)
        q = place(x, t) + rng.normal(0, noise, x.shape)
        matches.append((np.float32(p), np.float32(q)))
        steps[t] = local._fit_similarity((p - CENTRE) / R, (q - CENTRE) / R)
    return motion.MotionTrack(steps, (), 0, 0), matches


def rolling(readout, axis=1):
    sx, sy = shake(1, 5), shake(2, 5)

    def place(x, t):
        s = (x[:, axis] - CENTRE[axis]) / (W, H)[axis]
        when = t + readout * s
        return x + np.stack([sx(when) + 2 * t, sy(when)], 1)
    return place


@pytest.mark.parametrize("readout,axis", [(0.7, 1), (0.3, 1), (-0.6, 1), (0.6, 0)])
def test_readout_is_found(readout, axis):
    m = local.measure(*tracked(rolling(readout, axis)), W, H)
    assert m.axis == axis
    assert m.readout == pytest.approx(readout, abs=0.08)


def test_no_readout_without_rolling_shutter():
    near = shake(3, 4)  # depth: the lower half moves more

    def parallax(x, t):
        return x + np.stack([near(t) * (0.5 + x[:, 1] / H), 0 * x[:, 0]], 1)
    assert local.measure(*tracked(rolling(0)), W, H).readout == 0
    assert local.measure(*tracked(parallax), W, H).readout == 0


def test_main_motion_alone_needs_no_mesh():
    m = local.measure(*tracked(rolling(0), noise=0.0), W, H)
    e, border = local.corrections(m, FPS, 50, W, H)
    assert np.abs(e).max() * R < 0.05 and border * R < 0.05


def test_perspective_is_corrected_with_a_homography():
    yaw = shake(4, 0.008)

    def place(x, t):
        a, f = yaw(t), 0.8 * W
        u = (x - CENTRE) / f
        d = np.cos(a) - np.sin(a) * u[:, 0]
        return np.stack([(np.cos(a) * u[:, 0] + np.sin(a)) / d, u[:, 1] / d], 1) * f + CENTRE
    m = local.measure(*tracked(place), W, H)
    assert m.homographies > 0.8 * N
    assert np.abs(m.mesh_steps).max() * R > 0.5


def test_mesh_removes_fast_parallax_and_keeps_slow():
    fast, at = shake(5, 2), local.vertices(W, H)
    side = np.tanh(4 * at[..., 0])  # left and right halves move apart
    t = np.arange(N)
    movement = fast(t)[:, None, None] * side + 0.05 * t[:, None, None] * side
    steps = np.zeros((N, *at.shape))
    steps[1:, ..., 0] = np.diff(movement, axis=0) / R
    track = motion.MotionTrack(np.zeros((N, 4)), (), 0, 0)
    e, _ = local.corrections(local.LocalMotion(track, steps, 0.0, 1, 0), FPS, 50, W, H)
    after = movement + e[..., 0] * R

    def fast_part(x):
        return metrics.rms(metrics.high_pass(x.reshape(N, -1), FPS)[10:-10])
    assert fast_part(after) < 0.1 * fast_part(movement)
    assert after[-15] - after[15] == pytest.approx(movement[-15] - movement[15], abs=2.5)


def test_moving_object_does_not_bend_the_mesh():
    walker = shake(6, 1)

    def place(x, t):
        inside = (np.abs(x - (300, 270)) < (60, 120)).all(1)
        return x + inside[:, None] * np.stack([0 * x[:, 0] + 6 * t, walker(t) + 0 * x[:, 0]], 1)
    track, matches = tracked(place)
    track = motion.MotionTrack(np.zeros((N, 4)), (), 0, 0)
    m = local.measure(track, matches, W, H, shutter=False)
    assert np.abs(m.mesh_steps).max() * R < 0.6


def test_border_is_respected():
    rng = np.random.default_rng(0)
    steps = rng.normal(0, 0.01, (N, *local.vertices(W, H).shape))
    track = motion.MotionTrack(rng.normal(0, 0.004, (N, 4)), (), 0, 0)
    e, border = local.corrections(local.LocalMotion(track, steps, 0.0, 1, 0), FPS, 80, W, H)
    assert 0 < border <= local.LIMIT
    p = path.plan(track, FPS, W, H, 80, 10, border)
    # Follow the picture edge back to the source through both corrections.
    x, y = np.meshgrid(np.linspace(0, W - 1, 60), np.linspace(0, H - 1, 60))
    out = np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    from video_stabilizer.warp import _sample_mesh
    for t in range(N):
        s = np.linalg.solve(path.output_matrix(p.corrections[t], p.zoom, W, H), out)[:2]
        s = s - _sample_mesh(e[t] * R, *s, W, H).T
        assert s.min() > -0.01 and s[0].max() < W - 0.99 and s[1].max() < H - 0.99


def test_mesh_warp_agrees_with_plain_warp_and_moves_the_right_way():
    frame = make_scene(3)[:540, :640].copy()  # NV12 of 640 x 360
    matrix = np.array([[1.04, 0.02, -14.3], [-0.02, 1.04, -3.6], [0, 0, 1]])
    none = np.zeros((10, 17, 2))
    for a, b in zip(warp(frame, matrix), warp_mesh(frame, matrix, none)):
        assert cv2.absdiff(a, b).mean() < 0.5
    right = none + (6, 0)  # content must move 6 px right in luma, 3 px in chroma
    luma, chroma = warp_mesh(frame, np.eye(3), right)
    y, uv = split(frame)
    assert np.abs(luma[:, 10:-10].astype(int) - y[:, 4:-16]).mean() < 0.5
    assert np.abs(chroma[:, 10:-10].astype(int) - uv[:, 7:-13]).mean() < 0.5


def test_quality_mode_end_to_end(shaky_clip, tmp_path):
    r = stabilize(shaky_clip, tmp_path / "out.mp4", mode="quality", preset="ultrafast")
    m = metrics.report(r)
    assert r.local is not None and r.local.readout == 0
    assert m["shake_removed_percent"] > 85
    assert m["after"]["regional_shake_px"] < 0.2 * m["before"]["regional_shake_px"]
