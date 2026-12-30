import numpy as np
import pytest
from conftest import shaky_pose

from video_stabilizer import motion, path

W, H = 1920, 1080


def track_of(pose, cuts=()):
    steps = np.zeros_like(pose)
    for t in range(1, len(pose)):
        m = motion.to_matrix(pose[t], W, H) @ np.linalg.inv(motion.to_matrix(pose[t - 1], W, H))
        steps[t] = motion.from_matrix(m, W, H)
    return motion.MotionTrack(steps, tuple(cuts), 0, 0)


def roughness(steps):
    return np.sqrt((np.diff(steps[1:], axis=0) ** 2).mean())


def test_steady_pan_is_left_alone():
    pose = np.outer(np.arange(200), [0.004, 0.001, 0, 0])
    p = path.plan(track_of(pose), 30, W, H, strength=100)
    assert np.abs(p.corrections).max() < 1e-6
    assert p.zoom < 1.0001


def test_shake_is_removed_and_intended_motion_kept():
    intended, shaken = shaky_pose(300)
    track = track_of(shaken)
    p = path.plan(track, 30, W, H)
    after = path.corrected_steps(track.steps, p.corrections, W, H)
    assert roughness(after) < 0.05 * roughness(track.steps)
    # Same average speed as the intended pan.
    want = track_of(intended).steps[30:-30].mean(axis=0)
    assert np.allclose(after[30:-30].mean(axis=0), want, atol=2e-4)


def test_stronger_is_smoother():
    track = track_of(shaky_pose(300)[1])
    rough = [roughness(path.corrected_steps(
        track.steps, path.plan(track, 30, W, H, s, max_crop=40).corrections, W, H))
        for s in (10, 50, 90)]
    assert rough[0] > rough[1] > rough[2]


@pytest.mark.parametrize("max_crop", [2, 5, 15])
def test_borders_never_show(max_crop):
    track = track_of(shaky_pose(300, amount=3)[1])
    p = path.plan(track, 30, W, H, strength=80, max_crop=max_crop)
    assert p.crop_percent <= max_crop + 1e-6
    assert all(path.covers(d, p.zoom, W, H) for d in p.corrections)
    after = path.corrected_steps(track.steps, p.corrections, W, H)
    assert roughness(after) < roughness(track.steps)


def forward_walk(n=400):
    """Steadily approaching, with hard steps: the scale keeps growing."""
    rng = np.random.default_rng(3)
    pose = np.zeros((n, 4))
    pose[:, 3] = np.linspace(0, 3, n)
    for k in range(4):
        pose[:, k] += np.convolve(rng.normal(0, 1, n + 8), np.ones(9) / 9, "valid") * (
            .15 if k < 2 else .04)
    return track_of(pose)


@pytest.mark.parametrize("strength", [50, 80, 100])
def test_walking_forward_does_not_zoom_without_limit(strength):
    # Zooming in makes room at the borders, so the plan must not treat it as free.
    p = path.plan(forward_walk(), 30, W, H, strength, max_crop=15)
    assert p.zoom * np.exp(p.corrections[:, 3].max()) <= 1 / 0.85 + 1e-6
    assert p.crop_percent <= 15 + 1e-6


def test_more_strength_does_not_add_jitter_at_the_crop_limit():
    track = forward_walk()
    rough = [roughness(path.corrected_steps(
        track.steps, path.plan(track, 30, W, H, s, max_crop=15).corrections, W, H))
        for s in (30, 50, 70, 90, 100)]
    assert max(rough) < 1.6 * rough[0], rough


def test_constrained_solution_is_optimal():
    """Compare ADMM with a general-purpose solver on a small problem."""
    from scipy.optimize import LinearConstraint, minimize
    c = np.cumsum(np.random.default_rng(3).normal(0, 0.01, (12, 4)), axis=0)
    b, g, w = 20.0, 50.0, np.ones(12)
    G, m = path._limits(W, H, 1.02)

    def cost(x):
        d = x.reshape(-1, 4)
        return ((d ** 2).sum() + b * (np.diff(c + d, 2, axis=0) ** 2).sum()
                + g * (np.diff(c + d, 3, axis=0) ** 2).sum())

    d = path._solve(c, np.zeros_like(c), w, b, g, (G, m))
    ref = minimize(cost, np.zeros(48), method="SLSQP", options=dict(maxiter=500, ftol=1e-12),
                   constraints=LinearConstraint(np.kron(np.eye(12), G), -np.inf, np.tile(m, 12)))
    assert (d @ G.T <= m + 1e-4).all()
    assert (ref.x.reshape(-1, 4) @ G.T > m - 1e-5).any()  # the limit really is active
    assert cost(d.ravel()) == pytest.approx(ref.fun, rel=0.01)


def test_single_jolt_does_not_bend_the_path():
    pose = np.outer(np.arange(200), [0.002, 0, 0, 0])
    pose[100:103, 1] += 0.08
    track = track_of(pose)
    p = path.plan(track, 30, W, H, max_crop=30)
    after = np.cumsum(path.corrected_steps(track.steps, p.corrections, W, H), axis=0)
    assert np.ptp(after[:, 1]) < 0.01


def test_scenes_are_independent():
    a, b = shaky_pose(120)[1], shaky_pose(120, seed=7)[1]
    ta, tb = track_of(a), track_of(b)
    both = motion.MotionTrack(np.concatenate([ta.steps, tb.steps]), (120,), 0, 0)
    joined = path.plan(both, 30, W, H, max_crop=40).corrections
    assert np.allclose(joined[:120], path.plan(ta, 30, W, H, max_crop=40).corrections)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_very_short_clips(n):
    p = path.plan(track_of(shaky_pose(n)[1]), 30, W, H)
    assert p.corrections.shape == (n, 4) and np.isfinite(p.corrections).all()


def test_high_frame_rate_is_stable():
    track = track_of(shaky_pose(1200, fps=240)[1])
    p = path.plan(track, 240, W, H, strength=100, max_crop=40)
    after = path.corrected_steps(track.steps, p.corrections, W, H)
    assert roughness(after) < 0.2 * roughness(track.steps)
