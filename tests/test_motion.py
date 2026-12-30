import numpy as np
from conftest import make_scene, render, shaky_pose

from video_stabilizer import motion

W, H = 640, 360
CORNERS = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], float).T


def relative(a, b):
    return motion.to_matrix(b, W, H) @ np.linalg.inv(motion.to_matrix(a, W, H))


def corner_error(params, truth):
    return np.abs(((motion.to_matrix(params, W, H) - truth) @ CORNERS)[:2]).max()


def test_parameters_round_trip():
    p = np.array([0.03, -0.02, 0.1, 0.05])
    assert np.allclose(motion.from_matrix(motion.to_matrix(p, W, H), W, H), p)


def test_tracking_matches_known_motion(shaky_frames):
    _, pose = shaky_pose(90)
    for t in range(1, 30):
        params, how = motion.estimate_pair(shaky_frames[t - 1], shaky_frames[t])
        assert how == "tracked"
        assert corner_error(params, relative(pose[t - 1], pose[t])) < 0.5


def test_moving_object_is_ignored(shaky_frames):
    _, pose = shaky_pose(90)
    patch = make_scene(9)[:150, :200]
    a, b = shaky_frames[0].copy(), shaky_frames[1].copy()
    a[100:250, 200:400] = patch
    b[108:258, 215:415] = patch  # moves differently from the camera
    params, _ = motion.estimate_pair(a, b)
    assert corner_error(params, relative(pose[0], pose[1])) < 0.7


def test_orb_recovers_a_large_jump(scene):
    a, b = np.zeros(4), np.array([0.5, 0.15, 0.15, 0.0])
    params, how = motion.estimate_pair(render(scene, a, W, H), render(scene, b, W, H))
    assert how == "recovered"
    assert corner_error(params, relative(a, b)) < 4


def test_scene_cut_and_blank_frames(shaky_frames):
    other = [np.clip(f.astype(int) // 3, 0, 255).astype(np.uint8)
             for f in [render(make_scene(5), np.zeros(4), W, H)] * 4]
    track = motion.analyse(shaky_frames[:6] + other)
    assert track.cuts == (6,)
    blank = [np.full((H, W), 128, np.uint8)] * 5
    track = motion.analyse(blank)
    assert track.cuts == () and track.missing == 4 and not track.steps.any()


def test_thread_count_does_not_change_the_result(shaky_frames):
    one = motion.analyse(shaky_frames[:20], workers=1)
    many = motion.analyse(shaky_frames[:20], workers=8)
    assert np.array_equal(one.steps, many.steps)
