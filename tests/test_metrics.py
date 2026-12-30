import json

import numpy as np
import pytest

from video_stabilizer import metrics, motion
from video_stabilizer.cli import main


def test_high_pass_separates_shake_from_slow_movement():
    t = np.arange(300) / 30
    slow, fast = 0.5 * t + np.sin(2 * np.pi * 0.05 * t), 0.1 * np.sin(2 * np.pi * 4 * t)
    kept = metrics.high_pass(np.stack([slow, fast, slow + fast], 1), 30)[45:-45]
    assert np.abs(kept[:, 0]).max() < 0.02
    assert np.allclose(kept[:, 1], fast[45:-45], atol=0.003)
    assert np.allclose(kept[:, 2], fast[45:-45], atol=0.02)


def test_steady_pan_has_no_shake_and_known_wobble_is_measured():
    r = motion.half_diagonal(1920, 1080)
    steps = np.zeros((300, 4))
    steps[1:, 0] = 3 / r
    pan = metrics.path_metrics(motion.MotionTrack(steps, (), 0, 0), 30, 1920, 1080)
    assert max(pan.values()) < 1e-3  # pixels; filter rounding
    wobble = 10 * np.sin(2 * np.pi * 3 * np.arange(300) / 30)
    steps[1:, 1] = np.diff(wobble) / r
    shaky = metrics.path_metrics(motion.MotionTrack(steps, (), 0, 0), 30, 1920, 1080)
    assert shaky["shake_px"] == pytest.approx(10 / np.sqrt(2), rel=0.03)


def test_scene_cuts_are_not_counted_as_shake():
    steps = np.zeros((100, 4))
    steps[50] = 0.5
    m = metrics.path_metrics(motion.MotionTrack(steps, (50,), 0, 0), 30, 1920, 1080)
    assert max(m.values()) == 0


def test_report(shaky_clip, tmp_path):
    out, file = tmp_path / "out.mp4", tmp_path / "report.json"
    assert main([str(shaky_clip), "-o", str(out), "--preset", "ultrafast",
                 "--report", str(file)]) == 0
    m = json.loads(file.read_text())
    assert m["shake_removed_percent"] > 85
    assert m["residual_px_per_frame"] < 0.5
    assert m["after"]["itf_db"] > m["before"]["itf_db"]
    assert 0 < m["performance"]["cpu_percent"] <= 105
    assert m["performance"]["peak_ram_mb"] > 20
