import re
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest
from conftest import render, run_ffmpeg, shaky_pose, write_clip

from video_stabilizer import media, motion
from video_stabilizer.cli import main
from video_stabilizer.pipeline import stabilize

FAST = dict(preset="ultrafast")


def read(path):
    info = media.probe(path)
    with media.FrameReader(info, "gray") as r:
        frames = list(r)
        return info, frames, r.timing()


def audio_hash(path):
    return run_ffmpeg("-i", path, "-map", "0:a", "-c", "copy", "-f", "md5", "-")


def shake_energy(frames):
    steps = motion.analyse(frames).steps
    return np.sqrt((np.diff(steps[1:], axis=0) ** 2).mean())


def test_shake_removed_and_everything_else_kept(shaky_clip, shaky_frames, tmp_path):
    out = tmp_path / "out.mp4"
    result = stabilize(shaky_clip, out, **FAST)
    info, frames, timing = read(out)
    assert (info.width, info.height, len(frames)) == (640, 360, 90)
    assert timing.rate == 30
    assert info.duration == pytest.approx(media.probe(shaky_clip).duration, abs=0.05)
    assert result.audio == "copied"
    assert audio_hash(out) == audio_hash(shaky_clip)
    assert shake_energy(frames) < 0.15 * shake_energy(shaky_frames)
    assert list(tmp_path.iterdir()) == [out]  # no partial file left behind


@pytest.mark.parametrize("options", [FAST, dict(gpu=False), dict(mode="balanced")])
def test_same_input_gives_same_frames(shaky_clip, tmp_path, options):
    a, b = tmp_path / "a.mkv", tmp_path / "b.mkv"
    stabilize(shaky_clip, a, **options)
    stabilize(shaky_clip, b, **options)
    assert all(np.array_equal(x, y) for x, y in zip(read(a)[1], read(b)[1], strict=True))


@pytest.mark.parametrize("suffix,audio", [
    (".mov", ("-c:a", "pcm_s16le")), (".mkv", ("-c:a", "flac")),
    (".avi", ("-c:a", "libmp3lame")), (".mp4", None)])
@pytest.mark.parametrize("gpu", [False, True])
def test_formats(shaky_frames, tmp_path, suffix, audio, gpu):
    src, out = tmp_path / f"in{suffix}", tmp_path / f"out{suffix}"
    write_clip(src, shaky_frames[:30], fps="30000/1001", audio=audio)
    result = stabilize(src, out, gpu=gpu)
    assert result.fallback is None
    info, frames, timing = read(out)
    assert len(frames) == 30 and timing.rate == Fraction(30000, 1001)
    assert info.has_audio == bool(audio)
    assert result.audio == ("copied" if audio else "none")


def test_audio_is_converted_when_the_container_refuses_it(shaky_frames, tmp_path):
    src, out = tmp_path / "in.mov", tmp_path / "out.avi"
    write_clip(src, shaky_frames[:20], audio=("-c:a", "alac"))
    result = stabilize(src, out, **FAST)
    assert result.audio in ("copied", "re-encoded")
    run_ffmpeg("-i", out, "-map", "0:a", "-f", "null", "-")  # must be playable
    assert media.probe(out).has_audio


def test_variable_frame_rate_timestamps_survive(shaky_frames, tmp_path):
    src, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    write_clip(src, shaky_frames[:40],
               extra=("-vf", "settb=1/15360,setpts='(N+0.4*mod(N,3)+if(gt(N,20),5,0))/30/TB'",
                      "-fps_mode", "passthrough", "-enc_time_base", "1:15360", "-t", "10"))
    before, after = read(src)[2], read(stabilize(src, out, **FAST).output)[2]
    assert before.rate is None and after.rate is None
    assert np.allclose(before.seconds, after.seconds, atol=0.001)


def test_late_video_stays_in_sync(shaky_frames, tmp_path):
    plain, src, out = (tmp_path / x for x in ("plain.mkv", "in.mkv", "out.mkv"))
    write_clip(plain, shaky_frames[:30])
    run_ffmpeg("-i", plain, "-itsoffset", "0.5", "-i", plain, "-map", "0:a", "-map", "1:v",
               "-c", "copy", src)
    first = read(src)[2].seconds[0]
    assert first > 0.4
    stabilize(src, out, **FAST)
    assert read(out)[2].seconds[0] == pytest.approx(first, abs=0.03)


def test_phone_rotation_is_applied(shaky_clip, tmp_path):
    src, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    run_ffmpeg("-display_rotation", "90", "-i", shaky_clip, "-c", "copy", src)
    stabilize(src, out, **FAST)
    info, frames, _ = read(out)
    assert (info.width, info.height) == (360, 640)
    assert "displaymatrix" not in subprocess.run([media.ffmpeg_exe(), "-i", str(out)],
                                            capture_output=True, text=True).stderr
    original = read(src)[1][45].astype(float)
    assert np.corrcoef(original.ravel(), frames[45].ravel())[0, 1] > 0.3  # same way up


def test_colour_tags_and_levels(shaky_frames, tmp_path):
    src, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    write_clip(src, shaky_frames[:10], extra=(
        "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709"))
    stabilize(src, out, strength=0, **FAST)
    a, b = read(src), read(out)
    assert a[0].colour and a[0].colour == b[0].colour
    assert np.abs(a[1][5].astype(int) - b[1][5]).mean() < 3


def test_command_line(shaky_clip, tmp_path, capsys):
    out = tmp_path / "out.mp4"
    args = [str(shaky_clip), "-o", str(out), "--preset", "ultrafast"]
    assert main(args) == 0
    assert re.search(r"Crop +\d", capsys.readouterr().out)
    before = out.read_bytes()
    assert main(args) == 1 and "already exists" in capsys.readouterr().err
    assert out.read_bytes() == before
    assert main([*args, "--force"]) == 0


def test_clear_errors(shaky_clip, tmp_path, capsys):
    bad = tmp_path / "notes.mp4"
    bad.write_text("not a video")
    for args, message in (([str(bad)], "Cannot read"),
                          ([str(tmp_path / "none.mp4")], "not found"),
                          ([str(shaky_clip), "-o", str(shaky_clip), "-f"], "replace the input"),
                          ([str(shaky_clip), "-o", str(tmp_path / "x.gif")], "must end in")):
        assert main(args) == 1
        assert message in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [bad]


@pytest.mark.parametrize("name,high", [("yuv420p", False), ("nv12", False), ("yuvj420p", False),
                                       ("yuv420p10le", True), ("p010le", True)])
def test_bit_depth_detection(name, high):
    assert media.VideoInfo(None, 64, 64, Fraction(1), name).high_bit_depth is high


def test_unsuitable_system_ffmpeg_is_not_used(monkeypatch):
    # An old FFmpeg rejects "-fps_mode"; Python rejects it just the same.
    monkeypatch.setattr(media.shutil, "which", lambda name: sys.executable)
    media.ffmpeg_exe.cache_clear()
    try:
        assert media.ffmpeg_exe() != sys.executable
    finally:
        media.ffmpeg_exe.cache_clear()
