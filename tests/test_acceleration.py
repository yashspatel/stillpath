"""Acceleration must never change what the user gets, only how fast."""
import threading
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest
from conftest import make_scene, write_clip

from video_stabilizer import hardware, media, pipeline
from video_stabilizer.pipeline import stabilize
from video_stabilizer.threads import WriteBehind, read_ahead
from video_stabilizer.warp import Warper, warp

MATRIX = np.array([[1.04, 0.02, -14.3], [-0.02, 1.04, -3.6], [0, 0, 1]])


def nv12(w=640, h=360):
    return make_scene(3)[:h * 3 // 2, :w].copy()


@pytest.fixture(scope="module")
def hardware_encoder():
    e = hardware.choose_encoder(640, 360, 18, "ultrafast")
    if not e.hardware:
        pytest.skip("no working hardware encoder here")
    return e


def frames_of(path):
    with media.FrameReader(media.probe(path), "gray") as r:
        return list(r), r.timing()


@pytest.mark.skipif(not cv2.ocl.haveOpenCL(), reason="no OpenCL here")
def test_opencl_matches_cpu_including_edges():
    # The second one samples exactly up to the source border, the most a plan allows.
    edge = np.array([[1, 0, 0.6], [0, 1, 0.6], [0, 0, 1.0]])
    for m in (MATRIX, edge):
        for a, b in zip(warp(nv12(), m), warp(nv12(), m, opencl=True)):
            assert cv2.absdiff(a, b).mean() < 0.5
            assert np.abs(a[:, 0].astype(int) - b[:, 0]).mean() < 1


def test_gpu_failure_falls_back_to_cpu(monkeypatch):
    w = Warper(640, 360, allow_gpu=False)
    w.opencl = True

    def broken(*_):
        raise cv2.error("lost device")
    monkeypatch.setattr("video_stabilizer.warp._warp_opencl", broken)
    got = w(nv12(), MATRIX)
    assert not w.opencl
    assert all(np.array_equal(a, b) for a, b in zip(got, warp(nv12(), MATRIX)))


def test_missing_encoder_is_rejected():
    assert not hardware.encoder_works(hardware.Encoder("h264_nothing", ()), 640, 360)


def test_encoder_failing_part_way_is_replaced(shaky_clip, tmp_path, monkeypatch):
    # Passes selection, then fails when real frames arrive.
    bad = hardware.Encoder("h264_nothing", ())
    monkeypatch.setattr(hardware, "choose_encoder", lambda *_: bad)
    out = tmp_path / "out.mp4"
    r = stabilize(shaky_clip, out)
    assert r.encoder == "libx264" and "h264_nothing failed" in r.fallback
    assert len(frames_of(out)[0]) == 90
    assert list(tmp_path.iterdir()) == [out]


def test_hardware_encoder_quality(shaky_clip, tmp_path, hardware_encoder):
    a, b = tmp_path / "hw.mp4", tmp_path / "sw.mp4"
    r = stabilize(shaky_clip, a)
    assert r.encoder == hardware_encoder.name and r.fallback is None
    assert frames_of(a)[1].rate == 30
    stabilize(shaky_clip, b, gpu=False)
    fa, fb = frames_of(a)[0], frames_of(b)[0]
    assert np.mean([cv2.PSNR(x, y) for x, y in zip(fa, fb, strict=True)]) > 35


def test_hardware_encoder_with_variable_frame_rate(shaky_frames, tmp_path, hardware_encoder):
    src, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    write_clip(src, shaky_frames[:40],
               extra=("-vf", "settb=1/15360,setpts='(N+0.4*mod(N,3)+if(gt(N,20),5,0))/30/TB'",
                      "-fps_mode", "passthrough", "-enc_time_base", "1:15360", "-t", "10"))
    r = stabilize(src, out)
    assert r.fallback is None and r.encoder == hardware_encoder.name
    assert np.allclose(frames_of(src)[1].seconds, frames_of(out)[1].seconds, atol=0.001)


@pytest.mark.parametrize("mode", pipeline.MODES)
def test_modes(shaky_clip, tmp_path, mode):
    out = tmp_path / "out.mkv"
    r = stabilize(shaky_clip, out, mode=mode)
    assert len(frames_of(out)[0]) == 90
    if mode == "quality":
        assert r.encoder == "libx264"


def test_decoder_test_keeps_frames_identical(shaky_clip):
    info = media.probe(shaky_clip)
    assert hardware.choose_decoder(info) == ()  # too short to be worth testing
    chosen = hardware.choose_decoder(replace(info, duration=60))
    with (media.FrameReader(info, "nv12") as a,
          media.FrameReader(info, "nv12", decoder=chosen) as b):
        assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_read_ahead_keeps_order_passes_errors_and_stops():
    assert list(read_ahead(range(50))) == list(range(50))

    def failing():
        yield 1
        raise ValueError("broken")
    with pytest.raises(ValueError, match="broken"):
        list(read_ahead(failing()))
    before = threading.active_count()
    items = read_ahead(iter(int, 1))  # endless
    next(items)
    items.close()
    assert threading.active_count() == before


def test_write_behind_keeps_order_and_reports_errors():
    seen = []
    with WriteBehind(seen.append) as write:
        for i in range(50):
            write(i)
    assert seen == list(range(50))

    def failing(_):
        raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        with WriteBehind(failing) as write:
            for i in range(50):
                write(i)
                time.sleep(0.001)
