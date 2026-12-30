"""Find out what this computer can really do.

Nothing is assumed from hardware names. Every option runs a short test job, and anything
that fails is not used. Speed is only compared where the output is identical either way.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DECODE_TEST_SECONDS = 30  # shorter videos are not worth testing decoders for
_DECODE_FRAMES = 60


@dataclass(frozen=True)
class Encoder:
    """FFmpeg arguments for one H.264 encoder."""
    name: str
    options: tuple[str, ...]
    device: tuple[str, ...] = ()  # goes before the inputs
    filter: str = ""  # added to the video filters
    pixel_format: str | None = "nv12"

    @property
    def hardware(self) -> bool:
        return self.name != "libx264"


def software_encoder(crf: int, preset: str) -> Encoder:
    return Encoder("libx264", ("-preset", preset, "-crf", str(crf)), pixel_format="yuv420p")


def hardware_encoders(crf: int) -> list[Encoder]:
    """Candidates for this system. Quality is set to look like x264 at the same CRF.

    Only the Intel setting has been measured; the others use each encoder's nearest
    constant-quality mode and are experimental.
    """
    q = str(max(1, crf - 2))
    if sys.platform == "darwin":
        level = str(int(np.clip(100 - 2 * crf, 1, 100)))
        return [Encoder("h264_videotoolbox", ("-q:v", level))]
    found = [
        Encoder("h264_nvenc", ("-preset", "p4", "-rc", "vbr", "-cq", q, "-b:v", "0")),
        Encoder("h264_qsv", ("-global_quality", q)),
        Encoder("h264_amf", ("-quality", "balanced", "-rc", "cqp", "-qp_i", q, "-qp_p", q)),
    ]
    if sys.platform.startswith("linux"):
        found.append(Encoder("h264_vaapi", ("-rc_mode", "CQP", "-qp", q),
                             ("-vaapi_device", "/dev/dri/renderD128"),
                             "format=nv12,hwupload", None))
    return found


def encoder_works(encoder: Encoder, width: int, height: int) -> bool:
    """Encode a few frames at the real size, then decode them again."""
    from .media import encoder_args, ffmpeg_exe
    before, after = encoder_args(encoder)
    frames = 8
    with tempfile.TemporaryDirectory() as d:
        file = str(Path(d) / "test.mkv")
        try:
            p = subprocess.run(
                [ffmpeg_exe(), "-v", "error", "-nostdin", *before, "-f", "lavfi", "-i",
                 f"testsrc2=size={width}x{height}:rate=30", "-frames:v", str(frames),
                 *after, file], capture_output=True, timeout=20)
            if p.returncode:
                return False
            p = subprocess.run(
                [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", file, "-vf", "scale=16:16",
                 "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True, timeout=20)
        except (subprocess.TimeoutExpired, OSError):
            return False
    return p.returncode == 0 and len(p.stdout) == frames * 256


def choose_encoder(width: int, height: int, crf: int, fallback_preset: str) -> Encoder:
    for candidate in hardware_encoders(crf):
        if encoder_works(candidate, width, height):
            return candidate
    return software_encoder(crf, fallback_preset)


def choose_decoder(info) -> tuple[str, ...]:
    """Hardware decoding only if it is clearly faster and gives identical frames."""
    from .media import FrameReader
    if not info.duration or info.duration < DECODE_TEST_SECONDS:
        return ()

    def test(options):
        start = time.perf_counter()
        with FrameReader(info, "nv12", decoder=options, limit=_DECODE_FRAMES) as reader:
            last = None
            for last in reader:
                pass
        return time.perf_counter() - start, last

    try:
        plain, expected = test(())
        fast, got = test(("-hwaccel", "auto"))
    except (RuntimeError, OSError):
        return ()
    if fast < 0.9 * plain and got is not None and np.array_equal(expected, got):
        return ("-hwaccel", "auto")
    return ()
