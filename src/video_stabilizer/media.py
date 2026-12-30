"""Video and audio input/output through the FFmpeg command-line program.

Frames travel over pipes. Audio is never decoded here: it is copied from the source
file when the output is written, and re-encoded only if the container refuses it.
"""
from __future__ import annotations

import io
import re
import shutil
import struct
import subprocess
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np

from .hardware import Encoder

# Constant frame rate is assumed when every timestamp is within this many seconds of an
# even grid. Matroska rounds timestamps to 1 ms, so the limit must be a little above that.
CFR_TOLERANCE = 0.002

_FRAME = re.compile(r"\] n:\s*\d+ pts:\s*(-?\d+) ")
_TIME_BASE = re.compile(r"config in time_base: (\d+)/(\d+), frame_rate: (\d+)/(\d+)")


class MediaError(RuntimeError):
    """A file could not be read or written."""


class EncodeError(MediaError):
    """The encoder failed; another encoder may still work."""


def _ffmpeg_suits(exe: str) -> bool:
    """Versions before 5.1 lack an option we need, and some builds have no H.264 encoder."""
    try:
        return subprocess.run(
            [exe, "-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=size=64x64:duration=0.1",
             "-fps_mode", "passthrough", "-c:v", "libx264", "-f", "null", "-"],
            capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    """Prefer an FFmpeg already on the system if it can do the job, else the one from pip."""
    found = shutil.which("ffmpeg")
    if found and _ffmpeg_suits(found):
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int  # as displayed: rotation is already applied
    height: int
    sar: Fraction  # sample (pixel) aspect ratio
    pixel_format: str
    colour: dict[str, str] = field(default_factory=dict)
    has_audio: bool = False
    duration: float | None = None
    declared_fps: float | None = None

    @property
    def frame_estimate(self) -> int | None:
        """Roughly how many frames to expect; the exact number is known after pass 1."""
        if self.duration and self.declared_fps:
            return max(1, round(self.duration * self.declared_fps))
        return None

    @property
    def high_bit_depth(self) -> bool:
        return bool(re.search(r"(p0?|gray)1[0246](le|be)$", self.pixel_format))


@dataclass(frozen=True)
class Timing:
    """When each frame is shown. `rate` is None for variable-frame-rate video."""
    seconds: np.ndarray
    rate: Fraction | None

    @property
    def mean_fps(self) -> float:
        if self.rate:
            return float(self.rate)
        return (len(self.seconds) - 1) / float(self.seconds[-1] - self.seconds[0])


def _tail(text: str) -> str:
    lines = [x for x in text.strip().splitlines() if x.strip()]
    return "\n".join(lines[-3:]) or "FFmpeg gave no reason"


def probe(path: Path) -> VideoInfo:
    """Decode one frame to learn the real size, pixel format and colour tags."""
    if not path.is_file():
        raise MediaError(f"File not found: {path}")
    p = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path), "-map", "0:v:0",
         "-vf", "showinfo=checksum=0", "-frames:v", "1", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = p.stderr
    frame = re.search(r"\] n:\s*0 .*?fmt:(\S+) .*?sar:(\d+)/(\d+) s:(\d+)x(\d+)", log)
    if p.returncode or not frame:
        raise MediaError(f"Cannot read a video stream from {path.name}:\n{_tail(log)}")
    fmt, num, den, w, h = frame.groups()
    colour = {k: v for k, v in re.findall(r"color_(range|space|primaries|trc):(\S+)", log)
              if v not in ("unknown", "reserved", "unspecified")}
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", log)
    source = log.split("Output #0")[0]
    base = _TIME_BASE.search(log)
    rate = int(base[3]) / int(base[4]) if base and int(base[4]) else None
    w, h = int(w) // 2 * 2, int(h) // 2 * 2  # 4:2:0 video needs even dimensions
    if min(w, h) < 64:
        raise MediaError(f"Video is too small to stabilize ({w}x{h})")
    return VideoInfo(
        path=path, width=w, height=h,
        sar=Fraction(int(num), int(den)) if int(num) and int(den) else Fraction(1),
        pixel_format=fmt, colour=colour,
        has_audio=bool(re.search(r"Stream #0:\d+.*: Audio:", source)),
        duration=int(dur[1]) * 3600 + int(dur[2]) * 60 + float(dur[3]) if dur else None,
        declared_fps=rate or None)


class FrameReader:
    """Iterate over decoded frames. Timestamps are available after the last one."""

    def __init__(self, info: VideoInfo, pixel_format: str, size: tuple[int, int] | None = None,
                 decoder: tuple[str, ...] = (), limit: int | None = None):
        w, h = size or (info.width, info.height)
        self._shape = (h, w) if pixel_format == "gray" else (h * 3 // 2, w)
        self._avi = info.path.suffix.lower() == ".avi"
        self._pts: list[int] = []
        self._time_base = Fraction(0)
        self._declared: Fraction | None = None
        self._log: deque[str] = deque(maxlen=40)
        filters = ["showinfo=checksum=0", f"crop={info.width}:{info.height}:0:0"]
        if size:
            filters.append(f"scale={w}:{h}:flags=area")
        filters.append(f"format={pixel_format}")
        self._proc = subprocess.Popen(
            [ffmpeg_exe(), "-hide_banner", "-nostdin", "-nostats", *decoder, "-i", str(info.path),
             "-map", "0:v:0", "-vf", ",".join(filters), "-fps_mode", "passthrough",
             *(["-frames:v", str(limit)] if limit else []), "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._thread = threading.Thread(target=self._read_log, daemon=True)
        self._thread.start()

    def _read_log(self) -> None:
        for raw in io.BufferedReader(self._proc.stderr):
            line = raw.decode("utf-8", "replace")
            if m := _FRAME.search(line):
                self._pts.append(int(m[1]))
            elif m := _TIME_BASE.search(line):
                self._time_base = Fraction(int(m[1]), int(m[2]))
                if int(m[3]) and int(m[4]):
                    self._declared = Fraction(int(m[3]), int(m[4]))
            elif "showinfo" not in line:
                self._log.append(line)

    def __iter__(self) -> Iterator[np.ndarray]:
        n = self._shape[0] * self._shape[1]
        while True:
            frame = np.empty(n, np.uint8)
            view, got = memoryview(frame), 0
            while got < n and (k := self._proc.stdout.readinto(view[got:])):
                got += k
            if got < n:
                break
            yield frame.reshape(self._shape)
        self._thread.join()
        if self._proc.wait():
            raise MediaError(f"Decoding failed:\n{_tail(''.join(self._log))}")

    def timing(self) -> Timing:
        # AVI counts frames instead of storing times, and its first frame can be off by one.
        slack = 0.75 / float(self._declared) if self._avi and self._declared else CFR_TOLERANCE
        return make_timing([float(p * self._time_base) for p in self._pts],
                           self._declared, slack)

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()
        self._thread.join()
        self._proc.stdout.close()
        self._proc.stderr.close()

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *_) -> None:
        self.close()


def make_timing(seconds: list[float], declared: Fraction | None = None,
                tolerance: float = CFR_TOLERANCE) -> Timing:
    """Decide between an exact constant rate and individual timestamps.

    The rate declared by the file is tried first: on short clips the timestamps alone
    cannot tell 30 from 29.97 fps.
    """
    t = np.asarray(seconds, float)
    if len(t) < 2:
        return Timing(t, declared or Fraction(30))
    if np.any(np.diff(t) <= 0):
        raise MediaError("The video's timestamps are not in increasing order")
    fps = (len(t) - 1) / (t[-1] - t[0])
    for rate in (declared or Fraction(0), Fraction(round(fps)), Fraction(round(fps * 1.001) * 1000, 1001),
                 Fraction(fps).limit_denominator(1001)):
        if rate <= 0:
            continue
        error = t - t[0] - np.arange(len(t)) / float(rate)
        if np.ptp(error) <= 2 * tolerance:
            return Timing(t, rate)
    return Timing(t, None)


# --- Matroska wrapper: raw video over a pipe has no timestamps, so variable-frame-rate
# frames are wrapped in the smallest valid Matroska stream, which does. ---

def _element(tag: int, payload: bytes) -> bytes:
    return (tag.to_bytes((tag.bit_length() + 7) // 8, "big")
            + (len(payload) | 1 << 56).to_bytes(8, "big") + payload)


def _uint(tag: int, value: int) -> bytes:
    return _element(tag, value.to_bytes(8, "big"))


def _matroska_header(w: int, h: int, fps: float) -> bytes:
    ebml = _element(0x1A45DFA3, _uint(0x4286, 1) + _uint(0x42F7, 1) + _uint(0x42F2, 4)
                    + _uint(0x42F3, 8) + _element(0x4282, b"matroska")
                    + _uint(0x4287, 4) + _uint(0x4285, 2))
    segment = bytes.fromhex("18538067") + b"\x01" + b"\xff" * 7  # unknown length
    info = _element(0x1549A966, _uint(0x2AD7B1, 1000))  # one tick = 1 microsecond
    video = _element(0xE0, _uint(0xB0, w) + _uint(0xBA, h) + _element(0x2EB524, b"NV12"))
    track = _element(0xAE, _uint(0xD7, 1) + _uint(0x73C5, 1) + _uint(0x83, 1)
                     + _uint(0x23E383, round(1e9 / fps))  # hardware encoders need a typical rate
                     + _element(0x86, b"V_UNCOMPRESSED") + video)
    return ebml + segment + info + _element(0x1654AE6B, track)


def _matroska_frame_header(microseconds: int, duration: int, size: int) -> bytes:
    """One cluster per frame. The duration matters: MP4 drops a last frame without one."""
    def opening(tag: str, length: int) -> bytes:
        return bytes.fromhex(tag) + (length | 1 << 56).to_bytes(8, "big")

    block = struct.pack(">BhB", 0x81, 0, 0)
    inner = _uint(0x9B, duration) + opening("A1", len(block) + size) + block
    group = opening("A0", len(inner) + size) + inner
    stamp = _uint(0xE7, microseconds)
    return opening("1F43B675", len(stamp) + len(group) + size) + stamp + group


def _audio_can_be_copied(info: VideoInfo, output: Path) -> bool:
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run(
            [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(info.path), "-map", "0:a",
             "-c", "copy", "-t", "1", str(Path(d) / f"test{output.suffix}")],
            capture_output=True)
    return p.returncode == 0


def encoder_args(encoder: Encoder, *filters: str) -> tuple[list[str], list[str]]:
    """FFmpeg arguments that go before the inputs and after them."""
    chain = [f for f in (*filters, encoder.filter) if f]
    return list(encoder.device), [
        *(["-vf", ",".join(chain)] if chain else []),
        "-c:v", encoder.name, *encoder.options,
        *(["-pix_fmt", encoder.pixel_format] if encoder.pixel_format else [])]


class VideoWriter:
    """Encode NV12 frames to H.264 and add the source file's audio and metadata."""

    def __init__(self, info: VideoInfo, timing: Timing, output: Path,
                 encoder: Encoder):
        self._variable = timing.rate is None
        # Microseconds, plus an end time that repeats the last interval.
        ticks = np.round((timing.seconds - timing.seconds[0]) * 1e6)
        self._ticks = np.append(ticks, 2 * ticks[-1] - ticks[-2] if len(ticks) > 1 else 0)
        self._count = 0
        size = f"{info.width}x{info.height}"
        if self._variable:
            source = ["-f", "matroska", "-probesize", "32", "-analyzeduration", "0"]
        else:
            source = ["-f", "rawvideo", "-pixel_format", "nv12", "-video_size", size,
                      "-framerate", str(timing.rate)]
        tags = []
        names = {"range": "color_range", "space": "colorspace",
                 "primaries": "color_primaries", "trc": "color_trc"}
        for key, value in info.colour.items():
            tags += [f"-{names[key]}", value]
        before, after = encoder_args(
            encoder, f"setsar={info.sar.numerator}/{info.sar.denominator}")
        # Colour tags are given on both sides so that they are recorded, not converted.
        cmd = [ffmpeg_exe(), "-v", "error", "-nostdin", "-y", *before,
               "-itsoffset", f"{timing.seconds[0]:.6f}", *source, *tags, "-i", "-",
               "-i", str(info.path), "-map", "0:v:0", "-map", "1:a?",
               "-map_metadata", "1", "-map_chapters", "1",
               *after, *tags]
        if self._variable:
            cmd += ["-fps_mode", "passthrough", "-enc_time_base", "1:90000"]
            if encoder.hardware:
                # Intel's encoder mixes up irregular timestamps when it reorders frames.
                cmd += ["-bf", "0"]
        self.audio = "none"
        if info.has_audio:
            copy = _audio_can_be_copied(info, output)
            self.audio = "copied" if copy else "re-encoded"
            if copy:
                cmd += ["-c:a", "copy"]
            elif output.suffix.lower() == ".avi":
                cmd += ["-c:a", "libmp3lame", "-q:a", "0"]
            else:
                cmd += ["-c:a", "aac", "-b:a", "256k"]
        if output.suffix.lower() in (".mp4", ".mov", ".m4v"):
            cmd += ["-movflags", "+faststart"]
            if self._variable:
                cmd += ["-video_track_timescale", "90000"]
        self._errors = tempfile.TemporaryFile()
        self._proc = subprocess.Popen([*cmd, str(output)], stdin=subprocess.PIPE,
                                      stderr=self._errors)
        if self._variable:
            self._write(_matroska_header(info.width, info.height, timing.mean_fps))

    def _write(self, data) -> None:
        try:
            self._proc.stdin.write(data)
        except OSError:
            raise EncodeError(f"Encoding failed:\n{self._reason()}") from None

    def _reason(self) -> str:
        self._proc.wait()
        self._errors.seek(0)
        return _tail(self._errors.read().decode("utf-8", "replace"))

    def write(self, luma: np.ndarray, chroma: np.ndarray) -> None:
        if self._variable:
            ticks, i = self._ticks, self._count
            self._write(_matroska_frame_header(int(ticks[i]), int(ticks[i + 1] - ticks[i]),
                                               luma.nbytes + chroma.nbytes))
        self._write(np.ascontiguousarray(luma).data)
        self._write(np.ascontiguousarray(chroma).data)
        self._count += 1

    def finish(self) -> None:
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        if self._proc.wait():
            raise EncodeError(f"Encoding failed:\n{self._reason()}")

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        self._errors.close()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *_) -> None:
        self.close()
