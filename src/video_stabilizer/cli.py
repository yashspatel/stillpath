"""Command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, metrics
from .media import MediaError
from .path import DEFAULT_CROP
from .pipeline import MODES, stabilize

PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower")


def _number(low: float, high: float, kind=float):
    def parse(text: str):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{text}' is not a valid number") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be between {low} and {high}")
        return value
    return parse


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video-stabilizer", description="Remove camera shake from a video. Works offline.")
    p.add_argument("input", type=Path, nargs="?",
                   help="video to stabilize; leave it out to open the web interface")
    p.add_argument("--port", type=_number(0, 65535, int), default=8765,
                   help="port for the web interface; default 8765")
    p.add_argument("--no-browser", action="store_true",
                   help="do not open the web interface in a browser")
    p.add_argument("-o", "--output", type=Path,
                   help="default: <input>_stabilized, next to the input")
    p.add_argument("-s", "--strength", type=_number(0, 100), default=50,
                   help="0 (none) to 100 (smoothest); default 50")
    p.add_argument("--max-crop", type=_number(0, 50), default=DEFAULT_CROP, metavar="PERCENT",
                   help="most of the width and height that may be cut away; default %(default)s")
    p.add_argument("--crf", type=_number(0, 51, int), default=18,
                   help="encoding quality, lower is better; default 18")
    p.add_argument("-m", "--mode", choices=tuple(MODES), default="balanced",
                   help="speed against quality; default balanced. quality also corrects "
                        "rolling shutter, perspective and depth, frame by frame")
    p.add_argument("--preset", choices=PRESETS,
                   help="use the software encoder at this speed instead of the mode's choice")
    p.add_argument("--no-gpu", action="store_true", help="use the CPU for everything")
    p.add_argument("-f", "--force", action="store_true", help="replace an existing output file")
    p.add_argument("--report", type=Path, metavar="FILE",
                   help="measure the result and save the figures as JSON (takes extra time)")
    p.add_argument("--version", action="version", version=__version__)
    return p


class _Progress:
    def __init__(self) -> None:
        self.stage, self.start, self.last = "", 0.0, 0.0
        self.live = sys.stderr.isatty()

    def __call__(self, stage: str, done: int, total: int | None) -> None:
        now = time.perf_counter()
        if stage != self.stage:
            self.end()
            self.stage, self.start, self.last = stage, now, 0.0
            if not self.live:
                print(f"{stage}...", file=sys.stderr)
        if not self.live or (now - self.last < 0.2 and done != total):
            return
        self.last = now
        fps = done / max(now - self.start, 1e-6)
        text = f"{stage}: {done}{f'/{total}' if total else ''} frames, {fps:.1f} fps"
        if total and fps:
            text += f", {(total - done) / fps:.0f}s left"
        print(f"\r{text:<70}", end="", file=sys.stderr, flush=True)

    def end(self) -> None:
        if self.stage and self.live:
            print(file=sys.stderr)
        self.stage = ""


def _report(result, file: Path) -> None:
    print("Measuring...", file=sys.stderr)
    m = metrics.report(result)
    file.write_text(json.dumps(m, indent=2), encoding="utf-8")
    b, a, p = m["before"], m["after"], m["performance"]
    print(f"  Shake   {b['shake_px']:.2f} -> {a['shake_px']:.2f} px")
    print(f"  Jerk    {b['jerk_px']:.2f} -> {a['jerk_px']:.2f} px per frame")
    print(f"  Usage   CPU {p['cpu_percent']:.0f}%, peak RAM {p['peak_ram_mb']:.0f} MB")
    print(f"Report saved to {file}")


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if a.input is None:
        from .server import serve
        return serve(a.port, not a.no_browser)
    output = a.output or a.input.with_name(f"{a.input.stem}_stabilized{a.input.suffix}")
    progress = _Progress()
    try:
        r = stabilize(a.input, output, a.strength, a.max_crop, a.crf, a.mode, a.preset,
                      a.force, not a.no_gpu, progress)
    except (MediaError, OSError) as e:
        progress.end()
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        progress.end()
        print("Cancelled", file=sys.stderr)
        return 130
    progress.end()

    total = r.analysis_seconds + r.render_seconds
    rate = "variable" if r.timing.rate is None else "constant"
    print(f"Saved {r.output}")
    print(f"  Video   {r.info.width}x{r.info.height}, {r.frames} frames, "
          f"{r.timing.mean_fps:.3f} fps ({rate})")
    print(f"  Audio   {r.audio}")
    print(f"  Crop    {r.plan.crop_percent:.1f}% of width and height")
    print(f"  Time    {total:.1f}s ({r.frames / total:.1f} fps): analysis "
          f"{r.analysis_seconds:.1f}s, rendering {r.render_seconds:.1f}s")
    print(f"  Used    {r.decoder} decoding, {r.warp} warping, {r.encoder} encoding")
    if r.local:
        shutter = f"{r.local.readout:.2f} of a frame" if r.local.readout else "none found"
        print(f"  Local   rolling shutter {shutter}, perspective corrected in "
              f"{r.local.homographies} frames")
    if r.track.cuts:
        print(f"  Scenes  {len(r.track.cuts) + 1}, smoothed separately")
    if r.track.recovered or r.track.missing:
        print(f"  Hard frames  {r.track.recovered} recovered with ORB, "
              f"{r.track.missing} filled in from neighbours")
    if a.report:
        try:
            _report(r, a.report)
        except (MediaError, OSError) as e:
            print(f"Error: the video was saved, but the report failed: {e}", file=sys.stderr)
            return 1
    if r.fallback:
        print(f"Note: {r.fallback}", file=sys.stderr)
    if r.info.high_bit_depth:
        print(f"Warning: the source is {r.info.pixel_format}; the output is 8-bit, so HDR "
              "or smooth gradients may lose quality", file=sys.stderr)
    return 0
