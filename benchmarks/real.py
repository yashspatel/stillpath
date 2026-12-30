"""Score the modes on real clips, where the true camera path is unknown.

Usage: python benchmarks/real.py samples/nus/*.avi

Reports shake over the whole frame and in a 4 x 3 grid (pixels at 1080p), after
re-tracking each result, and the crop.
"""
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from video_stabilizer import local, media, metrics, motion, path, warp


FRAMES = 200  # from the start of each clip
MODES = {"Balanced": None, "Quality": {}}


def case(file, max_crop=path.DEFAULT_CROP):
    cv2.setNumThreads(1)
    info = media.probe(Path(file))
    w, h = info.width, info.height
    with media.FrameReader(info, "gray", limit=FRAMES) as r:
        frames = list(r)
        fps = r.timing().mean_fps

    def measure(video):
        found = []
        track = motion.analyse(video, workers=2, matches=found)
        k = 1080 / h
        return (metrics.path_metrics(track, fps, w, h)["shake_px"] * k,
                metrics.local_shake(found, track.cuts, fps, w, h) * k), track, found

    before, track, matches = measure(frames)
    rows, notes = {"Original": (*before, 0)}, ""
    uv = np.full((h // 2, w), 128, np.uint8)
    for label, options in MODES.items():
        if options is None:
            plan, mesh = path.plan(track, fps, w, h, max_crop=max_crop), None
        else:
            m = local.measure(track, matches, w, h, **options)
            mesh, border = local.corrections(m, fps, 50, w, h)
            plan = path.plan(m.track, fps, w, h, max_crop=max_crop, border=border)
            notes = f"readout {m.readout:.2f} axis {m.axis}, homographies {m.homographies}"

        def output():
            for t, f in enumerate(frames):
                a = path.output_matrix(plan.corrections[t], plan.zoom, w, h)
                f = np.concatenate([f, uv])
                yield (warp.warp(f, a) if mesh is None
                       else warp.warp_mesh(f, a, mesh[t] * motion.half_diagonal(w, h)))[0]
        got, _, _ = measure(output())
        rows[label] = (got[0] / plan.zoom, got[1] / plan.zoom, plan.crop_percent)
    return Path(file).stem, rows, f"{notes}, missing {track.missing}, cuts {len(track.cuts)}"


if __name__ == "__main__":
    args = sys.argv[1:]
    crop = float(args.pop(0)) if args[0].isdigit() else path.DEFAULT_CROP
    files = [f for a in args for f in sorted(glob.glob(a))]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(case, files, [crop] * len(files)))
    names = list(results[0][1])
    for i, title in enumerate(("Whole-frame shake", "Regional shake", "Crop %")):
        print(f"\n| {title} | " + " | ".join(names) + " |\n|---" + "|---" * len(names) + "|")
        for clip, rows, _ in results:
            print(f"| {clip} | " + " | ".join(f"{rows[n][i]:.1f}" for n in names) + " |")
    for clip, _, note in results:
        print(clip, note)
