"""Does each part of Quality mode help? Tested on 3D scenes with known shake.

Usage: python benchmarks/compare_quality.py [seeds]

Points are followed from each clean frame (no shake, no rolling shutter) to the output frame,
and averaged in a 4 x 3 grid. The score is the part of their error faster than 0.7 Hz, in
pixels at 1080p, over the whole grid, so shake or wobble in one corner counts too.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import scenes3d
from scenarios import FPS
from scenes3d import H, W
from video_stabilizer import local, metrics, motion, path, warp

SCALE = 1080 / H
VARIANTS = {"Balanced": None,
            "+ shutter": dict(homography=False, mesh=False),
            "+ homography": dict(shutter=False, mesh=False),
            "+ mesh": dict(shutter=False, homography=False),
            "Quality (all)": {}}


def score(clean, output):
    lk = dict(winSize=(21, 21), maxLevel=4)
    zooms, pairs = [], []
    for a, b in zip(clean, output, strict=True):
        p = motion.detect(a)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - p).max(1) < 0.7)
        p, q = p[good], q[good]
        if len(p) < 12:  # nothing to follow here; the gap is filled from its neighbours
            pairs.append((p[:0], q[:0]))
            continue
        m, _ = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=3)
        zooms.append(np.hypot(m[0, 0], m[1, 0]))
        pairs.append((p, q))
    zoom = np.median(zooms)
    centre = np.array([(W - 1) / 2, (H - 1) / 2])
    cells = np.full((len(clean), 12, 2), np.nan)
    for t, (p, q) in enumerate(pairs):
        e = (q - centre) / zoom - (p - centre)
        c = (p[:, 0] * 4 // W + 4 * (p[:, 1] * 3 // H)).astype(int)
        for k in range(12):
            if (c == k).sum() >= 4:
                cells[t, k] = np.median(e[c == k], axis=0)
    rows = []
    t = np.arange(len(clean))
    for k in range(12):
        ok = np.isfinite(cells[:, k, 0])
        if ok.mean() > 0.7:
            x = np.stack([np.interp(t, t[ok], cells[ok, k, i]) for i in (0, 1)], 1)
            rows.append(metrics.high_pass(x, FPS)[5:-5] * SCALE)
    return metrics.rms(np.concatenate(rows))


def render(frames, plan, mesh):
    uv = np.full((H // 2, W), 128, np.uint8)
    r = motion.half_diagonal(W, H)
    for t, f in enumerate(frames):
        m = path.output_matrix(plan.corrections[t], plan.zoom, W, H)
        nv12 = np.concatenate([f, uv])
        yield (warp.warp(nv12, m) if mesh is None else warp.warp_mesh(nv12, m, mesh[t] * r))[0]


def case(job):
    name, seed = job
    cv2.setNumThreads(1)
    clean, shaky = scenes3d.film(name, seed)
    matches = []
    track = motion.analyse(shaky, workers=2, matches=matches)
    rows, notes = {"Original": score(clean, shaky)}, {}
    for label, options in VARIANTS.items():
        if options is None:
            plan, mesh = path.plan(track, FPS, W, H), None
        else:
            m = local.measure(track, matches, W, H, **options)
            mesh, border = local.corrections(m, FPS, 50, W, H)
            plan = path.plan(m.track, FPS, W, H, border=border)
            if label.startswith("Q"):
                notes = dict(readout=round(m.readout, 2), axis=m.axis, homographies=m.homographies,
                             crop=round(plan.crop_percent, 1))
        rows[label] = score(clean, render(shaky, plan, mesh))
    return name, seed, rows, notes


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    jobs = [(n, s) for s in range(seeds) for n in scenes3d.ALL]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(case, jobs))
    methods = list(results[0][2])
    print("| Remaining shake, px | " + " | ".join(methods) + " |\n|---" + "|---" * len(methods) + "|")
    for n in scenes3d.ALL:
        row = [np.mean([r[2][m] for r in results if r[0] == n]) for m in methods]
        print(f"| {n} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
    for r in results:
        print(r[0], r[1], r[3])
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    (out / "compare_quality.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
