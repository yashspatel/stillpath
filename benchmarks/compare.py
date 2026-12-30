"""Compare smoothing methods on clips whose true camera path is known.

Usage: python benchmarks/compare.py

Every method gets the same clip, cutoff and crop limit. Each output frame is registered
against the clean frame that has no shake, which works for any tool, including FFmpeg's
vidstab. Two errors are reported, in pixels at 1080p:

  shake: error faster than 0.7 Hz, which the viewer sees as shaking
  path:  all error, including lag and drift away from the intended path
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import baselines
import scenarios
from video_stabilizer import media, metrics, motion, path

W, H = 640, 360
TO_1080P = motion.half_diagonal(1920, 1080)
EDGE = 5  # frames ignored at each end
SEEDS = range(2)
OUT = Path(__file__).parent / "out"


def texture(seed, w, h):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 20, np.float32)
    for cell, amp in ((90, 90), (19, 60), (5, 45)):
        small = rng.random((h // cell + 2, w // cell + 2), np.float32)
        img += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(img, 0, 255).astype(np.uint8)


def film(name, seed, intended, shake):
    """Return clean and shaky frames. Shake acts on the finished view, as rotation does."""
    sw, sh = 1800, 760
    centre = np.array([[1, 0, (W - sw) / 2], [0, 1, (H - sh) / 2], [0, 0, 1.0]])
    layers = [(texture(seed, sw, sh), 1.0, None)]
    if name.startswith("Orbit"):  # a near object that moves against the background
        mask = np.zeros((sh, sw), np.float32)
        cv2.ellipse(mask, (sw // 2, sh // 2 + 27), (180, 87), 0, 0, 360, 1, -1, cv2.LINE_AA)
        layers.append((texture(seed + 99, sw, sh), -0.15, mask))
    rng = np.random.default_rng(seed + 5)
    clean, shaky = [], []
    for p, s in zip(intended, shake):
        views = []
        for extra in (np.eye(3), motion.to_matrix(s, W, H)):
            img = None
            for tex, speed, mask in layers:
                pose = p * [speed, 1, 1, 1]
                m = (extra @ motion.to_matrix(pose, W, H) @ centre)[:2]
                f = cv2.warpAffine(tex, m, (W, H), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT).astype(np.float32)
                if mask is None:
                    img = f
                else:
                    a = cv2.warpAffine(mask, m, (W, H), flags=cv2.INTER_LINEAR)
                    img = img * (1 - a) + f * a
            views.append(img)
        clean.append(views[0].astype(np.uint8))
        noisy = views[1] + rng.normal(0, 3, (H, W)).astype(np.float32)
        shaky.append(np.clip(noisy, 0, 255).astype(np.uint8))
    return clean, shaky


def apply(frames, plan):
    for f, d in zip(frames, plan.corrections):
        m = path.output_matrix(d, plan.zoom, W, H)[:2]
        yield cv2.warpAffine(f, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def vidstab(frames):
    """FFmpeg's stabilizer with one automatic fixed zoom, like ours, but it has no crop
    limit. Returned at its default smoothing and at a stronger setting.

    Its default path optimiser is not used: with automatic zoom it ignored `smoothing`
    and removed intentional pans on these clips, so the Gaussian mode is fairer to it."""
    raw = ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "30", "-i", "-"]
    data = b"".join(f.tobytes() for f in frames)
    with tempfile.TemporaryDirectory() as d:
        def run(vf, *tail):
            p = subprocess.run([media.ffmpeg_exe(), "-v", "error", *raw, "-vf", vf, *tail],
                               input=data, capture_output=True, cwd=d)
            if p.returncode:
                raise RuntimeError(p.stderr.decode(errors="replace"))
            return p.stdout
        run("format=yuv420p,vidstabdetect=result=t.trf", "-f", "null", "-")
        result = {}
        for smoothing in (10, 30):
            out = run(f"format=yuv420p,vidstabtransform=input=t.trf:smoothing={smoothing}"
                      ":optzoom=1:optalgo=gauss,format=gray", "-f", "rawvideo", "-")
            result[f"vidstab {smoothing}"] = np.frombuffer(out, np.uint8).reshape(-1, H, W)
    return result


def score(clean, output):
    """Register output frames to the clean ones and measure the remaining error."""
    e, lost = [], 0
    for a, b in zip(clean, output, strict=True):
        params, _ = motion.estimate_pair(a, b)
        lost += params is None
        e.append(np.full(4, np.nan) if params is None else params)
    e = np.array(e)
    t = np.arange(len(e))
    for k in range(4):
        ok = np.isfinite(e[:, k])
        e[:, k] = np.interp(t, t[ok], e[ok, k])
    zoom = np.exp(np.median(e[:, 3]))
    e = (e - np.median(e, axis=0)) * TO_1080P
    e[:, :2] /= zoom  # do not charge a method for magnifying its own error
    fast = metrics.high_pass(e, scenarios.FPS)[EDGE:-EDGE]
    return {"shake": metrics.rms(fast), "path": metrics.rms(e[EDGE:-EDGE]),
            "crop": 100 * (1 - 1 / zoom), "lost": lost}


def case(job):
    name, seed = job
    cv2.setNumThreads(1)  # cases run side by side
    clean, shaky = film(name, seed, *scenarios.make(name, seed))
    steps = motion.analyse(shaky, workers=2).steps
    plans = {"Ours": baselines.our_plan(steps, scenarios.FPS, W, H)}
    for label, f in baselines.FILTERS.items():
        plans[label] = baselines.filter_plan(f, steps, scenarios.FPS, W, H)
    rows = {"Original": score(clean, shaky)}
    for label, p in plans.items():
        rows[label] = score(clean, apply(shaky, p)) | {"crop": p.crop_percent}
    for label, frames in vidstab(shaky).items():
        rows[label] = score(clean, frames)
    return name, seed, rows


def main():
    jobs = [(n, s) for s in SEEDS for n in scenarios.ALL]
    if len(sys.argv) > 1:
        jobs = [j for j in jobs if j[0] == sys.argv[1]]
    results = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(case, jobs):
            results.append(r)
            print(f"done {r[0]} #{r[1]}", file=sys.stderr, flush=True)
    show(results)
    OUT.mkdir(exist_ok=True)
    (OUT / "compare.json").write_text(json.dumps(results, indent=1))


def show(results):
    methods = list(results[0][2])
    for key, title in (("shake", "Remaining shake, px"), ("path", "Path error, px"),
                       ("crop", "Crop, %")):
        print(f"\n| {title} | " + " | ".join(methods) + " |\n|---" * 1 + "|---" * len(methods) + "|")
        table = []
        for n in dict.fromkeys(r[0] for r in results):
            row = [np.mean([r[2][m][key] for r in results if r[0] == n]) for m in methods]
            table.append(row)
            print(f"| {n} | " + " | ".join(f"{x:.1f}" for x in row) + " |")
        print("| **Mean** | " + " | ".join(f"{x:.1f}" for x in np.mean(table, axis=0)) + " |")
    print("\nFrames that could not be scored:",
          {m: sum(r[2][m]["lost"] for r in results) for m in methods})


if __name__ == "__main__":
    main()
