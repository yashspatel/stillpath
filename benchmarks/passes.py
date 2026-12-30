"""Step 1 benchmark: tune tracking against known motion, then time both passes.

Usage: python benchmarks/passes.py [1080|2160]   (run primitives.py first)
"""
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import cv2
import imageio_ffmpeg
import numpy as np

FF = imageio_ffmpeg.get_ffmpeg_exe()
OUT = Path(__file__).parent / "out"
H = int(sys.argv[1]) if len(sys.argv) > 1 else 1080
W = H * 16 // 9
AW, AH = 960, 540
clip = OUT / f"synthetic_{H}.mp4"


def frames(args, size):
    p = subprocess.Popen([FF, "-v", "error", "-i", str(clip), *args, "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE, bufsize=size)
    while len(b := p.stdout.read(size)) == size:
        yield np.frombuffer(b, np.uint8)
    p.wait()


def grey():
    for b in frames(["-vf", f"scale={AW}:{AH}:flags=area,format=gray"], AW * AH):
        yield b.reshape(AH, AW)


def true_pose(i):
    """Scene -> frame transform used by primitives.make_clip, in analysis pixels."""
    a = 0.01 * np.sin(i * 1.1)
    m = np.array([[np.cos(a), -np.sin(a), 25 * np.sin(i * 0.9) + i * 0.4 - 160],
                  [np.sin(a), np.cos(a), 20 * np.cos(i * 1.3) - 160], [0, 0, 1]])
    s = AW / W
    # pixel-centre convention used by area scaling
    S = np.array([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1]])
    return S @ m @ np.linalg.inv(S)


def estimator(points, win, iters, eps, back):
    lk = dict(winSize=(win, win), maxLevel=3, criteria=(3, iters, eps))

    def f(pair):
        a, b = pair
        p = cv2.goodFeaturesToTrack(a, points, 0.01, 16)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **lk)
        ok = ok.ravel().astype(bool)
        if back:
            r, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
            ok &= s2.ravel().astype(bool) & (np.abs(p - r).reshape(-1, 2).max(1) < 0.5)
        return cv2.estimateAffinePartial2D(p[ok], q[ok], method=cv2.RANSAC,
                                           ransacReprojThreshold=1.0)[0]
    return f


corners = np.array([[0, 0, 1], [AW, 0, 1], [0, AH, 1], [AW, AH, 1]], float).T
g = list(grey())[:49]
print(f"{W}x{H}\n{'tracker':<36}{'1 thread':>9}{'4 threads':>10}  mean corner error")
configs = {
    "600 pts, win 21, 30 it, two-way": (600, 21, 30, .01, True),
    "300 pts, win 21, 30 it, two-way": (300, 21, 30, .01, True),
    "300 pts, win 15, 10 it, two-way": (300, 15, 10, .03, True),
    "300 pts, win 15, 10 it, one-way": (300, 15, 10, .03, False),
}
pairs = list(zip(g, g[1:]))
for name, c in configs.items():
    est = estimator(*c)
    est(pairs[0])
    t = time.perf_counter()
    ms = [est(p) for p in pairs]
    one = len(pairs) / (time.perf_counter() - t)
    with ThreadPoolExecutor(4) as ex:
        t = time.perf_counter()
        par = list(ex.map(est, pairs))
        four = len(pairs) / (time.perf_counter() - t)
    assert all(np.array_equal(x, y) for x, y in zip(ms, par)), "threading changed the result"
    err = []
    for i, m in enumerate(ms):
        T = true_pose(i + 1) @ np.linalg.inv(true_pose(i))
        err.append(np.linalg.norm((m - T[:2]) @ corners, axis=0).mean())
    print(f"{name:<36}{one:9.1f}{four:10.1f}  {np.mean(err):.3f} px (max {np.max(err):.3f})")

# --- pass 1 end to end ---
est = estimator(*configs["300 pts, win 15, 10 it, two-way"])
t = time.perf_counter()
with ThreadPoolExecutor(4) as ex:
    futs, prev = [], None
    for f in grey():
        if prev is not None:
            futs.append(ex.submit(est, (prev, f)))
            if len(futs) > 8:
                futs[-9].result()  # bound memory
        prev = f
    [f.result() for f in futs]
n = len(futs) + 1
p1 = n / (time.perf_counter() - t)
print(f"\nPASS 1 decode + motion: {p1:.1f} fps ({n} frames)")

# --- pass 2 end to end: decode thread -> warp -> encoder thread ---
A = np.float32([[1.05, 0.01, -30], [-0.01, 1.05, -20]])
Ac = A.copy()
Ac[:, 2] /= 2


def pass2(enc, reps):
    enc_p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "nv12",
                              "-s", f"{W}x{H}", "-r", "30", "-i", "-", *enc, str(OUT / "p2.mp4")],
                             stdin=subprocess.PIPE)
    qi, qo = Queue(4), Queue(4)

    def read():
        for _ in range(reps):
            for b in frames(["-pix_fmt", "nv12"], W * H * 3 // 2):
                qi.put(b)
        qi.put(None)

    def write():
        while (x := qo.get()) is not None:
            enc_p.stdin.write(x[0].data)
            enc_p.stdin.write(x[1].data)
        enc_p.stdin.close()

    th = [threading.Thread(target=f) for f in (read, write)]
    t = time.perf_counter()
    [x.start() for x in th]
    k = 0
    while (b := qi.get()) is not None:
        y, uv = b[:W * H].reshape(H, W), b[W * H:].reshape(H // 2, W // 2, 2)
        a = cv2.warpAffine(cv2.UMat(y), A, (W, H), flags=cv2.INTER_CUBIC)
        c = cv2.warpAffine(cv2.UMat(uv), Ac, (W // 2, H // 2), flags=cv2.INTER_LINEAR)
        qo.put((a.get(), c.get()))
        k += 1
    qo.put(None)
    [x.join() for x in th]
    if enc_p.wait():
        raise RuntimeError("encoder failed")
    return k / (time.perf_counter() - t)


for name, enc in {
    "h264_qsv": ["-c:v", "h264_qsv", "-global_quality", "20"],
    "h264_qsv veryfast": ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "20"],
    "libx264 veryfast": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"],
}.items():
    p2 = pass2(enc, 2 if H <= 1080 else 1)
    print(f"PASS 2 {name:<18} {p2:6.1f} fps   both passes: {1 / (1 / p1 + 1 / p2):5.1f} fps")
