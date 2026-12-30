"""Step 1 benchmark: time each expensive building block in isolation.

Usage: python benchmarks/primitives.py [1080|2160]
Uses a synthetic textured clip with known camera shake. Stages run one at a
time so they do not compete for the CPU. Results go to benchmarks/out/.
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

FF = imageio_ffmpeg.get_ffmpeg_exe()
OUT = Path(__file__).parent / "out"
H = int(sys.argv[1]) if len(sys.argv) > 1 else 1080
W = H * 16 // 9
N = 150 if H <= 1080 else 60
AW, AH = 960, 540  # analysis size
results = {}


def report(name, fps):
    results[name] = round(fps, 1)
    print(f"{name:<44}{fps:9.1f} fps", flush=True)


def fail(name, err):
    results[name] = None
    print(f"{name:<44}   FAILED {err.strip().splitlines()[-1:]}", flush=True)


def ffmpeg(name, args, frames=N, stdin=None):
    """Time one whole FFmpeg run (includes process startup)."""
    t = time.perf_counter()
    p = subprocess.run([FF, "-v", "error", "-y", *args], input=stdin,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60)
    dt = time.perf_counter() - t
    if p.returncode:
        fail(name, p.stderr.decode(errors="replace") or "unknown")
        return False
    report(name, frames / dt)
    return True


def pipe_read(name, args, frame_bytes):
    """Time decoding with frames delivered into Python."""
    p = subprocess.Popen([FF, "-v", "error", *args, "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    buf = memoryview(bytearray(frame_bytes))
    n, t = 0, time.perf_counter()
    while True:
        got = 0
        while got < frame_bytes:
            k = p.stdout.readinto(buf[got:])
            if not k:
                break
            got += k
        if got < frame_bytes:
            break
        n += 1
    dt = time.perf_counter() - t
    err = p.stderr.read().decode(errors="replace")
    p.wait()
    if n != N:
        fail(name, err or f"got {n} of {N} frames")
    else:
        report(name, n / dt)


def loop(name, fn, count):
    """Median per-call time after warm-up."""
    for i in range(3):
        fn(i)
    ts = []
    for i in range(count):
        t = time.perf_counter()
        fn(i)
        ts.append(time.perf_counter() - t)
    report(name, 1 / statistics.median(ts))


def make_clip(path):
    rng = np.random.default_rng(0)
    pad = 160
    scene = np.zeros((H + 2 * pad, W + 2 * pad, 3), np.float32)
    for cells, amp in ((12, 90), (60, 60), (300, 40)):
        small = rng.random((cells, cells * 16 // 9, 3), np.float32)
        scene += amp * cv2.resize(small, scene.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    scene = np.clip(scene, 0, 255).astype(np.uint8)
    p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264",
                          "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    first = []
    for i in range(N):
        a = 0.01 * np.sin(i * 1.1)
        dx, dy = 25 * np.sin(i * 0.9) + i * 0.4, 20 * np.cos(i * 1.3)
        m = np.float32([[np.cos(a), -np.sin(a), dx - pad], [np.sin(a), np.cos(a), dy - pad]])
        f = cv2.warpAffine(scene, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        p.stdin.write(f.tobytes())
        if i < 8:
            first.append(f)
    p.stdin.close()
    if p.wait():
        raise RuntimeError("could not create the test clip")
    return first


OUT.mkdir(exist_ok=True)
clip = OUT / f"synthetic_{H}.mp4"
frames = make_clip(clip)
print(f"{W}x{H}, {N} frames, OpenCV {cv2.__version__}, OpenCL {cv2.ocl.haveOpenCL()}\n")

# --- decode ---
src = ["-i", str(clip)]
small = f"scale={AW}:{AH}:flags=area,format=gray"
full = W * H * 3 // 2
ffmpeg("decode software (discard)", [*src, "-f", "null", "-"])
pipe_read("decode software -> 540p grey pipe", [*src, "-vf", small], AW * AH)
pipe_read("decode d3d11va -> 540p grey pipe",
          ["-hwaccel", "d3d11va", *src, "-vf", small], AW * AH)
pipe_read("decode qsv + GPU scale -> 540p grey pipe",
          ["-hwaccel", "qsv", "-hwaccel_output_format", "qsv", *src, "-vf",
           f"vpp_qsv=w={AW}:h={AH},hwdownload,format=nv12,format=gray"], AW * AH)
pipe_read("decode software -> full NV12 pipe", [*src, "-pix_fmt", "nv12"], full)
pipe_read("decode d3d11va -> full NV12 pipe",
          ["-hwaccel", "d3d11va", *src, "-pix_fmt", "nv12"], full)

# --- encode, fed raw frames through a pipe as the real pipeline will do ---
def nv12(f):
    y = cv2.cvtColor(f, cv2.COLOR_BGR2YUV_I420)
    uv = np.stack([y[H:H + H // 4].ravel(), y[H + H // 4:].ravel()], 1).ravel()
    return y[:H], uv.reshape(H // 2, W // 2, 2)


planes = [nv12(f) for f in frames]
EN = 96 if H <= 1080 else 32
raw = b"".join(planes[i % 8][0].tobytes() + planes[i % 8][1].tobytes() for i in range(EN))
rin = ["-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{W}x{H}", "-r", "30", "-i", "-"]
for name, enc in {
    "encode libx264 veryfast": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"],
    "encode libx264 medium": ["-c:v", "libx264", "-preset", "medium", "-crf", "18"],
    "encode h264_qsv": ["-c:v", "h264_qsv", "-global_quality", "20"],
    "encode hevc_qsv": ["-c:v", "hevc_qsv", "-global_quality", "22"],
}.items():
    ffmpeg(name, [*rin, *enc, str(OUT / "enc.mp4")], EN, raw)
del raw

# --- motion analysis at 540p ---
grey = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (AW, AH), interpolation=cv2.INTER_AREA)
        for f in frames]
lk = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def detect(g):
    return cv2.goodFeaturesToTrack(g, 600, 0.01, 16)


def motion(i):
    a, b = grey[i % 7], grey[i % 7 + 1]
    p = detect(a)
    q, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **lk)
    r, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
    ok = (s1 & s2).ravel().astype(bool) & (np.abs(p - r).reshape(-1, 2).max(1) < 0.5)
    m, inl = cv2.estimateAffinePartial2D(p[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    return len(p), int(ok.sum()), int(inl.sum())


print("points detected / consistent / inliers:", motion(0))
loop("Shi-Tomasi detect", lambda i: detect(grey[i % 8]), 40)
loop("full motion estimate (detect+LK x2+RANSAC)", motion, 40)
orb = cv2.ORB_create(1000)
loop("ORB detect+describe", lambda i: orb.detectAndCompute(grey[i % 8], None), 30)

# --- warping NV12 (luma + chroma) ---
A = np.float32([[1.05, 0.01, -30], [-0.01, 1.05, -20]])
Ac = A.copy()
Ac[:, 2] /= 2
gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
mx, my = gx + 3 * np.sin(gy / 200), gy + 3 * np.cos(gx / 200)
cmx, cmy = mx[::2, ::2] / 2, my[::2, ::2] / 2
grid = np.random.default_rng(1).normal(0, 3, (10, 17, 2)).astype(np.float32)
L, C = cv2.INTER_LINEAR, cv2.INTER_CUBIC
K = 24 if H <= 1080 else 12


def affine_cpu(mode):
    def f(i):
        y, uv = planes[i % 8]
        cv2.warpAffine(y, A, (W, H), flags=mode)
        cv2.warpAffine(uv, Ac, (W // 2, H // 2), flags=L)
    return f


def mesh_cpu(i):
    y, uv = planes[i % 8]
    d = cv2.resize(grid, (W, H), interpolation=L)
    m = d + base
    cv2.remap(y, m, None, C)
    cv2.remap(uv, m[::2, ::2] / 2, None, L)


base = np.dstack([gx, gy])
cv2.ocl.setUseOpenCL(False)
loop("warp affine CPU bilinear", affine_cpu(L), K)
loop("warp affine CPU bicubic", affine_cpu(C), K)
loop("warp mesh CPU bicubic (incl. map build)", mesh_cpu, K)

cv2.ocl.setUseOpenCL(True)
if cv2.ocl.useOpenCL():
    def affine_cl(mode):
        def f(i):  # includes upload and download
            y, uv = planes[i % 8]
            a = cv2.warpAffine(cv2.UMat(y), A, (W, H), flags=mode)
            b = cv2.warpAffine(cv2.UMat(uv), Ac, (W // 2, H // 2), flags=L)
            a.get(), b.get()
        return f

    umaps = [cv2.UMat(np.ascontiguousarray(m)) for m in (mx, my, cmx, cmy)]

    def remap_cl(i):
        y, uv = planes[i % 8]
        a = cv2.remap(cv2.UMat(y), umaps[0], umaps[1], C)
        b = cv2.remap(cv2.UMat(uv), umaps[2], umaps[3], L)
        a.get(), b.get()

    loop("warp affine OpenCL bilinear (with copies)", affine_cl(L), K)
    loop("warp affine OpenCL bicubic (with copies)", affine_cl(C), K)
    loop("warp remap OpenCL bicubic (map on GPU)", remap_cl, K)

(OUT / f"primitives_{H}.json").write_text(json.dumps(results, indent=2))
