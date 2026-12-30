# Architecture

How the engine is built and why. The formulas are in [MATHS.md](MATHS.md) and the measured
results in [EVALUATION.md](EVALUATION.md).

## 1. Who runs it, and where

People clone the public GitHub repository and run it on their own laptop. Nothing is hosted
and no video leaves the machine. Internet is needed only for installation.

- **Systems:** Windows, macOS and Linux.
- **Baseline:** any 64-bit laptop, CPU only. No GPU is ever required.
- **Acceleration:** detected at startup by running a tiny test job, not by trusting the
  hardware name. Any failure falls back to the CPU.

| Hardware | Decode / encode | Warp |
|---|---|---|
| Intel graphics | Quick Sync | OpenCL |
| NVIDIA | NVDEC / NVENC | OpenCL |
| AMD | AMF or VAAPI | OpenCL |
| Apple | VideoToolbox | OpenCL, where macOS still offers it |
| None | Software | CPU |

Only Intel can be tested on the development laptop (i7-11390H, Iris Xe, 16 GB). The others
are marked experimental until someone confirms them. CUDA-specific warping can be
contributed later: the standard OpenCV package from PyPI does not include CUDA.

### Install and run

```
git clone <repository>
cd video-stabilizer
pip install .
video-stabilizer
```

The last command opens the interface in the browser. It listens on this machine only. An
FFmpeg already on the system is used if present; otherwise one supplied by a pip package is
used, so there is no manual FFmpeg step.

## 2. Architecture

Two streaming passes. The whole camera path is known before any frame is rendered, so
smoothing can look ahead as well as back.

```
PASS 1  decode -> shrink to ~540p grey -> track points -> estimate motion -> path
SOLVE   path -> smooth path within crop limits -> correction per frame
PASS 2  decode -> one combined warp per frame -> encode + original audio
```

Changing the strength slider only repeats SOLVE and PASS 2, because motion data is cached.

| Module | Responsibility |
|---|---|
| `media` | Probe, decode, encode, audio, timestamps, rotation metadata |
| `motion` | Feature detection, tracking, robust motion estimation, scene cuts |
| `path` | Trajectory building, smoothing, crop constraints |
| `local` | Quality mode: rolling shutter, perspective and parallax |
| `warp` | Whole-frame and mesh resampling, CPU and OpenCL backends |
| `hardware` | Trial runs that decide which encoder and decoder to use |
| `threads` | Reading ahead and writing behind |
| `metrics` | Smoothness, residual motion, crop, quality, resource use |
| `pipeline` | The two passes, progress, cancellation, reuse of motion data |
| `server`, `web` | Local API and interface |
| `cli` | Same engine without the interface; used for benchmarks |

## 3. Algorithm comparison

### Finding motion

| Candidate | Strength | Weakness | Decision |
|---|---|---|---|
| Shi-Tomasi + pyramidal Lucas-Kanade | Sub-pixel accuracy, fast | Weak on very large jumps | **Main method** |
| ORB matching | Survives large jumps and blur gaps | Less precise, which adds jitter | **Fallback** when tracking fails |
| Dense optical flow | Motion everywhere | Much slower | Rejected |

Points are spread over a grid so one textured object cannot dominate. Each is tracked
forward then backward, and dropped if it does not return to its start.

### Motion model

| Candidate | Decision |
|---|---|
| Similarity (shift, rotation, scale) | **Default.** Stable, hard to break |
| Full affine | Rejected: adds shear with little benefit |
| Homography | **Only when it fits clearly better.** Handles tilt, but can wobble on parallax |
| Mesh of local motions | **Quality mode.** Handles parallax in orbit shots |

RANSAC rejects outliers, then least squares refines on the inliers. The random seed is
fixed, so the result is repeatable.

### Smoothing the path

| Candidate | Weakness | Decision |
|---|---|---|
| Kalman | Designed for live use; lags when only past frames are used | Rejected |
| Gaussian | Rounds off real pans; ignores crop limits | Benchmark baseline |
| Savitzky-Golay | Keeps peaks better, but lets jerks through; ignores crop limits | Benchmark baseline |
| L1 path optimization | Very cinematic, but needs a slower linear-program solver | Possible later option |
| Constrained least squares | Needs careful tuning | **Selected** |

For measured path `c` and smooth path `p`, minimise:

```
sum w_t (p_t - c_t)^2 + b |D2 p|^2 + g |D3 p|^2
subject to: the corrected frame still covers the crop window
```

`D2` and `D3` are the path's acceleration and jerk. Penalising these and not speed allows a steady pan or orbit and removes bounce. The weights `w_t` fall for sudden
jolts, so one knock does not bend the path. The system is banded, so solve time grows
linearly with clip length. The strength slider sets `b` and `g`.

### Parallax, rolling shutter and cropping

- **Parallax (orbit shots):** a 16 x 9 mesh with smoothed local motion. It falls back to the
  whole-frame motion where there are too few points.
- **Rolling shutter:** one readout time is fitted to the whole clip and used only when the
  evidence is strong. This is approximate without a gyroscope.
- **Cropping:** one fixed zoom per clip by default, chosen as the smallest that hides the
  borders, with a user limit. When the limit is reached, smoothing weakens instead of
  showing black edges.
- **Sharpness:** all corrections are combined into a single resampling step.

## 4. Bottlenecks

| Bottleneck | Response |
|---|---|
| Decoding twice | Whichever decoder is faster in a short timed test (software won on the development laptop); analysis frames are shrunk early |
| Warping full 4K frames | OpenCL, with a CPU fallback |
| Encoding | Hardware encoding in Fast and Balanced, software encoding in Quality |
| Copies between FFmpeg, Python and GPU | YUV rather than RGB, reused buffers |
| Python overhead | Heavy work stays in OpenCV, NumPy and FFmpeg, which release the GIL |
| Laptop heat | Benchmarks report sustained speed, not only the first seconds |

### Measured on the development laptop

Synthetic, heavily textured H.264 clip; single runs of 60 to 300 frames. FPS, higher is better.

| Stage | 1080p | 4K |
|---|---|---|
| Decode to 540p grey: software / D3D11 / Quick Sync | 250 / 122 / 102 | 72 / 37 / 52 |
| Motion estimate, tuned: 1 thread / 4 threads | 41 / 81 | 39 / 78 |
| Bicubic affine warp: CPU / OpenCL | 96 / 286 | 21 / 75 |
| Mesh warp: CPU / OpenCL (OpenCL excludes building the map) | 35 / 70 | 9 / 17 |
| **Pass 1**, decode + motion | 52 | 46 |
| **Pass 2**, decode + warp + encode, Quick Sync `veryfast` | 55 | 16 |
| **Both passes**, Quick Sync / libx264 `veryfast` | **26.5 / 20.1** | **11.6 / 7.5** |

What this changes:

- **Software decoding is the default here.** Hardware decoding lost every comparison.
- **Frame pairs are analysed in parallel**, about twice as fast with identical results.
- **300 points, 15 px window, 10 iterations** replaces heavier settings: faster, with the same
  accuracy (about 0.02 px mean error at 540p on this easy clip).
- **OpenCL warping is worthwhile**, about 3 times faster than CPU even with copies.
- **At 4K, pass 2 dominates**, and encoding is its slowest stage.

Reproduce with `benchmarks/primitives.py`, then `benchmarks/passes.py`. Not covered: HEVC input and
sustained heat.

### The finished program

Whole program, both passes, start-up tests included. Single runs on the development laptop:
20 s of 1080p30 and 8 s of 4K30, H.264, no audio.

| Mode | 1080p | 4K |
|---|---|---|
| Fast (360p analysis, hardware encoder) | 44 fps (1.5x real time) | 13.4 fps (0.45x) |
| Balanced (default) | 38 fps (1.3x) | 12.9 fps (0.43x) |
| Quality (libx264 medium; with the mesh) | 12 fps (0.4x) | not measured |
| Fast, `--no-gpu` | 24 fps (0.8x) | not measured |

- The largest gain in analysis came from giving each worker one OpenCV thread. Nested
  threads had been competing, which halved the speed.
- Intel's encoder at quality 16 measured 47.5 dB against 47.6 dB for libx264 medium at CRF 18,
  2.7 times faster, with an 18% larger file, on one synthetic clip.
- OpenCV's OpenCL warp silently runs on the CPU for repeated-edge borders, so edges are
  extended on the GPU first.
- Intel's encoder misplaced irregular timestamps by up to 107 ms when using B-frames, so they
  are off for variable-frame-rate video on every hardware encoder.
- CPU or GPU warping is chosen by a correctness check, never by speed, to keep output
  repeatable. Hardware encoders for NVIDIA, AMD, Apple and VAAPI are untested.
- Setup takes about 1.5 s, so very short clips look slower.

## 5. Technology stack

| Choice | Why | Alternative not chosen |
|---|---|---|
| Python | Quick to build, easy for contributors; heavy work is native | C++: faster glue, but needs a compiler and harder installs |
| OpenCV | Optimised tracking, RANSAC and OpenCL warping | Custom code: slower and riskier |
| NumPy + SciPy | Banded and sparse solvers | - |
| FFmpeg as a separate program | All four formats, audio, hardware codecs | OpenCV video I/O: loses audio and timestamps |
| FastAPI + plain HTML/JS | Small, local only, no frontend build | React: unnecessary for one screen |
| pytest | Standard | - |

If profiling shows Python itself is the limit, only that function moves to native code.

Suggested licence: MIT. FFmpeg is not included in the repository, so its licence stays separate.

## 6. Evaluation

- **Ground truth:** add known shake to smooth footage and measure how much is removed. This
  gives a true error, which real footage cannot.
- **Real footage:** walking, handheld, vehicle, drone and orbit clips.
- **Smoothness:** path acceleration and jerk, and energy in the shake frequency band.
- **Residual motion:** re-track the output and compare it with the intended path.
- **Quality:** crop percentage, distortion, sharpness, and inter-frame PSNR.
- **Performance:** FPS, total time, and CPU, GPU and RAM use.
- **Reference:** FFmpeg's `vidstab` filter, where the installed build includes it.
- **Not used:** VMAF, because it contains a trained model.

Repeatability is tested on motion data and decoded frames for the same machine, backend and
settings. CPU, GPU and different encoders can differ by tiny rounding amounts.

## 7. Known risks

- Mesh warping may wobble on low-texture scenes, so it must beat the global transform in the
  metrics or stay optional.
- Variable frame rate and 10-bit/HDR phone video need care. Timestamps are
  kept. HDR and 10-bit input is detected and reported, but the output has 8 bits.
- AVI has limited codec support, so some AVI inputs may need MP4 or MKV output.
