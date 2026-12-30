<div align="center">

<img src="src/video_stabilizer/web/icon.svg" width="72" alt="">

# Video Stabilizer

**Take the shake out of your videos, on your own computer.**<br>
Free, offline, and no AI. It keeps the movements you meant to make.

[![tests](https://github.com/yashspatel/video-stabilizer/actions/workflows/tests.yml/badge.svg)](https://github.com/yashspatel/video-stabilizer/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-ff7d4d)
[![MIT licence](https://img.shields.io/badge/licence-MIT-ff7d4d)](LICENSE)

[**Try the before/after on the project page**](https://yashspatel.github.io/video-stabilizer/) ·
[Install](#install) · [Results](#results) · [The maths](docs/MATHS.md)

</div>

![A shaky clip on the left, the stabilized result on the right](docs/images/before-after.gif)

## Why you might need it

- **You can't film it again.** The walk round a car, a child's first steps, the view from a boat. If the
  moment was good and the camera wasn't, this fixes the camera.
- **The clip is private.** Family videos, client work and unreleased products never leave your
  computer. Internet is needed only to install.
- **You moved on purpose.** Simple stabilizers drag behind a pan and then catch up. This one looks
  at the whole clip first, so a steady pan, tilt or orbit passes through.
- **You want everything else left alone.** Resolution, frame rate, length and sound stay the same.

## What makes it better, and when it isn't

| Instead of | Why use this | When the other is the better choice |
|---|---|---|
| **An online tool** | Nothing is uploaded. No account, no watermark | You are on a phone, or can't install programs |
| **An AI tool** | It only moves, turns and gently bends what you filmed and never makes up pixels. An ordinary laptop is enough | You want missing edges painted in, not cropped |
| **A video editor** | Free, does one job, and can be scripted for a whole folder | You already have one open and only need a quick fix |
| **FFmpeg's `vidstab`** | Left 0.5 px of shake where `vidstab` left 1.8, on average over [generated clips](docs/EVALUATION.md). It has a preview and a crop limit | You want the smallest crop: 4.7% there, 6.6% here |
| **Gyroflow** | Works on any video, with no sensor data | Your camera recorded its gyroscope: a real measurement beats an estimate |

## Install

You need [Python 3.10 or newer](https://www.python.org/downloads/) and
[git](https://git-scm.com/downloads). Everything else, FFmpeg included, is fetched for you.

**Windows** (PowerShell)

```powershell
git clone https://github.com/yashspatel/video-stabilizer
cd video-stabilizer
python -m venv .venv
.venv\Scripts\python -m pip install .
.venv\Scripts\video-stabilizer
```

**macOS and Linux**

```sh
git clone https://github.com/yashspatel/video-stabilizer
cd video-stabilizer
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/video-stabilizer
```

The last line opens the interface in your browser. To start it again later, run only that line from
the same folder. Ctrl+C stops it and deletes its temporary copies of your videos.

<details>
<summary>No shaky video at hand?</summary>

This draws the one shown above:

```sh
.venv/bin/python benchmarks/demo.py demo.mp4        # macOS and Linux
.venv\Scripts\python benchmarks\demo.py demo.mp4    # Windows
```
</details>

## Use it

Drop in a video, press **Stabilize**, compare the two side by side, download. The page is served by
your own computer, and only your computer can open it.

![The interface: both videos side by side, settings, statistics and the camera path](docs/images/interface.png)

| Setting | What it does | Start with |
|---|---|---|
| **Smoothness** | How slow a movement must be to be kept | 50 |
| **Fast, Balanced, Quality** | Speed against quality. Quality also corrects jello (rolling shutter), perspective and depth | Balanced. Try Quality for walking |
| **Most to crop** | Steadying uncovers the edges, so the picture is enlarged to hide them. This is the limit; only what is needed is used | 20%, or 30% for running |

### Command line

```sh
video-stabilizer walk.mp4                       # writes walk_stabilized.mp4 beside it
video-stabilizer walk.mp4 -o steady.mp4 --mode quality --strength 70 --max-crop 25
video-stabilizer walk.mp4 --report report.json  # also measures how steady the result is
```

The command is in `.venv/bin` (`.venv\Scripts` on Windows). `--help` lists every option. It reads
and writes MP4, MOV, M4V, MKV and AVI.

## Results

Ten real handheld clips, tracked again after stabilizing. More removed is better.

| Shake removed | Balanced | Quality |
|---|---|---|
| Walking, 8 clips, 20% crop limit | 76% | **78%** |
| Running, 2 clips, 20% crop limit | **62%** | 58% |
| Running, 2 clips, 30% crop limit | **85%** | 80% |

| Frames per second | Fast | Balanced | Quality |
|---|---|---|---|
| 1080p | 44 | 38 | 12 |
| 4K | 13 | 13 | not measured |

Speeds are from an Intel i7-11390H laptop with Iris Xe graphics. [EVALUATION.md](docs/EVALUATION.md)
has the method and every figure, including the cases where it loses.

## How it works

```mermaid
flowchart LR
    A[Shaky video] --> B["<b>Measure</b><br>follow 300 points,<br>find the camera's path"]
    B --> C["<b>Plan</b><br>smoothest path inside<br>the crop limit"]
    C --> D["<b>Draw</b><br>move each frame once,<br>copy the sound"]
    D --> E[Steady video]
```

The plan is a single equation with one best answer, solved for the whole clip at once.
[MATHS.md](docs/MATHS.md) explains every formula, and [ARCHITECTURE.md](docs/ARCHITECTURE.md) covers
the design and the options that were rejected.

## Limits

- Motion blur stays in the picture.
- HDR and 10-bit video is saved with 8 bits, so it may look different. You are warned.
- Without gyroscope data, rolling shutter and depth corrections are estimates.
- A large object moving through the view can be mistaken for camera movement.
- Of the hardware encoders, only Intel's has been tested. The others are tried with a short
  test first, and the software encoder takes over if that fails.

## Contributing

```sh
python -m pip install -e ".[dev]"
python -m pytest -n auto
```

Reports from NVIDIA, AMD and Apple computers are especially welcome, and so are clips it handles badly:
[open an issue](https://github.com/yashspatel/video-stabilizer/issues).

## Licence

[MIT](LICENSE). The bundled fonts are under the SIL Open Font License, stored next to them. FFmpeg is a
separate program with its own licence and is not part of this repository.
