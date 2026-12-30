# Video Stabilizer

Removes camera shake from your videos, on your own computer. It keeps the movements you meant to
make, such as pans, tilts and walking around a subject.

![A shaky clip on the left, the stabilized result on the right](docs/images/before-after.gif)

- **Offline.** Videos never leave your computer. Internet is needed only to install.
- **No AI.** It uses geometry, optical flow and optimisation. There are no trained models.
- **Nothing lost.** Resolution, frame rate, length and sound stay the same.
- **Fast enough.** 1080p runs at about 38 frames per second on a 2020 laptop with Intel graphics.
  A graphics card is used if it works and is never required.

## Install

You need Python 3.10 or newer, and git. FFmpeg is installed for you if you do not have it.

```
git clone https://github.com/yashspatel/video-stabilizer
cd video-stabilizer
python -m venv .venv
```

Then, on **Windows** (PowerShell):

```powershell
.venv\Scripts\python -m pip install .
.venv\Scripts\video-stabilizer
```

or on **macOS and Linux**:

```sh
.venv/bin/python -m pip install .
.venv/bin/video-stabilizer
```

The last command opens the interface in your browser. Only your computer can reach it. Press
Ctrl+C in the terminal to stop it; this also deletes its temporary copies of your videos.

![The interface: both videos side by side, settings, statistics and the camera path](docs/images/interface.png)

No shaky video at hand? `.venv/bin/python benchmarks/demo.py demo.mp4` draws one
(`.venv\Scripts\python` on Windows).

## Settings

| Setting | What it does | Advice |
|---|---|---|
| Smoothness | How slow a movement must be to be kept | 50 suits most videos |
| Fast / Balanced / Quality | Speed against quality. Quality also corrects jello (rolling shutter), perspective and depth | Quality for walking, Balanced for running |
| Most to crop | Steadying uncovers the edges, so the picture is enlarged to hide them. This is the limit; only what is needed is used | 20%, or about 30% for running |

## Command line

```
video-stabilizer walk.mp4
video-stabilizer walk.mp4 -o steady.mp4 --mode quality --strength 70 --max-crop 25
video-stabilizer walk.mp4 --report report.json
```

The first line writes `walk_stabilized.mp4` next to the original. `--report` tracks the result
again and saves how steady it is. `video-stabilizer --help` lists every option.

It reads and writes MP4, MOV, M4V, MKV and AVI. Other formats that FFmpeg can read also work, with one of
these as the output.

## How well it works

| Measured shake removed | Balanced | Quality |
|---|---|---|
| 8 real walking clips, 20% crop limit | 76% | 78% |
| 2 real running clips, 20% crop limit | 62% | 58% |
| 2 real running clips, 30% crop limit | 85% | 80% |

On generated clips, where the true camera path is known, it left less shake on average than FFmpeg's
`vidstab`, but cropped more. [EVALUATION.md](docs/EVALUATION.md) has every figure, including the cases where
it loses.

| Speed, frames per second | 1080p | 4K |
|---|---|---|
| Fast | 44 | 13 |
| Balanced | 38 | 13 |
| Quality | 12 | not measured |

Intel i7-11390H laptop with Iris Xe graphics, 30 fps H.264 video.

## Limits

- Motion blur stays in the picture.
- HDR and 10-bit video is saved with 8 bits, so it may look different. You are warned.
- Without gyroscope data, rolling shutter and depth corrections are estimates.
- A large object moving through the view can be mistaken for camera movement.
- Of the hardware encoders, only Intel's has been tested. NVIDIA, AMD, Apple and VAAPI are
  tried first with a short test, and the software encoder is used if they fail.

## How it works

1. **Measure.** Follow about 300 points from frame to frame and work out how the camera moved.
2. **Plan.** Find the smoothest path that stays close to the real one and within the crop limit.
3. **Draw.** Shift, turn and scale each frame onto that path, and copy the sound across.

- [MATHS.md](docs/MATHS.md): the formulas, explained
- [ARCHITECTURE.md](docs/ARCHITECTURE.md): the design, and the options that were rejected
- [EVALUATION.md](docs/EVALUATION.md): how it was tested, and the results

## Development

```
python -m pip install -e ".[dev]"
python -m pytest -n auto
```

The code is in `src/video_stabilizer`. `benchmarks/` holds the scripts behind the published figures.
Reports from NVIDIA, AMD and Apple computers are especially welcome.

## Licence

[MIT](LICENSE). The bundled fonts have their own open licence (SIL OFL), stored next to them in
`src/video_stabilizer/web/fonts`. FFmpeg is a separate program with its own licence and is not
part of this repository.
