# Evaluation

Part 1 compares smoothing methods on generated clips. Part 2 tests Quality mode on 3D scenes
and on ten real clips.

# Part 1: smoothing methods

## Method

`benchmarks/compare.py` films a textured scene along a known path, once clean and once with
shake and sensor noise. Each output frame is registered against the matching clean frame, so
the remaining error is measured directly, for any tool.

- 7 scenarios, 2 random seeds each, 180 frames at 640x360. Errors are scaled to 1080p pixels.
- **Shake** is error faster than 0.7 Hz. **Path error** is all error, including lag and drift.
- Our filters share the same motion data, a 0.39 Hz cutoff (strength 50) and a 20% crop limit.
  A filter that needs more crop has its cutoff raised until it fits.
- `vidstab` is FFmpeg's stabilizer with `smoothing` 10 (default) and 30, `optzoom=1` and
  `optalgo=gauss`. Its default optimiser ignored `smoothing` and removed intentional pans on
  these clips, so it was not used. It has no crop limit.

## Results (lower is better)

| Remaining shake, px | Original | Ours | Gaussian | Savitzky-Golay | Kalman (live) | vidstab 10 | vidstab 30 |
|---|---|---|---|---|---|---|---|
| Walking | 12.9 | 0.1 | 0.3 | 1.0 | 6.1 | 6.8 | 1.5 |
| Handheld | 9.9 | 0.1 | 0.4 | 0.5 | 2.9 | 2.9 | 1.5 |
| Vehicle | 6.8 | 0.1 | 0.1 | 0.2 | 1.0 | 1.2 | 1.2 |
| Drone | 11.7 | 0.1 | 1.0 | 1.3 | 6.1 | 7.3 | 2.6 |
| Orbit (parallax) | 12.9 | 0.5 | 0.5 | 1.1 | 6.1 | 6.9 | 2.0 |
| Pan start/stop | 9.9 | 2.0 | 1.8 | 2.1 | 3.5 | 2.8 | 2.1 |
| Sudden jolts | 19.2 | 0.5 | 0.6 | 1.2 | 5.7 | 7.0 | 1.8 |
| **Mean** | 11.9 | 0.5 | 0.7 | 1.1 | 4.5 | 5.0 | 1.8 |

| Path error, px | Original | Ours | Gaussian | Savitzky-Golay | Kalman (live) | vidstab 10 | vidstab 30 |
|---|---|---|---|---|---|---|---|
| Walking | 14.4 | 1.3 | 3.0 | 3.8 | 7.9 | 8.4 | 2.1 |
| Handheld | 10.0 | 0.4 | 1.8 | 2.2 | 3.1 | 3.1 | 1.6 |
| Vehicle | 6.9 | 0.5 | 1.0 | 0.9 | 1.8 | 1.6 | 1.7 |
| Drone | 13.0 | 1.2 | 2.8 | 3.5 | 7.7 | 8.6 | 4.2 |
| Orbit (parallax) | 14.4 | 1.3 | 3.0 | 3.8 | 7.9 | 8.5 | 4.0 |
| Pan start/stop | 10.0 | 6.5 | 10.6 | 8.0 | 12.6 | 3.1 | 6.3 |
| Sudden jolts | 22.0 | 2.7 | 5.5 | 6.1 | 12.1 | 12.1 | 7.2 |
| **Mean** | 12.9 | 2.0 | 4.0 | 4.0 | 7.6 | 6.5 | 3.9 |

| Crop, % | Original | Ours | Gaussian | Savitzky-Golay | Kalman (live) | vidstab 10 | vidstab 30 |
|---|---|---|---|---|---|---|---|
| Walking | 0.0 | 4.7 | 5.4 | 5.5 | 4.4 | 2.6 | 3.5 |
| Handheld | 0.0 | 3.9 | 4.2 | 4.1 | 3.8 | 2.7 | 2.8 |
| Vehicle | 0.0 | 5.4 | 5.3 | 5.3 | 4.7 | 3.8 | 4.3 |
| Drone | 0.0 | 4.6 | 4.5 | 4.5 | 4.6 | 1.1 | 3.0 |
| Orbit (parallax) | 0.0 | 4.7 | 5.4 | 5.5 | 4.4 | 2.6 | 3.5 |
| Pan start/stop | 0.0 | 3.9 | 4.5 | 4.2 | 4.1 | 2.7 | 2.8 |
| Sudden jolts | 0.0 | 18.8 | 17.6 | 17.9 | 17.2 | 9.0 | 12.8 |
| **Mean** | 0.0 | 6.6 | 6.7 | 6.7 | 6.2 | 3.5 | 4.7 |

## Reading the results

- Ours has the lowest mean shake and the lowest mean path error.
- **It is not best everywhere.** For a pan that starts and stops abruptly, Gaussian leaves
  slightly less shake and vidstab follows the path better: we round off the start and stop.
- **We crop more than vidstab** on average (6.6% against 4.7% for `smoothing=30`), so part of
  the lead is bought with field of view.
- Gaussian on the same motion data is close in ordinary scenes. The optimiser's gain
  is mostly a path that stays nearer the intended one (2.0 px error against 4.0).
- The live Kalman filter lags, which confirms rejecting it for offline use.

## Limits

- The clips lack motion blur, rolling shutter, low light and real 3D parallax. Shake is an
  exact similarity transform, which is the model we fit, so real results will be worse.
- The orbit clip is only two flat layers moving differently.
- Both the measurement and our tracker use the same registration code. Noise and a separate
  clean reference reduce that bias but do not remove it.
- Two seeds per scenario show large differences reliably, not small ones.

# Part 2: Quality mode

Quality mode adds corrections for rolling shutter, perspective and depth (`local.py`).

## 3D scenes with known shake

`benchmarks/compare_quality.py`: a pinhole camera with real rotation and movement, objects at
several depths, and rows exposed at different times. One seed, 120 frames at 640x360. The
score is remaining shake over a 4 x 3 grid, in pixels at 1080p.

| Scene | Original | Balanced | + shutter | + homography | + mesh | Quality |
|---|---|---|---|---|---|---|
| Flat, shift and roll only | 17.4 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| Turning camera | 30.8 | 2.6 | 2.6 | 0.4 | 1.6 | 0.4 |
| Parallax walk | 12.1 | 3.4 | 3.4 | 2.4 | 1.4 | 1.1 |
| Rolling shutter (true readout 0.70, found 0.74) | 18.0 | 5.2 | 1.3 | 1.4 | 4.2 | 0.4 |
| Orbit, all effects (true 0.60, found 0.63) | 14.2 | 5.2 | 3.2 | 2.8 | 4.0 | 1.3 |
| Person walking by | 20.5 | 1.8 | 1.8 | 0.8 | 1.1 | 0.7 |
| Little texture | 20.6 | 2.1 | 2.1 | 0.9 | 1.2 | 0.5 |

No rolling shutter was reported for the five scenes without it.

## Real footage

`benchmarks/real.py [crop limit]`, first 200 frames of ten clips from the NUS stabilization set (Liu et al.,
"Bundled Camera Paths for Video Stabilization", SIGGRAPH 2013). The clips are not part of this
repository. The true path is unknown, so each result is tracked again and the shake that
remains is measured per region. People moving in view add to the score.

| Regional shake, px | Original | Balanced, 20% | Quality, 20% | Balanced, 30% | Quality, 30% |
|---|---|---|---|---|---|
| Parallax_1 | 24.7 | 8.0 | 8.8 | 8.4 | 8.8 |
| Parallax_13 | 50.0 | 14.6 | 15.0 | 9.8 | 9.2 |
| Parallax_16 | 28.3 | 5.7 | 3.7 | 5.7 | 3.7 |
| Parallax_17 | 28.8 | 10.9 | 10.9 | 10.6 | 10.2 |
| Parallax_4 | 25.3 | 11.4 | 9.8 | 12.2 | 11.0 |
| Parallax_7 | 38.1 | 5.3 | 3.2 | 5.4 | 3.1 |
| Regular_21 | 51.3 | 4.6 | 4.3 | 2.8 | 2.1 |
| Regular_7 | 15.2 | 1.5 | 1.2 | 1.5 | 1.2 |
| Running_14 | 93.9 | 34.9 | 38.1 | 11.7 | 16.4 |
| Running_5 | 79.0 | 31.0 | 34.0 | 14.8 | 19.0 |
| **Mean, 8 walking clips** | 32.7 | 7.8 | 7.1 | 7.0 | 6.2 |
| **Mean, all** | 43.5 | 12.8 | 12.9 | 8.3 | 8.5 |

The percentage is the crop limit; 20% is the default.

- At the default, both modes remove about 70% of regional shake over all ten clips, and 76%
  (Balanced) to 78% (Quality) over the eight walking clips.
- **Running needs about 30%.** The camera swings further than a 20% crop can hide.
- **Quality is better for walking, Balanced for running.** Quality keeps some of the crop free
  for its local corrections, which costs steadiness when the crop is the bottleneck.
- Earlier versions showed about 80% at a "15%" limit. That was wrong: the plan could zoom in
  further without reporting it, and at the default strength it really cropped up to 54% in
  one clip. The limit now covers all zoom.
- The outlier limit was tuned on these same clips and scenes, so expect somewhat less elsewhere.
- Motion blur stays in the picture; stabilizing does not remove it.

# Measuring your own video

```
video-stabilizer input.mp4 --report report.json
```

This re-tracks the source and the output and reports shake, acceleration, jerk, residual
motion against the plan, crop, neighbouring-frame PSNR (`itf_db`), sharpness, speed, CPU and
peak RAM. It names the decoder, warper and encoder used, but does not measure GPU load. Sharpness can exceed 100% because cropping changes what is
in view. Shape distortion is not reported: a similarity transform cannot bend the picture.
