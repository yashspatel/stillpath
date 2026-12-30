"""Camera paths with known shake. Values are motion parameters (see motion.py).

Each scenario returns (intended, shake). The shaky frame is the intended frame moved by
the shake, so a perfect stabilizer undoes the shake and leaves the intended path.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

FPS = 30


def _noise(rng, n, low, high, size):
    sos = butter(2, (low, high), "bandpass", fs=FPS, output="sos")
    x = sosfiltfilt(sos, rng.normal(size=(n + 200, 4)), axis=0)[100:-100]
    return x / x.std(axis=0) * np.asarray(size)


def _wave(rng, t, hz, size):
    wobble = np.cumsum(rng.normal(0, 0.02, len(t)))  # steps are never perfectly regular
    return size * np.sin(2 * np.pi * (hz * t + rng.random()) + wobble)


def walking(rng, t):
    intended = np.stack([0 * t, 0 * t, 0 * t, 0.02 * t], 1)  # moving forward
    shake = _noise(rng, len(t), 2, 8, (.002, .002, .001, .0005))
    shake[:, 0] += _wave(rng, t, 0.95, .010)
    shake[:, 1] += _wave(rng, t, 1.9, .012) + _wave(rng, t, 3.8, .004)
    shake[:, 2] += _wave(rng, t, 0.95, .007)
    return intended, shake


def handheld(rng, t):
    return np.zeros((len(t), 4)), _noise(rng, len(t), 0.8, 8, (.006, .006, .003, .001))


def vehicle(rng, t):
    intended = np.stack([0.03 * np.sin(2 * np.pi * .1 * t), 0 * t, 0 * t, 0.03 * t], 1)
    shake = _noise(rng, len(t), 5, 13, (.002, .004, .001, .0005))
    for start in rng.integers(20, len(t) - 30, 3):  # potholes
        k = np.arange(len(t) - start)
        shake[start:, 1] += 0.03 * np.exp(-k / 5) * np.sin(k * 0.9)
    return intended, shake


def drone(rng, t):
    intended = np.stack([0.06 * t, 0.01 * t, 0 * t, 0 * t], 1)
    return intended, _noise(rng, len(t), 0.7, 2, (.008, .006, .006, .002))


def orbit(rng, t):
    intended = np.stack([0.10 * t, 0 * t, 0 * t, 0 * t], 1)
    return intended, walking(rng, t)[1]


def pan_start_stop(rng, t):
    speed = np.clip(np.minimum(t - 2, 5.5 - t) / 0.5, 0, 1)
    x = 0.15 * np.cumsum(speed) / FPS
    return np.stack([x, 0 * t, 0 * t, 0 * t], 1), handheld(rng, t)[1]


def jolts(rng, t):
    intended = np.stack([0.04 * t, 0 * t, 0 * t, 0 * t], 1)
    shake = handheld(rng, t)[1] * 0.5
    for start in (50, 120):
        shake[start:start + 4] += rng.choice([-1, 1], 4) * (.05, .07, .03, 0)
    return intended, shake


ALL = {"Walking": walking, "Handheld": handheld, "Vehicle": vehicle, "Drone": drone,
       "Orbit (parallax)": orbit, "Pan start/stop": pan_start_stop, "Sudden jolts": jolts}


def make(name, seed, n=180):
    t = np.arange(n) / FPS
    return ALL[name](np.random.default_rng(seed), t)
