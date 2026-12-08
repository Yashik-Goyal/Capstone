from __future__ import annotations

import numpy as np
from scipy import signal


def respiration_rate(x, fs: float, min_seconds: float = 15.0) -> float | None:
    x = np.asarray(x, dtype=float)
    if x.size < min_seconds * fs or np.std(x) < 1e-9:
        return None
    sos = signal.butter(2, [0.1, 0.8], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, signal.detrend(x))
    peaks, _ = signal.find_peaks(y, distance=int(1.25 * fs), prominence=0.5 * np.std(y))
    if len(peaks) < 3:
        return None
    intervals = np.diff(peaks) / fs
    return float(60.0 / np.median(intervals))
