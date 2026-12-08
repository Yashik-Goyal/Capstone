from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def detect_r_peaks(clean: np.ndarray, fs: float = C.FS) -> np.ndarray:
    import neurokit2 as nk

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = nk.ecg_peaks(clean, sampling_rate=int(fs), method="neurokit")
    peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    return refine_peaks(clean, peaks, fs)


def refine_peaks(x: np.ndarray, peaks: np.ndarray, fs: float = C.FS,
                 search_s: float = 0.05) -> np.ndarray:
    w = int(round(search_s * fs))
    out = []
    for p in peaks:
        lo, hi = max(0, p - w), min(len(x), p + w + 1)
        if hi <= lo:
            continue
        out.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.unique(np.asarray(out, dtype=int))


def rr_context(peaks: np.ndarray, fs: float = C.FS) -> pd.DataFrame:
    peaks = np.asarray(peaks, dtype=float)
    rr = np.diff(peaks) / fs
    prev_rr = np.concatenate([[np.nan], rr])
    next_rr = np.concatenate([rr, [np.nan]])
    local = (pd.Series(prev_rr)
             .rolling(C.LOCAL_RR_BEATS, center=True, min_periods=1)
             .mean().to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = prev_rr / local
    return pd.DataFrame({"prev_rr": prev_rr, "next_rr": next_rr,
                         "rr_ratio": ratio, "local_rr_mean": local})


def morphology(window: np.ndarray) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk = float(stats.skew(window))
        ku = float(stats.kurtosis(window))
    return {
        "mean_amplitude": float(np.mean(window)),
        "std_amplitude": float(np.std(window)),
        "max_amplitude": float(np.max(window)),
        "min_amplitude": float(np.min(window)),
        "peak_to_peak": float(np.ptp(window)),
        "skewness": sk if np.isfinite(sk) else 0.0,
        "kurtosis": ku if np.isfinite(ku) else 0.0,
    }


def local_amplitude_reference(clean: np.ndarray, peaks: np.ndarray, half: int) -> np.ndarray:
    ptp = np.full(len(peaks), np.nan)
    for i, p in enumerate(peaks):
        if p - half >= 0 and p + half <= len(clean):
            ptp[i] = np.ptp(clean[p - half:p + half])
    ref = (pd.Series(ptp).rolling(C.AMP_NORM_BEATS, center=True, min_periods=1)
           .median().to_numpy())
    return ref


def beat_features(clean: np.ndarray, peaks: np.ndarray, fs: float = C.FS,
                  normalize: bool = C.NORMALIZE_AMPLITUDE) -> pd.DataFrame:
    peaks = np.asarray(peaks, dtype=int)
    half = int(round(C.BEAT_HALF_WINDOW_S * fs))
    ctx = rr_context(peaks, fs)
    ref = local_amplitude_reference(clean, peaks, half)
    rows = []
    for i, p in enumerate(peaks):
        if p - half < 0 or p + half > len(clean):
            continue
        r = ctx.iloc[i]
        if not (np.isfinite(r.prev_rr) and np.isfinite(r.next_rr)):
            continue
        scale = ref[i] if (normalize and np.isfinite(ref[i]) and ref[i] > 1e-9) else 1.0
        feats = morphology(clean[p - half:p + half] / scale)
        feats.update(r.to_dict())
        feats["sample"] = int(p)
        feats["peak_index"] = i
        feats["amp_ref"] = float(scale)
        rows.append(feats)
    cols = C.FEATURE_NAMES + ["sample", "peak_index", "amp_ref"]
    return pd.DataFrame(rows, columns=cols)


def heart_rate_bpm(peaks: np.ndarray, fs: float = C.FS) -> float | None:
    if len(peaks) < 2:
        return None
    rr = np.diff(peaks) / fs
    rr = rr[(rr > 0.25) & (rr < 2.5)]
    if rr.size == 0:
        return None
    return float(60.0 / np.median(rr))
