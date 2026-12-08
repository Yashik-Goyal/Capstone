from __future__ import annotations

import numpy as np
from scipy import signal

from . import config as C


def to_millivolts(samples, units: str = "mV", adc_bits: int = C.ESP32_ADC_BITS,
                  vref: float = C.ESP32_ADC_VREF, gain: float = C.AD8232_GAIN) -> np.ndarray:
    x = np.asarray(samples, dtype=float)
    if units == "mV":
        return x
    if units == "V":
        return x * 1000.0
    if units == "adc":
        volts_at_adc = x / (2 ** adc_bits - 1) * vref
        return volts_at_adc / gain * 1000.0
    raise ValueError(f"Unknown ECG units '{units}' (expected mV, V or adc)")


def resample_to(x: np.ndarray, fs_in: float, fs_out: float = C.FS) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-6:
        return np.asarray(x, dtype=float)
    from fractions import Fraction
    frac = Fraction(fs_out / fs_in).limit_denominator(1000)
    return signal.resample_poly(np.asarray(x, dtype=float), frac.numerator, frac.denominator)


def _bandpass_sos(fs: float):
    lo, hi = C.BANDPASS_HZ
    return signal.butter(C.BANDPASS_ORDER, [lo, hi], btype="bandpass", fs=fs, output="sos")


def clean_ecg(x, fs: float = C.FS) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("ECG must be a 1-D array")
    if not np.all(np.isfinite(x)):
        idx = np.arange(x.size)
        good = np.isfinite(x)
        if good.sum() < 2:
            raise ValueError("ECG contains no finite samples")
        x = np.interp(idx, idx[good], x[good])
    y = signal.sosfiltfilt(_bandpass_sos(fs), x)
    if C.NOTCH_HZ < fs / 2:
        b, a = signal.iirnotch(C.NOTCH_HZ, C.NOTCH_Q, fs=fs)
        y = signal.filtfilt(b, a, y)
    return y


def noise_power(x: np.ndarray, fs: float = C.FS) -> float:
    sos = signal.butter(4, 40.0, btype="highpass", fs=fs, output="sos")
    return float(np.mean(signal.sosfiltfilt(sos, x) ** 2))


def simulate_ad8232_adc(mv, offset_v: float = 1.65) -> np.ndarray:
    volts = np.asarray(mv, dtype=float) / 1000.0 * C.AD8232_GAIN + offset_v
    return np.clip(np.round(volts / C.ESP32_ADC_VREF * (2 ** C.ESP32_ADC_BITS - 1)),
                   0, 2 ** C.ESP32_ADC_BITS - 1)
