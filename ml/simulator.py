from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class NormalSensorSimulator:
    """
    Phase-coherent physiological waveform generator for normal resting adult vitals.
    Generates realistic AD8232 ECG (ADC pin mV), piezo respiration (mV),
    and MAX30102 PPG (IR & Red counts) across consecutive streaming packets.
    """

    seed: int = 42
    ecg_time_s: float = 0.0
    resp_time_s: float = 0.0
    ppg_time_s: float = 0.0
    _ppg_phase: float = 0.0
    _next_beat_s: float = 0.35
    _beat_times: list[float] = field(default_factory=list)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self):
        self._rng = random.Random(self.seed)

    def _ensure_beats_until(self, t_end: float) -> None:
        # Keep beats slightly past t_end so T/P tails of adjacent beats are smooth.
        while self._next_beat_s <= t_end + 0.5:
            self._beat_times.append(self._next_beat_s)
            # Normal resting HR ~72 bpm with natural respiratory sinus arrhythmia.
            hr_bpm = 72.0 + 2.5 * math.sin(2.0 * math.pi * 0.25 * self._next_beat_s)
            self._next_beat_s += 60.0 / hr_bpm

    def _prune_beats_before(self, t_start: float) -> None:
        cutoff = t_start - 0.6
        while self._beat_times and self._beat_times[0] < cutoff:
            self._beat_times.pop(0)

    def generate_ecg(self, n_samples: int, fs: float = 250.0) -> list[int]:
        """Generate normal sinus rhythm ECG as AD8232 ADC pin millivolts (0..3300 mV)."""
        if n_samples <= 0:
            return []
        t0 = self.ecg_time_s
        t1 = t0 + n_samples / fs
        self._ensure_beats_until(t1)
        out: list[int] = []
        for i in range(n_samples):
            t = t0 + i / fs
            mv = 0.02 * math.sin(2.0 * math.pi * 0.25 * t) + self._rng.gauss(0.0, 0.008)
            for bt in self._beat_times:
                dt = t - bt
                if -0.35 <= dt <= 0.45:
                    mv += (
                        0.12 * math.exp(-(((dt + 0.16) / 0.025) ** 2))
                        - 0.12 * math.exp(-(((dt + 0.032) / 0.009) ** 2))
                        + 0.95 * math.exp(-((dt / 0.011) ** 2))
                        - 0.22 * math.exp(-(((dt - 0.030) / 0.010) ** 2))
                        + 0.26 * math.exp(-(((dt - 0.24) / 0.055) ** 2))
                    )
            pin_mv = int(round(max(50.0, min(3250.0, 1650.0 + mv * 1100.0))))
            out.append(pin_mv)
        self.ecg_time_s = t1
        self._prune_beats_before(t1)
        return out

    def generate_resp(self, n_samples: int, fs: float = 25.0) -> list[int]:
        """Generate normal resting piezo respiration waveform (~15.5 breaths/min) in mV."""
        if n_samples <= 0:
            return []
        t0 = self.resp_time_s
        resp_hz = 15.5 / 60.0
        out: list[int] = []
        for i in range(n_samples):
            t = t0 + i / fs
            # Slight natural amplitude modulation + harmonic for realistic breath shape
            amp = 210.0 + 25.0 * math.sin(2.0 * math.pi * 0.04 * t)
            val = (
                1650.0
                + amp * math.sin(2.0 * math.pi * resp_hz * t)
                + 28.0 * math.sin(4.0 * math.pi * resp_hz * t - 0.4)
                + self._rng.gauss(0.0, 4.0)
            )
            out.append(int(round(max(50.0, min(3250.0, val)))))
        self.resp_time_s = t0 + n_samples / fs
        return out

    def generate_ppg(self, n_samples: int, fs: float = 100.0) -> tuple[list[int], list[int]]:
        """
        Generate normal MAX30102 IR and Red PPG counts (~72 bpm, SpO2 ~98%).
        Calibrated to bdt_server.ppg_metrics():
          finger -> mean(IR) >= 50000
          spo2 = 110 - 25 * ((ac_red/dc_red)/(ac_ir/dc_ir)) ≈ 98%
        """
        if n_samples <= 0:
            return [], []
        t0 = self.ppg_time_s
        dc_ir = 95000.0
        dc_red = 85000.0
        # Target R ≈ 0.48 -> SpO2 ≈ 98.0%
        ac_ir_scale = 900.0
        ac_red_scale = 0.48 * (ac_ir_scale / dc_ir) * dc_red
        ir_out: list[int] = []
        red_out: list[int] = []
        for i in range(n_samples):
            t = t0 + i / fs
            # Instantaneous cardiac frequency around 72 bpm with gentle RSA (integrated phase)
            f_card = (72.0 + 2.0 * math.sin(2.0 * math.pi * 0.25 * t)) / 60.0
            self._ppg_phase += 2.0 * math.pi * f_card / fs
            phase = self._ppg_phase
            # Systolic peak + dicrotic notch shape
            pulse = 0.72 * math.sin(phase) + 0.28 * math.sin(2.0 * phase - 1.0)
            drift = 150.0 * math.sin(2.0 * math.pi * 0.25 * t)
            ir_val = dc_ir + drift + ac_ir_scale * pulse + self._rng.gauss(0.0, 12.0)
            red_val = dc_red + 0.48 * drift + ac_red_scale * pulse + self._rng.gauss(0.0, 8.0)
            ir_out.append(int(round(max(1000.0, ir_val))))
            red_out.append(int(round(max(1000.0, red_val))))
        self.ppg_time_s = t0 + n_samples / fs
        return ir_out, red_out


def generate_normal_ecg_mv(duration_s: float = 10.0, fs: float = 360.0, seed: int = 42) -> list[float]:
    """Generate normal sinus rhythm ECG in electrode millivolts (for Django ML fallback)."""
    sim = NormalSensorSimulator(seed=seed)
    pin_mv = sim.generate_ecg(int(round(duration_s * fs)), fs=fs)
    return [round((v - 1650.0) / 1100.0, 5) for v in pin_mv]


def generate_normal_resp_mv(duration_s: float = 25.0, fs: float = 25.0, seed: int = 42) -> list[float]:
    """Generate normal piezo respiration waveform in mV (for Django ML fallback)."""
    sim = NormalSensorSimulator(seed=seed)
    return [float(v) for v in sim.generate_resp(int(round(duration_s * fs)), fs=fs)]


def is_flat_or_saturated(
    samples: list[float] | list[int],
    *,
    min_ptp: float,
    min_std: float = 0.0,
    rail_low: float | None = None,
    rail_high: float | None = None,
    max_rail_fraction: float = 0.5,
) -> str | None:
    """Return a failure code ('missing', 'non_finite', 'saturated', 'flatline') or None if valid."""
    if not samples:
        return "missing"
    vals: list[float] = []
    for v in samples:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return "non_finite"
        if not math.isfinite(fv):
            return "non_finite"
        vals.append(fv)
    if rail_low is not None and rail_high is not None:
        rail_hits = sum(1 for v in vals if v <= rail_low or v >= rail_high)
        if rail_hits / len(vals) > max_rail_fraction:
            return "saturated"
    lo = min(vals)
    hi = max(vals)
    if (hi - lo) < min_ptp:
        return "flatline"
    if min_std > 0.0:
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        if sd < min_std:
            return "flatline"
    return None
