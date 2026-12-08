from __future__ import annotations

import threading
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from . import config as C
from . import risk
from .features import beat_features, detect_r_peaks, heart_rate_bpm
from .preprocessing import clean_ecg, resample_to, to_millivolts
from .vitals import respiration_rate

ABNORMAL_BURDEN_FOR_ABNORMAL_RHYTHM = 0.10
MIN_ABNORMAL_BEATS = 2
DISCLAIMER = ("Research prototype. This output is a risk-oriented monitoring estimate, "
              "not a medical diagnosis. Consult a qualified clinician for any health concern.")


class SignalQualityError(ValueError):

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@lru_cache(maxsize=4)
def load_bundle(path: str | None = None) -> dict:
    p = Path(path) if path else C.MODEL_PATH
    if not p.exists():
        raise FileNotFoundError(f"Model artifact not found at {p}. Run `python -m ml.train` first.")
    return joblib.load(p)


class RhythmAnalyzer:
    _lock = threading.Lock()

    def __init__(self, model_path: str | None = None):
        self.bundle = load_bundle(str(model_path) if model_path else None)
        self.model = self.bundle["model"]
        self.threshold = float(self.bundle["threshold"])
        self.feature_names = list(self.bundle["feature_names"])
        self._explainer = None

    @property
    def version(self) -> str:
        return self.bundle.get("version", "unknown")

    def explainer(self):
        if self._explainer is None:
            with self._lock:
                if self._explainer is None:
                    import shap
                    self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def check_quality(self, ecg_mv: np.ndarray, fs: float, raw=None, units="mV", lead_off=False):
        if lead_off:
            raise SignalQualityError("lead_off", "ECG electrodes reported disconnected (LO+/LO-).")
        if ecg_mv.size < C.MIN_SEGMENT_S * fs:
            raise SignalQualityError("too_short",
                                     f"Segment is {ecg_mv.size / fs:.1f} s; at least {C.MIN_SEGMENT_S:.0f} s required.")
        if units == "adc" and raw is not None:
            r = np.asarray(raw)
            rail = np.mean((r <= 5) | (r >= 2 ** C.ESP32_ADC_BITS - 6))
            if rail > 0.2:
                raise SignalQualityError("saturated", f"{rail:.0%} of samples are at the ADC rails.")

    def explain_beat(self, x_row: np.ndarray, top_k: int = 5) -> list[dict]:
        sv = self.explainer().shap_values(x_row.reshape(1, -1))
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[0, :, 1]
        elif isinstance(sv, list):
            sv = np.asarray(sv[1])[0]
        else:
            sv = sv[0]
        order = np.argsort(-np.abs(sv))[:top_k]
        return [{"feature": self.feature_names[i], "value": float(x_row[i]),
                 "shap": float(sv[i]),
                 "direction": "towards Abnormal" if sv[i] > 0 else "towards Normal"} for i in order]

    def analyze(self, ecg, fs: float, units: str = "mV", spo2: float | None = None,
                respiration_rate_bpm: float | None = None, resp_signal=None, resp_fs: float | None = None,
                heart_rate_ppg: float | None = None, lead_off: bool = False, explain: bool = True) -> dict:
        timings = {}
        t0 = time.perf_counter()
        raw = np.asarray(ecg, dtype=float)
        ecg_mv = to_millivolts(raw, units)
        self.check_quality(ecg_mv, fs, raw=raw, units=units, lead_off=lead_off)
        x = resample_to(ecg_mv, fs, C.FS)
        clean = clean_ecg(x, C.FS)
        if np.std(clean) < 0.01:
            raise SignalQualityError("flatline", "ECG amplitude is too low (flat line) - check electrode contact.")
        timings["preprocess_ms"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        peaks = detect_r_peaks(clean, C.FS)
        feats = beat_features(clean, peaks, C.FS)
        timings["features_ms"] = (time.perf_counter() - t1) * 1000
        hr = heart_rate_bpm(peaks, C.FS)
        if hr is None or not (30 <= hr <= 220):
            raise SignalQualityError("implausible_hr",
                                     f"Heart rate {hr if hr is None else round(hr)} bpm is implausible - noisy signal.")
        if len(feats) < 3:
            raise SignalQualityError("too_few_beats", "Fewer than 3 complete beats could be analysed.")

        t2 = time.perf_counter()
        X = feats[self.feature_names].to_numpy(dtype=float)
        prob = self.model.predict_proba(X)[:, 1]
        flags = prob >= self.threshold
        timings["inference_ms"] = (time.perf_counter() - t2) * 1000

        n = len(prob)
        n_abn = int(flags.sum())
        burden = n_abn / n
        rhythm = ("Abnormal" if burden >= ABNORMAL_BURDEN_FOR_ABNORMAL_RHYTHM and n_abn >= MIN_ABNORMAL_BEATS
                  else "Normal")
        if rhythm == "Abnormal":
            confidence = float(prob[flags].mean())
        else:
            confidence = float((1 - prob[~flags]).mean()) if (~flags).any() else float(1 - prob.mean())

        rr = None
        if resp_signal is not None and resp_fs:
            rr = respiration_rate(resp_signal, float(resp_fs))
        if rr is None:
            rr = respiration_rate_bpm

        t3 = time.perf_counter()
        explanation = None
        if explain:
            k = int(np.argmax(prob))
            explanation = {
                "beat_index": k,
                "time_s": float(feats["sample"].iloc[k] / C.FS),
                "p_abnormal": float(prob[k]),
                "top_features": self.explain_beat(X[k]),
            }
        timings["explain_ms"] = (time.perf_counter() - t3) * 1000

        risk_res = risk.score(heart_rate=hr, spo2=spo2, respiration_rate=rr, abnormal_burden=burden)
        timings["total_ms"] = (time.perf_counter() - t0) * 1000

        return {
            "model_version": self.version,
            "threshold": self.threshold,
            "duration_s": float(len(x) / C.FS),
            "vitals": {"heart_rate_ecg": hr, "heart_rate_ppg": heart_rate_ppg,
                       "spo2": spo2, "respiration_rate": rr},
            "rhythm": {"label": rhythm, "confidence": confidence, "beats_analysed": n,
                       "abnormal_beats": n_abn, "abnormal_burden": burden,
                       "mean_p_abnormal": float(prob.mean())},
            "beats": [{"t": float(s / C.FS), "p": float(p), "abnormal": bool(f)}
                      for s, p, f in zip(feats["sample"], prob, flags)],
            "r_peaks_s": [float(p / C.FS) for p in peaks],
            "ecg_preview": {"fs": C.FS / 3, "mv": [round(float(v), 3) for v in clean[::3]]},
            "risk": risk_res.to_dict(),
            "explanation": explanation,
            "timings_ms": {k: round(v, 2) for k, v in timings.items()},
            "disclaimer": DISCLAIMER,
        }


_default = None


def get_analyzer() -> RhythmAnalyzer:
    global _default
    if _default is None:
        _default = RhythmAnalyzer()
    return _default
