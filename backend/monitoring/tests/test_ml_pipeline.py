import numpy as np
import pytest

from ml import config as C
from ml import risk
from ml.features import beat_features, detect_r_peaks, heart_rate_bpm
from ml.inference import SignalQualityError, get_analyzer
from ml.preprocessing import clean_ecg, noise_power, to_millivolts
from ml.vitals import respiration_rate
from ml.preprocessing import simulate_ad8232_adc as mv_to_adc

FS = C.FS


def ten_s(x, start=0):
    return x[int(start * FS):int((start + 10) * FS)]


def test_preprocessing_keeps_length_and_is_finite(mitdb):
    raw = ten_s(mitdb["ecg_100"])
    y = clean_ecg(raw)
    assert y.shape == raw.shape
    assert np.all(np.isfinite(y))


def test_filter_reduces_high_frequency_noise(mitdb):
    raw = ten_s(mitdb["ecg_100"]).astype(float)
    t = np.arange(raw.size) / FS
    noisy = raw + 0.15 * np.sin(2 * np.pi * 50 * t) + np.random.default_rng(0).normal(0, 0.05, raw.size)
    assert noise_power(clean_ecg(noisy)) < 0.2 * noise_power(noisy)


def test_r_peak_detection_matches_annotations(mitdb):
    x = clean_ecg(mitdb["ecg_100"])
    peaks = detect_r_peaks(x)
    ann = mitdb["ann_100"]
    tol = int(0.05 * FS)
    hits = sum(np.min(np.abs(peaks - a)) <= tol for a in ann)
    assert 5 <= len(detect_r_peaks(clean_ecg(ten_s(mitdb["ecg_100"])))) <= 35
    assert hits / len(ann) >= 0.98
    assert len(peaks) <= len(ann) + 2


def test_heart_rate_in_physiological_range(mitdb):
    x = clean_ecg(ten_s(mitdb["ecg_100"]))
    hr = heart_rate_bpm(detect_r_peaks(x))
    assert 30 <= hr <= 220
    assert abs(hr - 75) < 10


def test_model_outputs_valid_probability_and_label(mitdb):
    a = get_analyzer()
    x = clean_ecg(ten_s(mitdb["ecg_208"]))
    f = beat_features(x, detect_r_peaks(x))
    assert list(f.columns[:11]) == C.FEATURE_NAMES
    p = a.model.predict_proba(f[C.FEATURE_NAMES].to_numpy())[:, 1]
    assert np.all((p >= 0) & (p <= 1))
    assert set((p >= a.threshold).astype(int)) <= {0, 1}


def test_risk_healthy_vitals_is_low():
    r = risk.score(heart_rate=72, spo2=98, respiration_rate=15, abnormal_burden=0.0)
    assert r.level == risk.LOW and r.total == 0


def test_risk_critical_vitals_is_high():
    r = risk.score(heart_rate=135, spo2=88, respiration_rate=28, abnormal_burden=0.3)
    assert r.level == risk.HIGH and r.total == 12


def test_risk_single_extreme_parameter_is_moderate():
    r = risk.score(heart_rate=72, spo2=90, respiration_rate=15, abnormal_burden=0.0)
    assert r.level == risk.MODERATE and r.total == 3


def test_risk_missing_parameters_are_reported():
    r = risk.score(heart_rate=72, abnormal_burden=0.0)
    assert set(r.missing) == {"spo2", "respiration_rate"}


def test_normal_vs_abnormal_segments(mitdb):
    a = get_analyzer()
    normal = a.analyze(ten_s(mitdb["ecg_100"], 20), fs=FS)
    pvc = a.analyze(ten_s(mitdb["ecg_119"], 20), fs=FS)
    assert normal["rhythm"]["label"] == "Normal"
    assert normal["rhythm"]["abnormal_beats"] == 0
    assert pvc["rhythm"]["label"] == "Abnormal"
    s, y = mitdb["ann_119"], mitdb["sym_119"]
    win = (s >= 20 * FS) & (s < 30 * FS)
    v_times = (s[win][y[win] == "V"] - 20 * FS) / FS
    flagged = [b["t"] for b in pvc["beats"] if b["abnormal"]]
    assert len(flagged) == len(v_times) == 2
    assert all(np.min(np.abs(v_times - t)) < 0.1 for t in flagged)


def test_adc_counts_give_same_result_as_millivolts(mitdb):
    a = get_analyzer()
    mv = ten_s(mitdb["ecg_208"], 30)
    r_mv = a.analyze(mv, fs=FS, units="mV", explain=False)
    r_adc = a.analyze(mv_to_adc(mv), fs=FS, units="adc", explain=False)
    flags_mv = [b["abnormal"] for b in r_mv["beats"]]
    flags_adc = [b["abnormal"] for b in r_adc["beats"]]
    assert len(flags_mv) == len(flags_adc)
    assert np.mean(np.array(flags_mv) == np.array(flags_adc)) >= 0.9
    assert abs(r_mv["vitals"]["heart_rate_ecg"] - r_adc["vitals"]["heart_rate_ecg"]) < 2


def test_resampled_input_250hz(mitdb):
    from scipy.signal import resample_poly
    x250 = resample_poly(ten_s(mitdb["ecg_100"], 20), 25, 36)
    r = get_analyzer().analyze(x250, fs=250, explain=False)
    assert r["rhythm"]["label"] == "Normal"
    assert abs(r["vitals"]["heart_rate_ecg"] - 75) < 10


def test_unit_conversion():
    assert to_millivolts([1.0], "V")[0] == 1000.0
    counts = np.array([2048.0])
    assert to_millivolts(counts, "adc")[0] == pytest.approx(2048 / 4095 * 3.3 / 1100 * 1000)


def test_respiration_rate_from_piezo_waveform():
    fs = 25
    t = np.arange(30 * fs) / fs
    x = np.sin(2 * np.pi * (15 / 60) * t) + np.random.default_rng(1).normal(0, 0.1, t.size)
    assert respiration_rate(x, fs) == pytest.approx(15, abs=1)
    assert respiration_rate(x[: 5 * fs], fs) is None


@pytest.mark.parametrize("kwargs,code", [
    ({"lead_off": True}, "lead_off"),
    ({"ecg_override": np.zeros(3600)}, "flatline"),
    ({"ecg_override": np.zeros(500)}, "too_short"),
])
def test_signal_quality_rejection(mitdb, kwargs, code):
    ecg = kwargs.pop("ecg_override", ten_s(mitdb["ecg_100"]))
    with pytest.raises(SignalQualityError) as e:
        get_analyzer().analyze(ecg, fs=FS, **kwargs)
    assert e.value.code == code


def test_shap_explanation_present(mitdb):
    r = get_analyzer().analyze(ten_s(mitdb["ecg_119"], 20), fs=FS)
    ex = r["explanation"]
    assert len(ex["top_features"]) == 5
    assert all(f["feature"] in C.FEATURE_NAMES for f in ex["top_features"])
    assert ex["p_abnormal"] >= 0.5


def test_inference_latency_budget(mitdb):
    r = get_analyzer().analyze(ten_s(mitdb["ecg_208"]), fs=FS)
    assert r["timings_ms"]["total_ms"] < 1000
