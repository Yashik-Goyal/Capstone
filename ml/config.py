from __future__ import annotations

import os
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(os.environ.get("BIOTWIN_ARTIFACT_DIR", ML_DIR / "artifacts"))
FIGURE_DIR = ARTIFACT_DIR / "figures"
MODEL_PATH = ARTIFACT_DIR / "rhythm_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
FEATURE_CACHE = ARTIFACT_DIR / "beat_features.csv.gz"
MITDB_DIR = Path(os.environ.get("MITDB_DIR", ML_DIR.parent / "data" / "mitdb"))

FS = 360
BANDPASS_HZ = (0.5, 40.0)
BANDPASS_ORDER = 4
NOTCH_HZ = 50.0
NOTCH_Q = 30.0
BEAT_HALF_WINDOW_S = 0.5
HALF_WIN = int(round(FS * BEAT_HALF_WINDOW_S))
LOCAL_RR_BEATS = 5
NORMALIZE_AMPLITUDE = True
AMP_NORM_BEATS = 11
MIN_SEGMENT_S = 5.0
PREFERRED_LEAD = "MLII"

AAMI_CLASSES = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
    "Q": ["/", "f", "Q"],
}
SYMBOL_TO_AAMI = {s: c for c, syms in AAMI_CLASSES.items() for s in syms}
BINARY_MAP = {"N": 0, "S": 1, "V": 1, "F": 1}
CLASS_NAMES = ["Normal", "Abnormal"]

MITDB_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]
SUBJECT_OF = {r: ("201" if r == "202" else r) for r in MITDB_RECORDS}
SPLIT_SEED = 42
N_TEST_RECORDS = 12
CV_FOLDS = 5

AMPLITUDE_FEATURES = ["mean_amplitude", "std_amplitude", "max_amplitude",
                      "min_amplitude", "peak_to_peak"]
MORPHOLOGY_FEATURES = [
    "mean_amplitude", "std_amplitude", "max_amplitude", "min_amplitude",
    "peak_to_peak", "skewness", "kurtosis",
]
RR_FEATURES = ["prev_rr", "next_rr", "rr_ratio", "local_rr_mean"]
FEATURE_NAMES = MORPHOLOGY_FEATURES + RR_FEATURES

AD8232_GAIN = 1100.0
ESP32_ADC_BITS = 12
ESP32_ADC_VREF = 3.3

RANDOM_STATE = 42
