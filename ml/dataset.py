from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .features import beat_features
from .preprocessing import clean_ecg

log = logging.getLogger(__name__)

BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")


def load_record(record: str, data_dir: Path = C.MITDB_DIR):
    import wfdb

    path = str(Path(data_dir) / record)
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    leads = list(rec.sig_name)
    if C.PREFERRED_LEAD in leads:
        ch = leads.index(C.PREFERRED_LEAD)
    else:
        ch = 0
        log.info("record %s has no %s, using %s", record, C.PREFERRED_LEAD, leads[0])
    sig = rec.p_signal[:, ch].astype(float)
    mask = np.array([s in BEAT_SYMBOLS for s in ann.symbol])
    samples = np.asarray(ann.sample)[mask]
    symbols = np.asarray(ann.symbol)[mask]
    return sig, rec.fs, leads[ch], samples, symbols


def record_features(record: str, data_dir: Path = C.MITDB_DIR) -> pd.DataFrame:
    sig, fs, lead, samples, symbols = load_record(record, data_dir)
    assert fs == C.FS, f"unexpected fs {fs}"
    clean = clean_ecg(sig, fs)
    feats = beat_features(clean, samples, fs)
    sym = symbols[feats["peak_index"].to_numpy()]
    aami = np.array([C.SYMBOL_TO_AAMI.get(s, "Q") for s in sym])
    feats["symbol"] = sym
    feats["aami"] = aami
    feats = feats[np.isin(aami, list(C.BINARY_MAP))].copy()
    feats["label"] = feats["aami"].map(C.BINARY_MAP).astype(int)
    feats["record"] = record
    feats["subject"] = C.SUBJECT_OF[record]
    feats["lead"] = lead
    return feats.drop(columns=["peak_index"])


def build_feature_table(data_dir: Path = C.MITDB_DIR, cache: Path | None = C.FEATURE_CACHE,
                        refresh: bool = False) -> pd.DataFrame:
    if cache is not None and Path(cache).exists() and not refresh:
        return pd.read_csv(cache, dtype={"record": str, "subject": str})
    frames = []
    for r in C.MITDB_RECORDS:
        df = record_features(r, data_dir)
        log.info("record %s: %d beats (%d abnormal)", r, len(df), int(df.label.sum()))
        frames.append(df)
    table = pd.concat(frames, ignore_index=True)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache, index=False, compression="gzip")
    return table


def patient_split(seed: int = C.SPLIT_SEED, n_test: int = C.N_TEST_RECORDS):
    rng = np.random.default_rng(seed)
    subjects = sorted(set(C.SUBJECT_OF.values()))
    rng.shuffle(subjects)
    test, train = [], []
    for s in subjects:
        recs = [r for r in C.MITDB_RECORDS if C.SUBJECT_OF[r] == s]
        if len(test) + len(recs) <= n_test:
            test.extend(recs)
        else:
            train.extend(recs)
    return sorted(train), sorted(test)
