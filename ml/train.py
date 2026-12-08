from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             average_precision_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config as C
from .dataset import build_feature_table, load_record, patient_split, BEAT_SYMBOLS
from .features import beat_features, detect_r_peaks
from .preprocessing import clean_ecg

log = logging.getLogger("ml.train")


def make_models(pos_weight: float) -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=3000, random_state=C.RANDOM_STATE)),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=4, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=C.RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.9,
            colsample_bytree=0.9, scale_pos_weight=pos_weight, eval_metric="logloss",
            n_jobs=-1, random_state=C.RANDOM_STATE),
    }


def binary_metrics(y, prob, threshold=0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob) if len(set(y)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y, prob) if len(set(y)) > 1 else float("nan"),
        "threshold": threshold,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def best_f1_threshold(y, prob) -> float:
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(t[i])


def rounded(d):
    if isinstance(d, dict):
        return {k: rounded(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [rounded(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return round(float(d), 4)
    if isinstance(d, np.integer):
        return int(d)
    return d


def detector_in_loop(model, threshold, records, tol_s=0.15):
    tol = int(tol_s * C.FS)
    tp_det = fn_det = fp_det = 0
    ys, ps = [], []
    for r in records:
        sig, fs, _, ann_samples, ann_symbols = load_record(r)
        clean = clean_ecg(sig, fs)
        peaks = detect_r_peaks(clean, fs)
        idx = np.searchsorted(peaks, ann_samples)
        matched_peak = np.full(len(ann_samples), -1)
        for k, (a, i) in enumerate(zip(ann_samples, idx)):
            cands = [j for j in (i - 1, i) if 0 <= j < len(peaks)]
            if not cands:
                continue
            j = min(cands, key=lambda j: abs(peaks[j] - a))
            if abs(peaks[j] - a) <= tol:
                matched_peak[k] = j
        used = set(matched_peak[matched_peak >= 0].tolist())
        tp_det += len(used)
        fn_det += int((matched_peak < 0).sum())
        fp_det += len(peaks) - len(used)
        feats = beat_features(clean, peaks, fs).set_index("peak_index")
        for k, j in enumerate(matched_peak):
            aami = C.SYMBOL_TO_AAMI.get(ann_symbols[k], "Q")
            if j < 0 or aami not in C.BINARY_MAP or j not in feats.index:
                continue
            ys.append(C.BINARY_MAP[aami])
            ps.append(feats.loc[j, C.FEATURE_NAMES].to_numpy(dtype=float))
    X = np.vstack(ps)
    y = np.asarray(ys)
    prob = model.predict_proba(X)[:, 1]
    return {
        "qrs_sensitivity": tp_det / (tp_det + fn_det),
        "qrs_ppv": tp_det / (tp_det + fp_det),
        "beats_classified": int(len(y)),
        "metrics_default": binary_metrics(y, prob, 0.5),
        "metrics_tuned": binary_metrics(y, prob, threshold),
    }


def make_figures(table, test_records, results, rf, X_test, shap_vals, cv_df, ablation, thr, norm_ablation):
    from .plotting import setup, MODEL_COLORS, SERIES, TEXT_2, CRITICAL
    plt = setup()
    F = C.FIGURE_DIR
    F.mkdir(parents=True, exist_ok=True)

    sig, fs, _, s, sym = load_record("208")
    seg = slice(int(60 * fs), int(66 * fs))
    clean = clean_ecg(sig, fs)
    t = np.arange(seg.stop - seg.start) / fs
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True)
    ax[0].plot(t, sig[seg], color=TEXT_2, lw=1)
    ax[0].set_title("Raw MLII lead - record 208")
    ax[0].set_ylabel("mV")
    ax[1].plot(t, clean[seg], color=SERIES[0], lw=1)
    inwin = (s >= seg.start) & (s < seg.stop)
    for smp, sy in zip(s[inwin], sym[inwin]):
        col = CRITICAL if C.SYMBOL_TO_AAMI.get(sy, "Q") != "N" else SERIES[2]
        ax[1].plot((smp - seg.start) / fs, clean[smp], "o", ms=6, color=col,
                   markeredgecolor="white", markeredgewidth=1.2)
        ax[1].annotate(sy, ((smp - seg.start) / fs, clean[smp]), xytext=(0, 6),
                       textcoords="offset points", ha="center", fontsize=8, color=TEXT_2)
    ax[1].set_title("After 0.5-40 Hz band-pass + 50 Hz notch, with annotated R-peaks")
    ax[1].set_ylabel("mV")
    ax[1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(F / "fig_preprocessing.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    tt = (np.arange(2 * C.HALF_WIN) - C.HALF_WIN) / fs * 1000
    for label, cls, col in [("Normal (N)", "N", SERIES[0]), ("Ventricular (V)", "V", SERIES[1])]:
        wins = [clean[p - C.HALF_WIN:p + C.HALF_WIN] for p, sy in zip(s, sym)
                if C.SYMBOL_TO_AAMI.get(sy) == cls and C.HALF_WIN <= p < len(clean) - C.HALF_WIN]
        W = np.vstack(wins)
        m, sd = W.mean(0), W.std(0)
        ax.plot(tt, m, color=col, label=f"{label}, n={len(W)}")
        ax.fill_between(tt, m - sd, m + sd, color=col, alpha=0.15, lw=0)
    ax.set_xlabel("Time relative to R-peak (ms)")
    ax.set_ylabel("mV")
    ax.set_title("Beat window (+/-0.5 s): mean +/- 1 SD, record 208")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(F / "fig_beat_templates.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    counts = table["aami"].value_counts().reindex(["N", "S", "V", "F"])
    names = {"N": "N - normal", "S": "S - supraventric.", "V": "V - ventricular", "F": "F - fusion"}
    bars = ax.barh([names[k] for k in counts.index], counts.values,
                   color=[SERIES[0]] + [SERIES[1]] * 3, height=0.6)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_width() + 800, b.get_y() + b.get_height() / 2, f"{v:,}", va="center",
                fontsize=8, color=TEXT_2)
    ax.invert_yaxis()
    ax.set_xlabel("Beats")
    ax.set_title("Beats per AAMI class (blue = Normal target, orange = Abnormal)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.15)
    fig.tight_layout()
    fig.savefig(F / "fig_class_distribution.png")
    plt.close(fig)

    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        for name, r in results.items():
            y, p = r["y"], r["prob"]
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, color=MODEL_COLORS[name], label=f"{name} (AUC {r['test']['roc_auc']:.3f})")
            else:
                pr, rc, _ = precision_recall_curve(y, p)
                ax.plot(rc, pr, color=MODEL_COLORS[name], label=f"{name} (AP {r['test']['pr_auc']:.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], ls="--", lw=1, color=TEXT_2)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate (recall)")
            ax.set_title("ROC curves - held-out test patients")
        else:
            ax.axhline(np.mean(results["Random Forest"]["y"]), ls="--", lw=1, color=TEXT_2)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title("Precision-recall - held-out test patients")
        ax.legend(loc="lower right" if kind == "roc" else "upper right", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        fig.tight_layout()
        fig.savefig(F / f"fig_{kind}.png")
        plt.close(fig)

    cm = results["Random Forest"]["test_tuned"]["confusion"]
    M = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    rowsum = M.sum(1, keepdims=True)
    ax.imshow(M / rowsum, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = M[i, j] / rowsum[i, 0]
            ax.text(j, i, f"{M[i, j]:,}\n({frac:.1%})", ha="center", va="center", fontsize=9,
                    color="white" if frac > 0.6 else "#191919")
    ax.set_xticks([0, 1], ["Normal", "Abnormal"])
    ax.set_yticks([0, 1], ["Normal", "Abnormal"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    ax.set_title(f"Random Forest, threshold {thr:.2f}")
    fig.tight_layout()
    fig.savefig(F / "fig_confusion_rf.png")
    plt.close(fig)

    metrics = ["precision", "recall", "specificity", "f1", "roc_auc"]
    labels = ["Precision", "Recall", "Specificity", "F1", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    w = 0.26
    x = np.arange(len(metrics))
    for k, (name, r) in enumerate(results.items()):
        vals = [r["test"][m] for m in metrics]
        ax.bar(x + (k - 1) * w, vals, width=w - 0.02, color=MODEL_COLORS[name], label=name)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on held-out patients (threshold 0.5)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(F / "fig_model_comparison.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    names = list(ablation)
    y0 = np.arange(len(names))
    ax.barh(y0 + 0.18, [ablation[n]["morphology_only"] for n in names], height=0.34,
            color=SERIES[0], label="7 morphology features")
    ax.barh(y0 - 0.18, [ablation[n]["all_features"] for n in names], height=0.34,
            color=SERIES[1], label="+ 4 RR-context features")
    for i, n in enumerate(names):
        ax.text(ablation[n]["morphology_only"] + 0.005, i + 0.18, f"{ablation[n]['morphology_only']:.3f}",
                va="center", fontsize=8, color=TEXT_2)
        ax.text(ablation[n]["all_features"] + 0.005, i - 0.18, f"{ablation[n]['all_features']:.3f}",
                va="center", fontsize=8, color=TEXT_2)
    ax.set_yticks(y0, names)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Test ROC-AUC")
    ax.set_title("Feature ablation")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(F / "fig_ablation.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    names = list(norm_ablation)
    y0 = np.arange(len(names))
    for off, key, col, lab in [(0.18, "raw", SERIES[0], "Raw amplitude (mid-semester features)"),
                               (-0.18, "normalised", SERIES[1], "Local amplitude normalisation")]:
        vals = [norm_ablation[n][key]["f1"] for n in names]
        ax.barh(y0 + off, vals, height=0.34, color=col, label=lab)
        for i, v in enumerate(vals):
            ax.text(v + 0.008, i + off, f"{v:.3f}", va="center", fontsize=8, color=TEXT_2)
    ax.set_yticks(y0, names)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Test F1-score (Abnormal class, threshold 0.5)")
    ax.set_title("Effect of amplitude normalisation")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(F / "fig_normalisation.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    for k, name in enumerate(results):
        vals = cv_df[cv_df.model == name]["roc_auc"].to_numpy()
        ax.scatter(np.full(len(vals), k) + np.linspace(-0.08, 0.08, len(vals)), vals, s=36,
                   color=MODEL_COLORS[name], edgecolor="white", linewidth=1.2, zorder=3)
        ax.hlines(vals.mean(), k - 0.25, k + 0.25, color=TEXT_2, lw=2, zorder=2)
    ax.set_xticks(range(len(results)), list(results))
    ax.set_ylabel("Fold ROC-AUC")
    ax.set_title(f"{C.CV_FOLDS}-fold patient-grouped cross-validation (bar = mean)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(F / "fig_cv.png")
    plt.close(fig)

    y, p = results["Random Forest"]["y"], results["Random Forest"]["prob"]
    ths = np.linspace(0.05, 0.95, 91)
    prec = [precision_score(y, p >= t, zero_division=0) for t in ths]
    rec = [recall_score(y, p >= t) for t in ths]
    f1s = [f1_score(y, p >= t) for t in ths]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.plot(ths, prec, color=SERIES[0], label="Precision")
    ax.plot(ths, rec, color=SERIES[1], label="Recall")
    ax.plot(ths, f1s, color=SERIES[2], label="F1")
    ax.axvline(thr, color=TEXT_2, ls="--", lw=1)
    ax.text(thr + 0.01, 0.05, f"deployed threshold {thr:.2f}\n(chosen on training CV)", fontsize=8, color=TEXT_2)
    ax.set_xlabel("Decision threshold on P(Abnormal)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Random Forest threshold trade-off (test patients)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "fig_threshold.png")
    plt.close(fig)

    imp = np.abs(shap_vals).mean(0)
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.barh(np.array(C.FEATURE_NAMES)[order], imp[order], color=SERIES[0], height=0.6)
    for i, v in enumerate(imp[order]):
        ax.text(v + imp.max() * 0.01, i, f"{v:.4f}", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("Mean |SHAP value| (impact on P(Abnormal))")
    ax.set_title("Global feature importance - Random Forest")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, imp.max() * 1.18)
    fig.tight_layout()
    fig.savefig(F / "fig_shap_bar.png")
    plt.close(fig)

    import shap
    shap.summary_plot(shap_vals, X_test, feature_names=C.FEATURE_NAMES, show=False,
                      plot_size=(6.4, 4.2), max_display=11)
    plt.title("SHAP values per beat (colour = feature value)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(F / "fig_shap_beeswarm.png")
    plt.close("all")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train, evaluate and export the rhythm classifier.")
    ap.add_argument("--refresh", action="store_true", help="rebuild beat features from raw records")
    ap.add_argument("--skip-detector-eval", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    table = build_feature_table(refresh=args.refresh)
    train_recs, test_recs = patient_split()
    tr = table[table.record.isin(train_recs)].reset_index(drop=True)
    te = table[table.record.isin(test_recs)].reset_index(drop=True)
    Xtr, ytr, gtr = tr[C.FEATURE_NAMES].to_numpy(), tr.label.to_numpy(), tr.subject.to_numpy()
    Xte, yte = te[C.FEATURE_NAMES].to_numpy(), te.label.to_numpy()
    pos_weight = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    log.info("train %d beats / %d records; test %d beats / %d records",
             len(tr), len(train_recs), len(te), len(test_recs))

    models = make_models(pos_weight)

    gkf = GroupKFold(n_splits=C.CV_FOLDS)
    cv_rows, oof = [], {n: np.zeros(len(ytr)) for n in models}
    for fold, (a, b) in enumerate(gkf.split(Xtr, ytr, gtr)):
        for name, m in models.items():
            mm = clone(m).fit(Xtr[a], ytr[a])
            p = mm.predict_proba(Xtr[b])[:, 1]
            oof[name][b] = p
            met = binary_metrics(ytr[b], p)
            cv_rows.append({"model": name, "fold": fold, **{k: met[k] for k in
                            ("precision", "recall", "specificity", "f1", "roc_auc")}})
        log.info("CV fold %d done", fold)
    cv_df = pd.DataFrame(cv_rows)
    cv_summary = {n: {m: {"mean": cv_df[cv_df.model == n][m].mean(), "std": cv_df[cv_df.model == n][m].std()}
                      for m in ("precision", "recall", "specificity", "f1", "roc_auc")} for n in models}
    rf_threshold = best_f1_threshold(ytr, oof["Random Forest"])
    log.info("RF threshold from OOF F1: %.3f", rf_threshold)

    results = {}
    for name, m in models.items():
        t0 = time.perf_counter()
        fitted = clone(m).fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        prob = fitted.predict_proba(Xte)[:, 1]
        thr = rf_threshold if name == "Random Forest" else best_f1_threshold(ytr, oof[name])
        results[name] = {"model": fitted, "y": yte, "prob": prob, "fit_seconds": fit_s,
                         "test": binary_metrics(yte, prob, 0.5),
                         "test_tuned": binary_metrics(yte, prob, thr)}
        log.info("%s test AUC %.3f F1 %.3f", name, results[name]["test"]["roc_auc"], results[name]["test"]["f1"])

    ablation = {}
    morph_idx = [C.FEATURE_NAMES.index(f) for f in C.MORPHOLOGY_FEATURES]
    for name, m in models.items():
        mm = clone(m).fit(Xtr[:, morph_idx], ytr)
        ablation[name] = {"morphology_only": roc_auc_score(yte, mm.predict_proba(Xte[:, morph_idx])[:, 1]),
                          "all_features": results[name]["test"]["roc_auc"]}

    def raw_amp(df):
        X = df[C.FEATURE_NAMES].copy()
        for f in C.AMPLITUDE_FEATURES:
            X[f] = X[f] * df["amp_ref"]
        return X.to_numpy()
    Xtr_raw, Xte_raw = raw_amp(tr), raw_amp(te)
    norm_ablation = {}
    for name, m in models.items():
        mm = clone(m).fit(Xtr_raw, ytr)
        raw_met = binary_metrics(yte, mm.predict_proba(Xte_raw)[:, 1])
        norm_ablation[name] = {"raw": {k: raw_met[k] for k in ("precision", "recall", "specificity", "f1", "roc_auc")},
                               "normalised": {k: results[name]["test"][k] for k in
                                              ("precision", "recall", "specificity", "f1", "roc_auc")}}

    rf = results["Random Forest"]["model"]
    rf.set_params(n_jobs=1)

    pred_rf = (results["Random Forest"]["prob"] >= rf_threshold).astype(int)
    per_class = {c: {"n": int((te.aami == c).sum()),
                     "flagged_abnormal": float(pred_rf[te.aami.to_numpy() == c].mean())}
                 for c in ["N", "S", "V", "F"] if (te.aami == c).any()}

    one = Xte[:1]
    t0 = time.perf_counter()
    for _ in range(200):
        rf.predict_proba(one)
    lat_single_ms = (time.perf_counter() - t0) / 200 * 1000
    batch = Xte[:12]
    t0 = time.perf_counter()
    for _ in range(100):
        rf.predict_proba(batch)
    lat_batch_ms = (time.perf_counter() - t0) / 100 * 1000

    import shap
    rng = np.random.default_rng(C.RANDOM_STATE)
    idx = np.concatenate([rng.choice(np.where(yte == 0)[0], 1500, replace=False),
                          rng.choice(np.where(yte == 1)[0], 500, replace=False)])
    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(Xte[idx])
    sv = sv[:, :, 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
    shap_global = dict(sorted(zip(C.FEATURE_NAMES, np.abs(sv).mean(0)), key=lambda kv: -kv[1]))
    probs_s = rf.predict_proba(Xte[idx])[:, 1]
    cand = np.where(yte[idx] == 1)[0]
    k = cand[np.argsort(probs_s[cand])[len(cand) // 2 + len(cand) // 4]]
    local = sorted(zip(C.FEATURE_NAMES, Xte[idx][k], sv[k]), key=lambda t: -abs(t[2]))[:5]
    local_example = {"record": te.record.iloc[idx[k]], "symbol": te.symbol.iloc[idx[k]],
                     "p_abnormal": float(probs_s[k]),
                     "top": [{"feature": f, "value": float(v), "shap": float(s)} for f, v, s in local]}

    din = None
    if not args.skip_detector_eval:
        din = detector_in_loop(rf, rf_threshold, test_recs)
        log.info("detector-in-loop: Se %.4f PPV %.4f", din["qrs_sensitivity"], din["qrs_ppv"])

    make_figures(table, test_recs, results, rf, Xte[idx], sv, cv_df, ablation, rf_threshold, norm_ablation)

    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": rf, "model_name": "RandomForestClassifier", "feature_names": C.FEATURE_NAMES,
        "threshold": rf_threshold, "fs": C.FS, "version": datetime.now(timezone.utc).strftime("rf-%Y%m%d"),
        "train_records": train_recs, "test_records": test_recs,
        "test_metrics": results["Random Forest"]["test_tuned"],
    }
    joblib.dump(bundle, C.MODEL_PATH, compress=3)
    ab = table.groupby("aami").size().to_dict()
    metrics = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"records": len(C.MITDB_RECORDS), "subjects": 47, "beats": len(table),
                    "normal": int((table.label == 0).sum()), "abnormal": int((table.label == 1).sum()),
                    "aami_counts": ab,
                    "train_records": train_recs, "test_records": test_recs,
                    "train_beats": len(tr), "test_beats": len(te),
                    "train_abnormal": int(ytr.sum()), "test_abnormal": int(yte.sum())},
        "cv": cv_summary,
        "test": {n: {"default": r["test"], "tuned": r["test_tuned"], "fit_seconds": r["fit_seconds"]}
                 for n, r in results.items()},
        "rf_threshold": rf_threshold,
        "per_class_rf": per_class,
        "ablation": ablation,
        "normalisation_ablation": norm_ablation,
        "latency_ms": {"rf_single_beat": lat_single_ms, "rf_batch_12_beats": lat_batch_ms},
        "shap_global": shap_global,
        "shap_local_example": local_example,
        "detector_in_loop": din,
        "model_file_mb": C.MODEL_PATH.stat().st_size / 1e6,
    }
    C.METRICS_PATH.write_text(json.dumps(rounded(metrics), indent=2))
    log.info("saved %s and %s", C.MODEL_PATH, C.METRICS_PATH)


if __name__ == "__main__":
    main()
