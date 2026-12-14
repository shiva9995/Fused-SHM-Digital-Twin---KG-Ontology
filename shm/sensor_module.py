# -*- coding: utf-8 -*-
"""
Sensor module: accel_combined.csv -> windowed features -> state prediction
with SELECTABLE model + SELECTABLE uncertainty-quantification method
-> data/sensor_predictions.csv

States: 0 undamaged | 1 all braces story 1 | 2 all braces story 1+3
        3 one brace story 1 | 4 one brace story 1+3
Channels (left->right): F1:C2x,C6y,C8x,C4y | F2: same | F3: same | F4:C2x,C4y,C6x,C8y

Models (MODELS): random_forest | extra_trees | gradient_boosting | svm_rbf
UQ methods (UQ_METHODS):
  probability  - entropy + margin of the class posterior (aleatoric view)
  ensemble     - + disagreement between ensemble members (epistemic view;
                 models without internal ensemble fall back to entropy+margin)
  conformal    - split-conformal p-values on a hold-out calibration set
                 (distribution-free coverage guarantee; stores prediction set)

Timestamps: if the input CSV has a parseable time column (timestamp/time/
datetime/date/t) it is used; otherwise synthetic timestamps are generated
(spaced by the window length) and anchored so the LAST record ends at run
time. ACQ_START can pin a fixed acquisition start for reproducibility.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
import joblib

FS = 200.0            # sampling rate in Hz  (!! set to your real value)
WIN_S = 1.0           # window length (your windowing study: ~1 s is best)
SEG_WINDOWS = 10      # windows aggregated into one reported "record"
TRAIN_FRAC = 0.6      # first 60 % of each state's time series is used for training
NBANDS = 10
CONF_ALPHA = 0.05     # conformal error rate -> ~95 % coverage target
ACQ_START = None      # e.g. "2026-06-01T09:00:00"; None = anchor last record at run time
TIME_COLS = ("timestamp", "time", "datetime", "date", "t")

MODELS = {
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=0),
    "extra_trees": lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=0),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0),
    "svm_rbf": lambda: Pipeline([("scaler", StandardScaler()),
                                 ("svc", CalibratedClassifierCV(
                                     SVC(kernel="rbf", C=10, gamma="scale", random_state=0),
                                     ensemble=False))]),
}
UQ_METHODS = ["probability", "ensemble", "conformal"]

CH_NAMES = [f"F{f}_C{c}_{d}" for f, cols in [
    (1, [(2,'x'),(6,'y'),(8,'x'),(4,'y')]), (2, [(2,'x'),(6,'y'),(8,'x'),(4,'y')]),
    (3, [(2,'x'),(6,'y'),(8,'x'),(4,'y')]), (4, [(2,'x'),(4,'y'),(6,'x'),(8,'y')])]
    for c, d in cols]
STATE_TEXT = {0: "Undamaged", 1: "All braces story 1 broken",
              2: "All braces story 1+3 broken", 3: "1 brace story 1 broken",
              4: "1 brace story 1+3 broken"}
# state -> condition (ontology scale Good..Severe) per braced component
STATE_TO_COMPONENT_STATE = {
    0: {"Story1_Braces": "Good",     "Story3_Braces": "Good"},
    1: {"Story1_Braces": "Severe",   "Story3_Braces": "Good"},
    2: {"Story1_Braces": "Severe",   "Story3_Braces": "Severe"},
    3: {"Story1_Braces": "Moderate", "Story3_Braces": "Good"},
    4: {"Story1_Braces": "Moderate", "Story3_Braces": "Moderate"},
}
HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data"

# ------------------------------------------------------------------ features
def window_features(w):
    """w: (n_samples, 16) -> dict of features."""
    f = {}
    rms = np.sqrt((w ** 2).mean(0))
    freqs, P = welch(w, fs=FS, nperseg=min(len(w), 128), axis=0)
    edges = np.linspace(0, FS / 2, NBANDS + 1)
    for i, n in enumerate(CH_NAMES):
        f[f"{n}_rms"] = rms[i]
        tot = P[:, i].sum() + 1e-12
        f[f"{n}_spcentroid"] = (freqs * P[:, i]).sum() / tot
        for b in range(NBANDS):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            f[f"{n}_band{b+1}"] = np.log10(P[m, i].sum() + 1e-12)
    for d in "xy":                       # inter-floor RMS ratios (top feature in your study)
        fl = [np.mean([rms[i] for i, n in enumerate(CH_NAMES) if n.startswith(f"F{k}_") and n.endswith(f"_{d}")]) for k in (1, 2, 3, 4)]
        f[f"rmsratio_{d}_F1toF2"] = fl[0] / (fl[1] + 1e-12)
        f[f"rmsratio_{d}_F2toF3"] = fl[1] / (fl[2] + 1e-12)
        f[f"rmsratio_{d}_F3toF4"] = fl[2] / (fl[3] + 1e-12)
    return f

def window_quality(w, ref):
    """Data quality in [0,1] from missing values, flat-lined / saturated channels,
    outlier spikes and noise level relative to training reference."""
    miss = np.isnan(w).mean()
    w = np.nan_to_num(w)
    flat = (w.std(0) < 1e-6).mean()
    sat = np.mean([(np.abs(w[:, i]) >= 0.999 * np.abs(w[:, i]).max()).mean() > 0.05 for i in range(w.shape[1])])
    z = np.abs((w - w.mean(0)) / (w.std(0) + 1e-9))
    spikes = (z > 8).mean()
    rms = np.sqrt((w ** 2).mean(0))
    drift = np.mean(np.abs(np.log((rms + 1e-9) / ref)) > np.log(3))   # channel energy far from training range
    q = 1 - min(1, 5 * miss + flat + sat + 20 * spikes + 0.5 * drift)
    return float(np.clip(q, 0, 1)), dict(missing=miss, flat=flat, saturated=sat, spikes=spikes, drift=drift)

def make_windows(df):
    n = int(FS * WIN_S)
    X = df[[f"ch{i}" for i in range(16)]].to_numpy(float)
    return [X[i:i + n] for i in range(0, len(X) - n + 1, n)]

# ------------------------------------------------------------------ training
def train(csv_path=DATA / "accel_combined.csv", model_name="random_forest",
          model_path=DATA / "sensor_model.joblib"):
    if model_name not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}")
    df = pd.read_csv(csv_path)
    Xs, ys, tr = [], [], []
    for lab, g in df.groupby("label", sort=True):
        F, _ = build(g.reset_index(drop=True))
        k = int(len(F) * TRAIN_FRAC)
        Xs.append(F); ys += [int(lab)] * len(F); tr += [True] * k + [False] * (len(F) - k)
    X = pd.concat(Xs, ignore_index=True); y = np.array(ys); tr = np.array(tr)
    clf = MODELS[model_name]()
    clf.fit(X[tr], y[tr])
    # conformal calibration scores on the unseen part: s_i = 1 - p_hat(y_i)
    P_h = clf.predict_proba(X[~tr])
    idx_true = [list(clf.classes_).index(t) for t in y[~tr]]
    calib = np.sort(1 - P_h[np.arange(len(y[~tr])), idx_true])
    ref_rms = np.sqrt((df[[f"ch{i}" for i in range(16)]].to_numpy(float) ** 2).mean(0))
    acc = float((clf.predict(X[~tr]) == y[~tr]).mean())
    joblib.dump(dict(clf=clf, cols=list(X.columns), ref_rms=ref_rms, holdout_acc=acc,
                     model_name=model_name, fs=FS, win_s=WIN_S, seg=SEG_WINDOWS,
                     calib=calib, classes=[int(c) for c in clf.classes_]), model_path)
    print(f"Sensor model [{model_name}] trained; hold-out accuracy = {acc:.3f}")
    return acc

def ensure_model(model_name, csv_path=DATA / "accel_combined.csv",
                 model_path=DATA / "sensor_model.joblib"):
    """Train if missing, or if the stored model / sampling rate does not match."""
    if model_path.exists():
        b = joblib.load(model_path)
        if b.get("model_name") == model_name and abs(b.get("fs", FS) - FS) < 1e-9:
            return b
    train(csv_path, model_name, model_path)
    return joblib.load(model_path)

# ------------------------------------------------------------------ UQ helpers
def _conformal_pvals(P_mean, calib):
    """Per-class conformal p-values from calibration scores s_i = 1 - p(y_i)."""
    n = len(calib)
    s_x = 1 - P_mean                                    # score of each candidate class
    counts = n - np.searchsorted(calib, s_x, side="left")
    return (1 + counts) / (n + 1)

def _uq(uq_method, P_mean, tree_std, calib, k_classes):
    """Returns (uncertainty, extras dict)."""
    p = np.maximum(P_mean, 0); p = p / p.sum()
    srt = np.sort(p)[::-1]
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(len(p)))
    margin = float(srt[0] - srt[1])
    if uq_method == "probability":
        u = float(np.clip(0.6 * ent + 0.4 * (1 - margin), 0, 1))
        return u, dict(entropy=ent, margin=margin, epistemic_std=None,
                       prediction_set="", set_size=None)
    if uq_method == "ensemble":
        epi = float(tree_std) if tree_std is not None else 0.0
        u = float(np.clip(0.5 * ent + 0.3 * (1 - margin) + 0.2 * min(1, 4 * epi), 0, 1))
        return u, dict(entropy=ent, margin=margin, epistemic_std=epi,
                       prediction_set="", set_size=None)
    if uq_method == "conformal":
        pv = _conformal_pvals(p, calib)
        order = np.argsort(-pv)
        pset = [int(k_classes[i]) for i in order if pv[i] > CONF_ALPHA]
        u = float(np.clip(0.6 * (1 - pv.max()) + 0.4 * (len(pset) - 1) / (len(p) - 1), 0, 1))
        return u, dict(entropy=ent, margin=margin, epistemic_std=None,
                       prediction_set=",".join(map(str, pset)), set_size=len(pset))
    raise ValueError(f"unknown UQ method: {uq_method}")

# ------------------------------------------------------------------ prediction
def predict(csv_path, out_csv=DATA / "sensor_predictions.csv",
            model_path=DATA / "sensor_model.joblib", holdout_only=True,
            uq_method="ensemble", source_id="Accel_Array"):
    if uq_method not in UQ_METHODS:
        raise ValueError(f"uq_method must be one of {UQ_METHODS}")
    b = joblib.load(model_path)
    if abs(b.get("fs", FS) - FS) > 1e-9 or b.get("win_s", WIN_S) != WIN_S:
        raise RuntimeError("sampling rate/window changed since training -> retrain (ensure_model)")
    clf, cols, ref, calib = b["clf"], b["cols"], b["ref_rms"], b["calib"]
    cls = list(b["classes"])
    has_trees = hasattr(clf, "estimators_") and uq_method == "ensemble"
    df = pd.read_csv(csv_path)
    has_lab = "label" in df.columns

    # ---------- time base for record timestamps ----------
    tcol = next((c for c in df.columns if c.lower() in TIME_COLS and
                 pd.to_datetime(df[c], errors="coerce").notna().all()), None)
    times = pd.to_datetime(df[tcol]) if tcol else None
    win_len = int(FS * WIN_S)
    groups = [(lab, g.reset_index(drop=True)) for lab, g in
              (df.groupby("label") if has_lab else [(None, df)])]
    per = []
    for lab, g in groups:
        w_all = make_windows(g)
        off = int(len(w_all) * TRAIN_FRAC) if (has_lab and holdout_only) else 0
        per.append((lab, g, w_all, off))
    total_wins = sum(len(w) for _, _, w, _ in per)
    t0 = pd.Timestamp(ACQ_START) if ACQ_START else \
        pd.Timestamp.now() - pd.Timedelta(seconds=total_wins * WIN_S)
    if tcol is None and ACQ_START is None:
        print(f"No time column -> synthetic timestamps, last record ends {t0}")

    recs = []
    base = 0                                    # global window counter across groups
    for lab, g, wins_all, off in per:
        wins = wins_all[off:]
        if has_lab and holdout_only:            # only unseen part of each state
            wins = wins_all[off:]
        F = pd.DataFrame([window_features(np.nan_to_num(w)) for w in wins])[cols]
        P = clf.predict_proba(F)
        tree_P = np.stack([t.predict_proba(F.values) for t in clf.estimators_]) if has_trees else None
        Q = [window_quality(w, ref)[0] for w in wins]
        for s in range(0, len(wins) - SEG_WINDOWS + 1, SEG_WINDOWS):
            sl = slice(s, s + SEG_WINDOWS)
            p = P[sl].mean(0); k = int(np.argmax(p))
            tree_std = float(tree_P[:, sl, k].mean(1).std()) if tree_P is not None else None
            u, ex = _uq(uq_method, p, tree_std, calib, cls)
            quality = float(np.mean(Q[sl]))
            conf = float(np.sort(p)[::-1][0])
            reliability = float(np.clip(quality * (1 - u), 0, 1))
            pred = int(cls[k])
            # record timestamp = end of the record
            if times is not None:
                end_row = min((off + s + SEG_WINDOWS) * win_len, len(g)) - 1
                t = times.iloc[max(end_row, 0)]
            else:
                t = t0 + pd.Timedelta(seconds=(base + off + s + SEG_WINDOWS) * WIN_S)
            r = dict(record_id=f"Sensor_{len(recs)+1:04d}", source=source_id,
                     model_name=b["model_name"], uq_method=uq_method,
                     timestamp=t.isoformat(timespec="seconds"),
                     true_state=lab if has_lab else "", pred_state=pred,
                     pred_description=STATE_TEXT[pred], confidence=round(conf, 4),
                     data_quality=round(quality, 4), uncertainty=round(u, 4),
                     reliability=round(reliability, 4), n_windows=SEG_WINDOWS,
                     prediction_set=ex["prediction_set"], set_size=ex["set_size"],
                     entropy=round(ex["entropy"], 4), margin=round(ex["margin"], 4),
                     epistemic_std=None if ex["epistemic_std"] is None else round(ex["epistemic_std"], 4))
            for c, pp in zip(cls, p): r[f"p_state{int(c)}"] = round(float(pp), 4)
            recs.append(r)
        base += len(wins_all)
    out = pd.DataFrame(recs); out.to_csv(out_csv, index=False)
    print(f"Wrote {len(out)} sensor records -> {out_csv}  (model={b['model_name']}, uq={uq_method})")
    if has_lab:
        print(f"Record-level accuracy: {(out.true_state.astype(int) == out.pred_state).mean():.3f}")
    return out

# ------------------------------------------------------------------ features builder
def build(df):
    rows, qs = [], []
    for w in make_windows(df):
        rows.append(window_features(np.nan_to_num(w)))
        qs.append(w)
    return pd.DataFrame(rows), qs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA / "accel_combined.csv"))
    ap.add_argument("--model", default="random_forest", choices=list(MODELS))
    ap.add_argument("--uq", default="ensemble", choices=UQ_METHODS)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--all", action="store_true", help="predict on all data (incl. training part)")
    a = ap.parse_args()
    if a.retrain or not (DATA / "sensor_model.joblib").exists():
        train(a.csv, a.model)
    predict(a.csv, holdout_only=not a.all, uq_method=a.uq)
