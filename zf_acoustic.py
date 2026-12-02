#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# MV2, Munim, Inc. Made with AI agents working in MV2's name.
"""Stage ZF2 of zebra-finch-semantic-test (see PREREG-ZF2.md).

Question: does the 'semantic magnet' of Elie et al. 2025 (Science 389:1210) survive when
the single spectrogram-LDA acoustic baseline is replaced by stronger acoustic models built
from the authors' own per-call acoustic feature table (data/acoustic/vocParamTable.h5)?

Subcommands:
  fetch --data-dir D --out-dir O   download + md5-check the authors' archive (stage-1 code)
  run   --data-dir D --out-dir O   acoustic models, behaviour matrix, exact tests, grade

Only numpy is imported at module level (plus the pinned stage-1 module) so the unit tests
run with numpy alone.
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback
import zipfile

import numpy as np

if os.path.isdir("/tmp/zfdep") and "/tmp/zfdep" not in sys.path:
    sys.path.append("/tmp/zfdep")
import zf_semantic as zs  # noqa: E402  (pinned by fetch_dep.py, git blob acaf3f9)

SEED = 20261202
N_FOLDS = 10
N_CAL = 200
FEATURES = ["fund", "cvfund", "maxfund", "minfund", "F1", "F2", "F3", "sal",
            "meanS", "stdS", "skewS", "kurtS", "entS", "q1", "q2", "q3",
            "meanT", "stdT", "skewT", "kurtT", "entT", "duration"]
AMP_FEATURES = ["rms", "maxAmp"]
CLASSIFIERS = ["lda", "qda", "rf", "hgb", "knn"]
FREE = ["cent", "bhat"]
JOINT = ["authors"] + CLASSIFIERS + FREE
LABEL_MAP = {"ag": "Ag", "-a": "Ag", "be": "Be", "dc": "DC", "di": "Di", "lt": "LT",
             "ne": "Ne", "so": "So", "song": "So", "te": "Te", "th": "Th", "tu": "Tu",
             "wh": "Wh"}
# Stage-1 partial_T with song (zf-semantic-v1 results.json); the behaviour matrix must
# reproduce it exactly before anything else is graded.
T_STAGE1_WITH_SONG = 18.996424923391213
AUC_BEH_STAGE1 = 0.8945578231292517
AUC_AC_STAGE1 = 0.7040816326530612
SPEARMAN_STAGE1 = 0.3231601731601732
MIN_CALLS, MIN_BIRDS_TYPE, MIN_BIRDS = 20, 3, 10


# ----------------------------------------------------------------------------- helpers

def norm_label(x):
    if isinstance(x, bytes):
        x = x.decode("utf-8", "replace")
    if x is None:
        return None
    return LABEL_MAP.get(str(x).strip().lower())


def partial_T_multi(y, Xcov, S):
    """Semantic coefficient (positive = same-group pairs closer) in y ~ 1 + Xcov + s, for
    every row s of S. Xcov: (n,) or (n, k) covariates. Same sign convention as stage 1."""
    y = np.asarray(y, dtype=float)
    Xc = np.asarray(Xcov, dtype=float)
    if Xc.ndim == 1:
        Xc = Xc[:, None]
    X = np.column_stack([np.ones(y.size), Xc])
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    S = np.atleast_2d(np.asarray(S, dtype=float))
    yr = y - H @ y
    Sr = S - S @ H
    num = Sr @ yr
    den = np.sum(Sr * Sr, axis=1)
    T = np.full(S.shape[0], np.nan)
    ok = den > 1e-12
    T[ok] = -num[ok] / den[ok]
    return T


def calibrate(y, Xcov, s, S_all, rng, n=N_CAL):
    """Rank-scale worlds with no semantic term (false-positive rate) and with a term of one
    residual SD (power), as in stage 1, for any number of acoustic covariates."""
    y = np.asarray(y, dtype=float)
    Xc = np.asarray(Xcov, dtype=float)
    if Xc.ndim == 1:
        Xc = Xc[:, None]
    X = np.column_stack([np.ones(y.size), Xc])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    yhat = X @ beta
    dof = max(1, y.size - int(np.linalg.matrix_rank(X)))
    sigma = float(np.sqrt(np.sum((y - yhat) ** 2) / dof))
    null_p, pow_p = [], []
    for _ in range(n):
        y0 = yhat + rng.normal(0.0, sigma, size=y.size)
        null_p.append(zs.exact_p(partial_T_multi(y0, Xc, S_all),
                                 float(partial_T_multi(y0, Xc, s[None, :])[0])))
        y1 = y0 - sigma * s
        pow_p.append(zs.exact_p(partial_T_multi(y1, Xc, S_all),
                                float(partial_T_multi(y1, Xc, s[None, :])[0])))
    return {"worlds": n, "sigma_rank": sigma,
            "null_fpr_05": float(np.mean(np.array(null_p) <= 0.05)),
            "power_05_delta_sigma": float(np.mean(np.array(pow_p) <= 0.05))}


def confusion_counts(y_true, y_pred, labels):
    pos = {l: i for i, l in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)))
    for t, p in zip(y_true, y_pred):
        C[pos[t], pos[p]] += 1.0
    return C


def balanced_acc(C):
    C = np.asarray(C, dtype=float)
    rs = C.sum(axis=1)
    ok = rs > 0
    return float(np.mean(np.diag(C)[ok] / rs[ok]))


def lor_distance(C):
    """The authors' log2 odds-ratio acoustic distance, symmetrised, zero diagonal."""
    return zs.sym_offdiag(zs.acoustic_lor(np.asarray(C, dtype=float)))


def bhattacharyya(m1, c1, m2, c2):
    m1, m2 = np.asarray(m1, float), np.asarray(m2, float)
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    c = (c1 + c2) / 2.0
    d = m1 - m2
    term1 = 0.125 * float(d @ np.linalg.solve(c, d))
    _, ld = np.linalg.slogdet(c)
    _, ld1 = np.linalg.slogdet(c1)
    _, ld2 = np.linalg.slogdet(c2)
    return term1 + 0.5 * (ld - 0.5 * (ld1 + ld2))


def standardize_impute(X):
    X = np.array(X, dtype=float)
    X[~np.isfinite(X)] = np.nan
    keep = ~np.all(np.isnan(X), axis=0)
    X = X[:, keep]
    med = np.nanmedian(X, axis=0)
    r, c = np.where(np.isnan(X))
    X[r, c] = med[c]
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd, keep


def centroid_distance(Z, y, birds, labels):
    """Euclidean distance between bird-balanced class means (mean of per-bird means)."""
    y = np.asarray(y)
    birds = np.asarray(birds)
    means = []
    for lab in labels:
        m = y == lab
        bm = [Z[m & (birds == b)].mean(axis=0) for b in np.unique(birds[m])]
        means.append(np.mean(bm, axis=0))
    M = np.array(means)
    D = np.sqrt(((M[:, None, :] - M[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(D, 0.0)
    return D


def bhattacharyya_distance(Z, y, labels):
    from sklearn.covariance import LedoitWolf
    y = np.asarray(y)
    stats = []
    for lab in labels:
        Zl = Z[y == lab]
        stats.append((Zl.mean(axis=0), LedoitWolf().fit(Zl).covariance_))
    k = len(labels)
    D = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            D[i, j] = D[j, i] = bhattacharyya(stats[i][0], stats[i][1],
                                              stats[j][0], stats[j][1])
    return D


def positive_shift(D):
    """Shift a distance matrix so every off-diagonal entry is positive (for Q only)."""
    off = zs.upper_vec(D)
    sd = float(np.std(off)) or 1.0
    B = np.array(D, dtype=float) - (off.min() - 0.1 * sd)
    np.fill_diagonal(B, 0.0)
    return B


def headline2(ac_ok, beh_ok, p_strong, p_best, p_joint):
    if not ac_ok:
        return "ACOUSTIC_LOADER_STOP"
    if not beh_ok:
        return "BEHAVIOUR_NOT_REPRODUCED"
    ps = [p_strong, p_best, p_joint]
    if any(p is None or not np.isfinite(p) for p in ps):
        return "ANALYSIS_STOP"
    n = sum(1 for p in ps if p <= 0.05)
    if n == 3:
        return "HOLDS_ALL"
    if n == 0:
        return "EXPLAINED_BY_ACOUSTICS"
    return "HOLDS_PARTLY"


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _dump(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=_jd)


# ----------------------------------------------------------------------------- acoustic

def describe_mat(path):
    out = {"file": os.path.basename(path), "size": os.path.getsize(path)}
    try:
        import scipy.io
        m = scipy.io.loadmat(path)
        out["keys"] = {k: [type(v).__name__, list(getattr(v, "shape", ()))]
                       for k, v in m.items() if not k.startswith("__")}
    except Exception as e:
        out["loadmat_error"] = repr(e)[:200]
        try:
            import h5py
            ks = {}

            def visit(name, obj):
                if len(ks) < 200:
                    ks[name] = list(getattr(obj, "shape", ()) or ())

            with h5py.File(path, "r") as f:
                f.visititems(visit)
            out["h5_keys"] = ks
        except Exception as e2:
            out["h5_error"] = repr(e2)[:200]
    return out


def load_calls(h5path):
    import pandas as pd
    try:
        df = pd.read_hdf(h5path, "callTable")
    except KeyError:
        df = pd.read_hdf(h5path)
    rep = {"rows_raw": int(len(df)), "columns": [str(c) for c in df.columns]}
    ct_col = next(c for c in ("calltype", "callType", "Calltype", "type") if c in df.columns)
    bird_col = next(c for c in ("Bird", "bird", "birdname", "BirdName") if c in df.columns)
    rep["calltype_column"], rep["bird_column"] = ct_col, bird_col
    rep["raw_label_counts"] = {str(k): int(v) for k, v in
                               df[ct_col].astype(str).value_counts().items()}
    lab = df[ct_col].map(norm_label)
    feats = [f for f in FEATURES if f in df.columns]
    rep["features_used"] = feats
    rep["features_missing"] = [f for f in FEATURES if f not in df.columns]
    X = np.column_stack([pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=float)
                         for f in feats])
    amp = [f for f in AMP_FEATURES if f in df.columns]
    XA = np.column_stack([pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=float)
                          for f in amp]) if amp else np.zeros((len(df), 0))
    dur = pd.to_numeric(df["duration"], errors="coerce").to_numpy(dtype=float) \
        if "duration" in df.columns else np.ones(len(df))
    birds = df[bird_col].astype(str).str.strip().to_numpy()
    keep = lab.notna().to_numpy() & np.isfinite(dur) & (dur > 0)
    X, XA = X[keep], XA[keep]
    X[~np.isfinite(X)] = np.nan
    XA[~np.isfinite(XA)] = np.nan
    y = lab.to_numpy()[keep].astype(str)
    birds = birds[keep]
    rep["rows_used"] = int(keep.sum())
    rep["n_birds"] = int(len(np.unique(birds)))
    rep["per_type"] = {l: {"calls": int(np.sum(y == l)),
                           "birds": int(len(np.unique(birds[y == l])))}
                       for l in zs.CALL_LIST_DEFAULT}
    rep["nan_fraction"] = {f: float(np.mean(np.isnan(X[:, i]))) for i, f in enumerate(feats)}
    return X, XA, y, birds, rep


def acoustic_ok(rep):
    return (len(rep.get("features_used", [])) >= 18 and rep.get("n_birds", 0) >= MIN_BIRDS
            and all(v["calls"] >= MIN_CALLS and v["birds"] >= MIN_BIRDS_TYPE
                    for v in rep["per_type"].values()))


def make_models(seed):
    from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                               QuadraticDiscriminantAnalysis)
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def imp():
        return SimpleImputer(strategy="median", add_indicator=True)

    return {
        "lda": make_pipeline(imp(), StandardScaler(), LinearDiscriminantAnalysis()),
        "qda": make_pipeline(imp(), StandardScaler(),
                             QuadraticDiscriminantAnalysis(reg_param=0.2)),
        "rf": make_pipeline(imp(), RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced", n_jobs=2,
            random_state=seed)),
        "hgb": make_pipeline(imp(), HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, random_state=seed)),
        "knn": make_pipeline(imp(), StandardScaler(),
                             KNeighborsClassifier(n_neighbors=15, weights="distance")),
    }


def acoustic_models(X, XA, y, birds, labels):
    import warnings
    from sklearn.model_selection import GroupKFold, cross_val_predict
    warnings.filterwarnings("ignore")
    cv = GroupKFold(n_splits=N_FOLDS)
    out, dists = {}, {}
    models = make_models(SEED)
    for name in CLASSIFIERS:
        t0 = time.time()
        pred = cross_val_predict(models[name], X, y, groups=birds, cv=cv)
        C = confusion_counts(y, pred, labels)
        out[name] = {"balanced_acc": balanced_acc(C), "counts": C.tolist(),
                     "seconds": round(time.time() - t0, 1)}
        dists[name] = lor_distance(C)
        print("model", name, round(out[name]["balanced_acc"], 4), flush=True)
    # secondary, reported only: random forest with the two amplitude features added
    try:
        if XA.shape[1]:
            pred = cross_val_predict(make_models(SEED)["rf"], np.column_stack([X, XA]), y,
                                     groups=birds, cv=cv)
            C = confusion_counts(y, pred, labels)
            out["rf_amp"] = {"balanced_acc": balanced_acc(C), "counts": C.tolist()}
    except Exception as e:
        out["rf_amp"] = {"error": repr(e)[:200]}
    Z, _ = standardize_impute(X)
    dists["cent"] = centroid_distance(Z, y, birds, labels)
    dists["bhat"] = bhattacharyya_distance(Z, y, labels)
    return out, dists


# ----------------------------------------------------------------------------- tests

def model_tests(Bd, A, call_list, sem, recs, strong, best, rng):
    res = {}
    for key, drop in (("with_song", None), ("without_song", "So")):
        keep = [i for i, c in enumerate(call_list) if c != drop]
        labs = [call_list[i] for i in keep]
        ids = zs.group_ids(labs, sem)
        s = zs.same_vec(ids)
        S_all = zs.partition_same_matrix(len(labs), zs.block_sizes(ids))
        sub = lambda M: np.asarray(M, float)[np.ix_(keep, keep)]  # noqa: E731
        vb = zs.upper_vec(sub(Bd))
        y = zs.rankdata(vb)
        per = {}
        for m, D in A.items():
            va = zs.upper_vec(sub(D))
            x = zs.rankdata(va)
            T_obs = float(partial_T_multi(y, x, s[None, :])[0])
            auc_a = zs.auc_within(va, s)
            per[m] = {"partial_T": T_obs,
                      "partial_p": zs.exact_p(partial_T_multi(y, x, S_all), T_obs),
                      "auc_ac": auc_a,
                      "auc_ac_p": zs.exact_p(zs.auc_all(va, S_all), auc_a),
                      "spearman_beh_ac": float(np.corrcoef(y, x)[0, 1])}
        Xj = np.column_stack([zs.rankdata(zs.upper_vec(sub(A[m]))) for m in JOINT])
        Tj = float(partial_T_multi(y, Xj, s[None, :])[0])
        joint = {"members": JOINT, "partial_T": Tj,
                 "partial_p": zs.exact_p(partial_T_multi(y, Xj, S_all), Tj)}
        cal = {}
        for nm, Xc in (("strong", zs.rankdata(zs.upper_vec(sub(A[strong])))),
                       ("best", zs.rankdata(zs.upper_vec(sub(A[best])))),
                       ("joint", Xj)):
            cal[nm] = calibrate(y, Xc, s, S_all, rng)
        boot = None
        if recs:
            xs = zs.rankdata(zs.upper_vec(sub(A[strong])))
            xb = zs.rankdata(zs.upper_vec(sub(A[best])))
            ts, tb, tj = [], [], []
            for bd, _ in recs:
                yb = zs.rankdata(zs.upper_vec(zs.sym_offdiag(bd)[np.ix_(keep, keep)]))
                ts.append(float(partial_T_multi(yb, xs, s[None, :])[0]))
                tb.append(float(partial_T_multi(yb, xb, s[None, :])[0]))
                tj.append(float(partial_T_multi(yb, Xj, s[None, :])[0]))
            ts, tb, tj = np.array(ts), np.array(tb), np.array(tj)
            boot = {"n": int(ts.size),
                    "p_T_strong_gt0": float(np.mean(ts > 0)),
                    "p_T_best_gt0": float(np.mean(tb > 0)),
                    "p_T_joint_gt0": float(np.mean(tj > 0)),
                    "T_strong_median": float(np.median(ts)),
                    "T_best_median": float(np.median(tb)),
                    "T_joint_median": float(np.median(tj))}
        res[key] = {"n_labels": len(labs), "n_pairs": int(vb.size),
                    "n_partitions": int(S_all.shape[0]), "auc_beh": zs.auc_within(vb, s),
                    "per_model": per, "joint": joint, "calibration": cal, "boot": boot}
    return res


def pair_table(Bd, A, call_list, sem):
    ids = zs.group_ids(call_list, sem)
    rows = []
    k = len(call_list)
    for i in range(k):
        for j in range(i + 1, k):
            r = {"a": call_list[i], "b": call_list[j], "same_group": int(ids[i] == ids[j]),
                 "behaviour": float(Bd[i, j])}
            for m, D in A.items():
                r[m] = float(D[i, j])
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------- run

def cmd_fetch(a):
    return zs.cmd_fetch(a)


def cmd_run(a):
    os.makedirs(a.out_dir, exist_ok=True)
    t_start = time.time()
    zpath = os.path.join(a.data_dir, "zenodo-" + zs.RECORD, zs.ZIP_NAME)
    load = {"zip": zpath, "exists": os.path.exists(zpath)}
    load["md5_ok"] = load["exists"] and zs.md5_of(zpath) == zs.ZIP_MD5
    res = {"stage": "ZF2", "seed": SEED, "load": load}
    if not load["md5_ok"]:
        res["headline"] = "ACOUSTIC_LOADER_STOP"
        _dump(os.path.join(a.out_dir, "results_zf2.json"), res)
        print("HEADLINE", res["headline"])
        return 0
    root = "/tmp/zf2-asis"
    shutil.rmtree(root, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    h5path, mats = None, []
    for dp, _, files in os.walk(root):
        for f in files:
            if f == "vocParamTable.h5" and os.path.basename(dp) == "acoustic":
                h5path = os.path.join(dp, f)
            if f.startswith("vocType") and f.endswith(".mat"):
                mats.append(os.path.join(dp, f))
    load["h5"] = h5path
    load["mat_structure"] = [describe_mat(p) for p in sorted(mats)]

    # 1. acoustic models from the per-call feature table
    call_list = list(zs.CALL_LIST_DEFAULT)
    ac_ok, ac, dists, rep = False, {}, {}, {}
    try:
        X, XA, y, birds, rep = load_calls(h5path)
        ac_ok = acoustic_ok(rep)
        if ac_ok:
            ac, dists = acoustic_models(X, XA, y, birds, call_list)
    except Exception as e:
        rep["error"] = repr(e)[:400] + " " + traceback.format_exc()[-1500:]
        ac_ok = False
    res["calls"] = rep
    res["acoustic_ok"] = ac_ok
    res["models"] = ac
    _dump(os.path.join(a.out_dir, "acoustic_models.json"),
          {"calls": rep, "acoustic_ok": ac_ok, "models": ac,
           "distances": {k: v.tolist() for k, v in dists.items()}, "labels": call_list})
    if not ac_ok:
        res["headline"] = "ACOUSTIC_LOADER_STOP"
        _dump(os.path.join(a.out_dir, "results_zf2.json"), res)
        print("HEADLINE", res["headline"])
        return 0

    # 2. behaviour matrix + bootstrap records from the authors' notebook (as-is arm)
    nb = zs._find_notebook(root)
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(nb)), "results"), exist_ok=True)
    t0 = time.time()
    ns, log, snaps, counts, stubs = zs.run_notebook(nb, zs.ARMS["asis"])
    summ = zs.arm_summary(ns, log, counts, stubs)
    summ["seconds"] = round(time.time() - t0, 1)
    recs = list(ns.get("_BOOT_REC", []))
    res["notebook"] = {k: summ.get(k) for k in ("song", "nosong", "patch_counts", "stubs",
                                                "cells_error", "n_boot_records", "seconds")}
    del ns
    def _get(nm, default):
        v = snaps.get(nm)
        return default if v is None else v

    call_list = [str(c) for c in list(_get("callList", zs.CALL_LIST_DEFAULT))]
    if call_list != list(zs.CALL_LIST_DEFAULT):
        res["headline"] = "ANALYSIS_STOP"
        res["error"] = "notebook callList differs from the order used for the acoustic models"
        _dump(os.path.join(a.out_dir, "results_zf2.json"), res)
        print("HEADLINE", res["headline"])
        return 0
    name_grp = [str(c) for c in list(_get("name_grp", zs.NAME_GRP_DEFAULT))]
    try:
        sem = {str(k): [str(m) for m in v] for k, v in dict(snaps["semCluster"]).items()}
    except Exception:
        sem = zs.SEM_DEFAULT
    idx = zs.reorder_index(name_grp, call_list)
    T = np.asarray(snaps["confMatTot"], dtype=float)
    Cauth = np.asarray(snaps["confMatCountAcoustic"], dtype=float)
    Bd = zs.sym_offdiag(-T)
    A = {"authors": zs.sym_offdiag(zs.acoustic_lor(Cauth))[np.ix_(idx, idx)]}
    A.update(dists)
    res["authors_balanced_acc"] = balanced_acc(Cauth.sum(axis=0))
    try:  # keep the notebook's matrices so later stages need not re-run it (~40 min)
        np.savez_compressed(
            os.path.join(a.out_dir, "behaviour_zf2.npz"), confMatTot=T,
            confMatCountAcoustic=Cauth, call_list=np.array(call_list),
            name_grp=np.array(name_grp),
            boot_beh=np.array([np.asarray(r[0], float) for r in recs]) if recs
            else np.zeros((0, 11, 11)),
            boot_ac=np.array([np.asarray(r[1], float) for r in recs]) if recs
            else np.zeros((0, 11, 11)))
    except Exception as e:
        res["npz_error"] = repr(e)[:200]

    ids = zs.group_ids(call_list, sem)
    s = zs.same_vec(ids)
    t_chk = float(partial_T_multi(zs.rankdata(zs.upper_vec(Bd)),
                                  zs.rankdata(zs.upper_vec(A["authors"])), s[None, :])[0])
    beh_ok = abs(t_chk - T_STAGE1_WITH_SONG) <= 1e-6
    res["behaviour_check"] = {"partial_T_authors_with_song": t_chk,
                              "stage1": T_STAGE1_WITH_SONG, "ok": beh_ok}

    # 3. which models are 'strong' and 'best' (rules fixed in PREREG-ZF2.md)
    strong = max(CLASSIFIERS, key=lambda m: (ac[m]["balanced_acc"], -CLASSIFIERS.index(m)))
    yb_all = zs.rankdata(zs.upper_vec(Bd))
    sp = {m: float(np.corrcoef(yb_all, zs.rankdata(zs.upper_vec(D)))[0, 1])
          for m, D in A.items()}
    best = max(JOINT, key=lambda m: (sp[m], -JOINT.index(m)))
    res["strong"], res["best"], res["spearman_with_song"] = strong, best, sp
    res["stronger_than_authors"] = bool(ac[strong]["balanced_acc"] >= res["authors_balanced_acc"])

    rng = np.random.default_rng(SEED)
    tests = model_tests(Bd, A, call_list, sem, recs, strong, best, rng) if beh_ok else None
    res["tests"] = tests
    try:
        res["q_ours"] = {m: zs.our_q(positive_shift(D), ids) for m, D in A.items()}
        res["q_ours"]["behaviour"] = zs.our_q(Bd, ids)
    except Exception as e:
        res["q_ours"] = "error " + repr(e)[:200]
    res["pairs"] = pair_table(Bd, A, call_list, sem)
    res["labels"], res["semantic_groups"], res["idx"] = call_list, sem, idx

    def g(f):
        try:
            return bool(f())
        except Exception:
            return None

    ws = (tests or {}).get("with_song") or {}
    wo = (tests or {}).get("without_song") or {}
    pm = ws.get("per_model", {})
    p_strong = pm.get(strong, {}).get("partial_p")
    p_best = pm.get(best, {}).get("partial_p")
    p_joint = (ws.get("joint") or {}).get("partial_p")
    res["headline"] = headline2(ac_ok, beh_ok, p_strong, p_best, p_joint)
    preds = [
        ("G1", 0.50, g(lambda: res["stronger_than_authors"])),
        ("G2", 0.70, g(lambda: p_strong <= 0.05)),
        ("G3", 0.65, g(lambda: p_best <= 0.05)),
        ("G4", 0.50, g(lambda: p_joint <= 0.05)),
        ("G5", 0.60, g(lambda: wo["per_model"][strong]["partial_p"] <= 0.05)),
        ("G6", 0.85, g(lambda: pm[strong]["auc_ac"] < AUC_BEH_STAGE1)),
        ("G7", 0.55, g(lambda: pm[strong]["auc_ac"] > AUC_AC_STAGE1)),
        ("G8", 0.55, g(lambda: sp[strong] > SPEARMAN_STAGE1)),
        ("G9", 0.70, g(lambda: ws["boot"]["p_T_strong_gt0"] >= 0.95)),
        ("G10", 0.80, g(lambda: ws["calibration"]["joint"]["null_fpr_05"] <= 0.07)),
        ("G11", 0.40, g(lambda: ws["calibration"]["joint"]["power_05_delta_sigma"] >= 0.5)),
    ]
    grade = {"headline": res["headline"],
             "predictions": [{"id": i, "prior": p, "outcome": o} for i, p, o in preds],
             "brier": zs.brier([(p, o) for _, p, o in preds])}
    res["seconds_total"] = round(time.time() - t_start, 1)
    _dump(os.path.join(a.out_dir, "results_zf2.json"), res)
    _dump(os.path.join(a.out_dir, "grade_zf2.json"), grade)
    shutil.rmtree(root, ignore_errors=True)
    print("strong", strong, "best", best, "p", p_strong, p_best, p_joint)
    print("HEADLINE", res["headline"])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "run"])
    ap.add_argument("--data-dir", default="/data")
    ap.add_argument("--out-dir", default="/out")
    a = ap.parse_args(argv)
    return cmd_fetch(a) if a.cmd == "fetch" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
