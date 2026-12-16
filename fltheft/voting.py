"""Non-neural baseline in the style of FedDP (Ashraf et al., Energies 2022): a voting
classifier of random forest, k-nearest neighbours and bagged decision trees.

Hyperparameters as reported by FedDP: RF 10 trees, k-NN k=3 (leaf_size 5),
bagging of 10 decision trees.

Same data, split, scaling, windows, partitions and test set as the LSTM experiments.
Each 24 h x 12 feature window is flattened to a 288-dimensional vector.

* centralized: one voting classifier trained on all training windows.
* federated:   every client trains its own voting classifier on its local windows and
  uploads it once; the server predicts with the ensemble of all client classifiers
  (mean of the client theft probabilities). This is a one-shot federated ensemble.

The score of a voting classifier is the mean of the three members' theft probabilities
(soft vote), which gives a threshold-free score for PR-AUC and the validation threshold.

Usage: python -m fltheft.voting algo=centralized|voting_fed partition=natural seed=0 ...
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from . import metrics as M
from .config import load_config
from .data import TheftData
from .partition import heterogeneity, partition
from .run import _clean

N_JOBS = int(os.environ.get("VOTING_JOBS", "12"))


def flat(data: TheftData, ws, idx=None) -> np.ndarray:
    s, t = (ws.s, ws.t) if idx is None else (ws.s[idx], ws.t[idx])
    out = []
    for i in range(0, len(s), 50000):
        out.append(data.gather(s[i:i + 50000], t[i:i + 50000]).reshape(-1, data.W * data.n_features).numpy())
    return np.concatenate(out).astype(np.float32)


def members(seed: int):
    return [
        RandomForestClassifier(n_estimators=10, n_jobs=N_JOBS, random_state=seed),
        KNeighborsClassifier(n_neighbors=3, leaf_size=5, n_jobs=N_JOBS),
        BaggingClassifier(DecisionTreeClassifier(), n_estimators=10, n_jobs=N_JOBS, random_state=seed),
    ]


def fit_voter(X, y, seed):
    ms = []
    for m in members(seed):
        if len(np.unique(y)) < 2:         # client with a single label: constant predictor
            ms.append(("const", float(y[0])))
            continue
        k = min(3, len(y))
        if isinstance(m, KNeighborsClassifier):
            m.set_params(n_neighbors=k)
        m.fit(X, y)
        ms.append(m)
    return ms


def proba(ms, X) -> np.ndarray:
    ps = []
    for m in ms:
        if isinstance(m, tuple):
            ps.append(np.full(len(X), m[1], np.float32))
        else:
            ps.append(m.predict_proba(X)[:, 1].astype(np.float32))
    return np.mean(ps, axis=0)


def evaluate(data, p_val, p_test) -> dict:
    yv = data.sets["val"].y.numpy()
    thr = M.best_threshold(yv, p_val)
    ws = data.sets["test"]
    y, c = ws.y.numpy(), ws.c.numpy()
    res = {"val": M.compute_metrics(yv, data.sets["val"].c.numpy(), p_val, 0.5),
           "test": M.compute_metrics(y, c, p_test, 0.5),
           "test_valthr": M.compute_metrics(y, c, p_test, thr)}
    s = ws.s.numpy()
    per = []
    for sid in np.unique(s):
        m = s == sid
        mm = M.compute_metrics(y[m], c[m], p_test[m], 0.5)
        per.append({"series": int(sid), "type": str(data.types[sid]), "site": int(data.sites[sid]),
                    "f1": mm["f1"], "fpr": mm["fpr"], "fnr": mm["fnr"]})
    res["test_per_series"] = per
    return res


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    cfg = load_config("configs/base.yaml", [a for a in args if not a.startswith("exp=")])
    exp = next((a.split("=", 1)[1] for a in args if a.startswith("exp=")), "exp7_baseline")
    cfg.exp = exp
    data = TheftData(cfg, "cpu")
    np.random.seed(cfg.seed)
    t0 = time.time()
    Xtr = flat(data, data.sets["train"])
    ytr = data.sets["train"].y.numpy().astype(int)
    Xv, Xte = flat(data, data.sets["val"]), flat(data, data.sets["test"])
    out = {"config": dict(cfg.to_dict(), algo=cfg.algo, model="voting_rf_knn_bagging")}
    if cfg.algo == "centralized":
        ms = fit_voter(Xtr, ytr, cfg.seed)
        t_fit = time.time() - t0
        p_val, p_test = proba(ms, Xv), proba(ms, Xte)
        upload = None
        name = f"voting_centralized_s{cfg.seed}"
    else:
        s_np, c_np = data.sets["train"].s.numpy(), data.sets["train"].c.numpy()
        parts = partition(cfg, s_np, c_np, np.random.default_rng(cfg.partition_seed))
        out["heterogeneity"] = heterogeneity(parts, s_np, c_np, data.types)
        p_val = np.zeros(len(Xv), np.float64)
        p_test = np.zeros(len(Xte), np.float64)
        upload, t_fit = [], 0.0
        for i, p in enumerate(parts):
            t1 = time.time()
            ms = fit_voter(Xtr[p], ytr[p], cfg.seed * 1000 + i)
            t_fit += time.time() - t1
            upload.append(len(pickle.dumps(ms, protocol=pickle.HIGHEST_PROTOCOL)))
            p_val += proba(ms, Xv)
            p_test += proba(ms, Xte)
        p_val /= len(parts); p_test /= len(parts)
        tag = cfg.partition + (f"{cfg.alpha:g}" if cfg.partition == "dirichlet" else "")
        name = f"voting_fed_{tag}_s{cfg.seed}"
    out["final"] = evaluate(data, p_val.astype(np.float32), p_test.astype(np.float32))
    out["communication"] = {"upload_bytes_per_client": upload,
                            "total_upload_bytes": int(sum(upload)) if upload else None,
                            "raw_training_data_bytes": int((data.roles == 1).sum()) * data.raw_bytes_per_hour}
    out["timing"] = {"fit_s": t_fit, "wall_s": time.time() - t0}
    out["config"]["run_name"] = name
    os.makedirs(os.path.join(cfg.out_dir, exp), exist_ok=True)
    with open(os.path.join(cfg.out_dir, exp, name + ".json"), "w") as f:
        json.dump(_clean(out), f)
    t = out["final"]["test"]
    print(f"{name}: F1={t['f1']:.4f} F1*={out['final']['test_valthr']['f1']:.4f} PR-AUC={t['pr_auc']:.4f} "
          f"FPR={t['fpr']:.4f} wall={out['timing']['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
