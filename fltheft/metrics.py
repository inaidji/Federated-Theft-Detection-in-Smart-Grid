"""Evaluation metrics. Positive class = theft. All test metrics are computed on one
global held-out window set shared by every algorithm."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, log_loss, precision_recall_curve,
                             roc_auc_score)

from .data import CLASSES


@torch.no_grad()
def predict(model, data, ws, bs: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(ws), bs):
        x = data.gather(ws.s[i:i + bs], ws.t[i:i + bs])
        out.append(torch.sigmoid(model(x)).float().cpu())
    return torch.cat(out).numpy()


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 on a validation set."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def compute_metrics(y: np.ndarray, c: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = y.astype(int)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tpr = tp / max(tp + fn, 1); tnr = tn / max(tn + fp, 1)
    fpr, fnr = 1 - tnr, 1 - tpr
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-12)
    npv = tn / max(tn + fn, 1)
    f1_neg = 2 * npv * tnr / max(npv + tnr, 1e-12)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    m = {
        "threshold": float(thr),
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": 0.5 * (tpr + tnr),
        "precision": prec, "recall": tpr, "f1": f1,
        "macro_f1": 0.5 * (f1 + f1_neg),
        "specificity": tnr, "fpr": fpr, "fnr": fnr,
        "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if y.sum() > 0 else float("nan"),
        "log_loss": float(log_loss(y, pc, labels=[0, 1])),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece(y, p),
        "confusion": [[tn, fp], [fn, tp]],
        "false_alarms_per_1000_normal": 1000 * fpr,
        "missed_per_1000_theft": 1000 * fnr,
        "n": int(len(y)), "n_pos": int(y.sum()),
    }
    # detection rate per class (for Normal this is the false-positive rate)
    per = {}
    for k, name in enumerate(CLASSES):
        mk = c == k
        per[name] = {"n": int(mk.sum()), "flagged_rate": float(pred[mk].mean()) if mk.any() else float("nan")}
    m["per_class"] = per
    # operating point under realistic low theft prevalence (same TPR/FPR, re-weighted)
    m["ppv_at_prevalence"] = {
        str(pi): (tpr * pi) / max(tpr * pi + fpr * (1 - pi), 1e-12) for pi in (0.01, 0.05, 0.10)}
    return m


def quick_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """Cheap per-round monitoring metrics."""
    pred = (p >= 0.5).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {"accuracy": float((pred == y).mean()), "f1": float(2 * prec * rec / max(prec + rec, 1e-12)),
            "recall": float(rec), "precision": float(prec),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "log_loss": float(log_loss(y, pc, labels=[0, 1]))}


@torch.no_grad()
def membership_inference_auc(model, data, members, nonmembers, n: int, seed: int) -> float:
    """Loss-threshold membership inference (Yeom et al., 2018): AUC of using the
    negative per-sample loss to tell training windows from unseen test windows.
    0.5 = no leakage detectable by this attack."""
    g = np.random.default_rng(seed)
    n = min(n, len(members), len(nonmembers))
    sets = []
    for ws in (members, nonmembers):
        idx = torch.tensor(g.choice(len(ws), n, replace=False), device=ws.s.device)
        sub = ws.subset(idx)
        p = np.clip(predict(model, data, sub), 1e-7, 1 - 1e-7)
        y = sub.y.cpu().numpy()
        sets.append(-(y * np.log(p) + (1 - y) * np.log(1 - p)))
    scores = np.concatenate([-sets[0], -sets[1]])
    lab = np.concatenate([np.ones(n), np.zeros(n)])
    return float(roc_auc_score(lab, scores))
