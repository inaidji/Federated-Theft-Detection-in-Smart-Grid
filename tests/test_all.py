"""Correctness checks. Run:  python tests/test_all.py   (from the code/ folder)"""
import os
import sys

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fltheft import aggregators as A  # noqa: E402
from fltheft.config import load_config  # noqa: E402
from fltheft.data import ROLE_TEST, ROLE_TRAIN, ROLE_VAL, TheftData  # noqa: E402
from fltheft.partition import heterogeneity, partition  # noqa: E402
from fltheft.privacy import _rdp_sampled_gaussian, epsilon  # noqa: E402

torch.manual_seed(0)
PASSED = []


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    PASSED.append(name)
    print("ok  ", name)


# ------------------------------------------------------------------ aggregators
def test_aggregators():
    try:
        A.trim_count(0.1, 3)
        check("trim K=3 beta=0.1 rejected", False)
    except ValueError:
        check("trim K=3 beta=0.1 rejected", True)
    check("trim K=16 beta=0.1 -> k=1", A.trim_count(0.1, 16) == 1)
    check("trim K=16 beta=0.2 -> k=3", A.trim_count(0.2, 16) == 3)
    check("trim K=10 beta=0.1 -> k=1", A.trim_count(0.1, 10) == 1)

    K, P = 16, 1000
    W = torch.randn(K, P, dtype=torch.float64)
    n = torch.rand(K, dtype=torch.float64) * 100 + 1
    w0 = torch.zeros(P, dtype=torch.float64)

    out, _ = A.FedAvg()(w0, W, n, 1)
    check("fedavg = weighted mean", torch.allclose(out, (n[:, None] * W).sum(0) / n.sum()))

    out, info = A.TrimmedMean(0.2)(w0, W, n, 1)
    ref = stats.trim_mean(W.numpy(), 3 / 16, axis=0)
    check("trimmed mean = scipy trim_mean(k/K)", np.allclose(out.numpy(), ref))
    check("trimmed: each coordinate removes 2k values",
          abs(sum(info["trimmed_frac_per_client"]) - 6) < 1e-9)

    out, _ = A.Median()(w0, W, n, 1)
    check("median", torch.allclose(out, W.median(0).values))

    # Krum must ignore far-away Byzantine updates
    Wb = W.clone() * 0.01
    Wb[:2] += 100.0
    out, info = A.Krum(f=2)(w0, Wb, n, 1)
    check("krum rejects outliers", info["selected"][0] >= 2)

    # FedAdam against a hand-written reference, 3 rounds, with and without bias correction
    for bc in (False, True):
        agg = A.FedAdam(eta=0.05, beta1=0.9, beta2=0.99, tau=1e-3, bias_correction=bc)
        w = torch.randn(P, dtype=torch.float64)
        wr = w.clone().numpy(); m = np.zeros(P); v = np.zeros(P)
        for t in range(1, 4):
            Wc = w[None, :] + 0.1 * torch.randn(K, P, dtype=torch.float64)
            p = (n / n.sum()).numpy()
            d = p @ (Wc.numpy() - wr[None, :])
            m = 0.9 * m + 0.1 * d
            v = 0.99 * v + 0.01 * d * d
            mh, vh = (m / (1 - 0.9 ** t), v / (1 - 0.99 ** t)) if bc else (m, v)
            wr = wr + 0.05 * mh / (np.sqrt(vh) + 1e-3)
            w, _ = agg(w, Wc, n, t)
        check(f"fedadam matches reference (bias_correction={bc})", np.allclose(w.numpy(), wr))


# ------------------------------------------------------------------ privacy
def test_privacy():
    # q = 1: RDP of the Gaussian mechanism is alpha / (2 sigma^2)
    check("rdp q=1", abs(_rdp_sampled_gaussian(1.0, 2.0, 8) - 8 / 8) < 1e-12)
    # binomial expansion at q=1 must give the same value
    check("rdp q->1 consistent", abs(_rdp_sampled_gaussian(1 - 1e-12, 2.0, 8) - 1.0) < 1e-6)
    e1 = epsilon(0.25, 1.0, 100, 1e-5)
    e2 = epsilon(0.25, 2.0, 100, 1e-5)
    e3 = epsilon(0.1, 1.0, 100, 1e-5)
    check("epsilon decreases with noise", e2 < e1)
    check("epsilon decreases with lower sampling rate", e3 < e1)


# ------------------------------------------------------------------ data / leakage
def test_data():
    cfg = load_config(None, ["raw_dir=" + os.path.join(os.path.dirname(__file__), "..", "data", "raw")])
    d = TheftData(cfg, "cpu")
    check("64 series", d.S == 64)
    W = cfg.window

    def hours(ws):
        s, t = ws.s.numpy(), ws.t.numpy()
        return set(zip(np.repeat(s, W), (t[:, None] - np.arange(W)[None, :]).reshape(-1)))

    htr, hva, hte = hours(d.sets["train"]), hours(d.sets["val"]), hours(d.sets["test"])
    check("train/test windows share no hour", not (htr & hte))
    check("train/val windows share no hour", not (htr & hva))
    check("val/test windows share no hour", not (hva & hte))
    for name, role in (("train", ROLE_TRAIN), ("val", ROLE_VAL), ("test", ROLE_TEST)):
        ws = d.sets[name]
        s, t = ws.s.numpy(), ws.t.numpy()
        ok = all((d.roles[s, t - k] == role).all() for k in range(W))
        check(f"every hour of a {name} window has role {name}", ok)
    ws = d.sets["test"]
    check("label = class of the last hour", torch.equal(ws.c, d.cls[ws.s, ws.t]))
    # scaler fitted on train hours: train hours have ~zero mean per series and channel
    Xs = d.X[:, :, :10].numpy()
    means = np.stack([Xs[s, d.roles[s] == ROLE_TRAIN].mean(0) for s in range(d.S)])
    check("scaling fitted on training hours only", np.abs(means).max() < 1e-3)
    test_means = np.stack([Xs[s, d.roles[s] == ROLE_TEST].mean(0) for s in range(d.S)])
    check("test hours not used for scaling (non-zero mean)", np.abs(test_means).max() > 1e-2)
    x = d.gather(ws.s[:5], ws.t[:5])
    check("gather shape", tuple(x.shape) == (5, W, d.n_features))
    check("gather content", torch.allclose(x[0, -1], d.X[ws.s[0], ws.t[0]]))

    # unseen-split variants
    for split in ("later_period", "leave_type_out", "leave_site_out"):
        c2 = load_config(None, [f"split={split}", "raw_dir=" + cfg.raw_dir])
        d2 = TheftData(c2, "cpu")
        tr_series = set(d2.sets["train"].s.numpy().tolist())
        if split != "later_period":
            un = set(d2.sets["test_unseen"].s.numpy().tolist())
            check(f"{split}: unseen series absent from training", not (tr_series & un))
        else:
            check("later_period: test after train",
                  d2.sets["test"].t.min() > d2.sets["train"].t.max())

    # leave-theft-type-out
    c3 = load_config(None, ["exclude_theft_train=[2]", "raw_dir=" + cfg.raw_dir])
    d3 = TheftData(c3, "cpu")
    s, t = d3.sets["train"].s.numpy(), d3.sets["train"].t.numpy()
    cls = d3.cls.numpy()
    check("Theft2 never seen in training windows", not any((cls[s, t - k] == 2).any() for k in range(W)))
    check("Theft2 present in test", (d3.sets["test"].c == 2).any().item())
    return d


def test_partition(d):
    s, c = d.sets["train"].s.numpy(), d.sets["train"].c.numpy()
    for part, extra in (("natural", {}), ("iid", {}), ("dirichlet", {"alpha": 0.1}), ("dirichlet", {"alpha": 1.0})):
        cfg = load_config(None, [f"partition={part}"] + [f"{k}={v}" for k, v in extra.items()])
        parts = partition(cfg, s, c, np.random.default_rng(0))
        allidx = np.concatenate(parts)
        check(f"{part}{extra}: every training window assigned exactly once",
              len(allidx) == len(s) and len(np.unique(allidx)) == len(s))
        h = heterogeneity(parts, s, c, d.types)
        print(f"      clients={len(parts)} label_JSD={h['label_jsd_mean']:.3f} "
              f"theft%=[{h['theft_fraction_min']:.2f},{h['theft_fraction_max']:.2f}] "
              f"sizes=[{h['size_min']},{h['size_max']}] types/client={h['types_per_client_mean']:.1f}")


if __name__ == "__main__":
    test_aggregators()
    test_privacy()
    d = test_data()
    test_partition(d)
    print(f"\nALL {len(PASSED)} CHECKS PASSED")
