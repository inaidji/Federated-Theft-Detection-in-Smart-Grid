"""Aggregate result files into tables, statistical tests and figures.

    python -m fltheft.report results/main  [--group algo partition alpha]

Writes to <dir>/report/:
    summary.csv           mean +- std over seeds of every key metric, per setting
    summary.md            same, formatted for the paper
    paired_tests.csv      paired comparisons between algorithms on identical test sets
                          (paired t-test and Wilcoxon over seeds; McNemar per seed on
                          the per-window predictions, Holm-corrected)
    convergence_*.png     validation/test curves over rounds (mean +- std over seeds)
    per_class_*.png       detection rate per theft type
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.contingency_tables import mcnemar  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

KEY = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc", "pr_auc",
       "log_loss", "fpr", "fnr", "false_alarms_per_1000_normal", "ece"]
CFG_KEYS = ["algo", "partition", "alpha", "num_clients", "clients_per_round", "split", "mu", "server_lr",
            "trim_beta", "bias_correction", "attack", "malicious_frac", "dp_noise_multiplier", "dp_clip", "dropout_rate",
            "exclude_theft_train", "seed", "rounds", "local_epochs"]
ALGO_NAMES = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedadam": "FedAdam", "trimmed": "FedTrimmedAvg",
              "median": "Median", "krum": "Krum", "centralized": "Centralized"}


def load(d: str) -> tuple[pd.DataFrame, dict]:
    rows, raw = [], {}
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f, encoding="utf8"))
        c = r["config"]
        row = {k: (str(c.get(k)) if isinstance(c.get(k), list) else c.get(k)) for k in CFG_KEYS}
        row["run"] = c["run_name"]
        for split in ("test", "test_unseen", "test_valthr"):
            m = r["final"].get(split)
            if not m:
                continue
            pre = "" if split == "test" else split.replace("test_", "") + "_"
            for k in KEY:
                row[pre + k] = m.get(k)
            if split == "test":
                for cls, v in m["per_class"].items():
                    row[f"rate_{cls}"] = v["flagged_rate"]
                for pi, v in m["ppv_at_prevalence"].items():
                    row[f"ppv_at_{pi}"] = v
        per = r["final"].get("test_per_series")
        if per:
            f1s = [p["f1"] for p in per]
            row["series_f1_std"] = float(np.std(f1s)); row["series_f1_min"] = float(np.min(f1s))
        row["mia_auc"] = r["final"].get("mia_auc")
        row["label_jsd"] = r.get("heterogeneity", {}).get("label_jsd_mean")
        row["total_MB"] = r.get("communication", {}).get("total_bytes", np.nan) / 2 ** 20
        row["epsilon"] = r.get("privacy", {}).get("epsilon")
        row["wall_min"] = r["wall_time_s"] / 60
        rows.append(row)
        raw[c["run_name"]] = r
    return pd.DataFrame(rows), raw


def summarize(df: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    num = [c for c in df.columns if c not in CFG_KEYS + ["run"] and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(group, dropna=False)[num]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_seeds"))
    return out.reset_index()


def fmt_table(summ: pd.DataFrame, group: list[str], metrics: list[str]) -> str:
    lines = ["| " + " | ".join(group + metrics + ["seeds"]) + " |",
             "|" + "---|" * (len(group) + len(metrics) + 1)]
    for _, r in summ.iterrows():
        cells = [ALGO_NAMES.get(str(r[g]), str(r[g])) for g in group]
        for m in metrics:
            mu, sd = r.get(m + "_mean"), r.get(m + "_std")
            cells.append("-" if pd.isna(mu) else f"{mu:.4f} ± {0 if pd.isna(sd) else sd:.4f}")
        cells.append(str(int(r["n_seeds"])))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_tests(df: pd.DataFrame, d: str, setting_keys: list[str], metric: str = "f1") -> pd.DataFrame:
    """Compare every pair of algorithms within one setting, paired by seed."""
    out = []
    for setting, sub in df.groupby(setting_keys, dropna=False):
        algos = sorted(sub["algo"].unique())
        for a, b in itertools.combinations(algos, 2):
            A = sub[sub.algo == a].set_index("seed")
            B = sub[sub.algo == b].set_index("seed")
            seeds = sorted(set(A.index) & set(B.index))
            if len(seeds) < 2:
                continue
            xa, xb = A.loc[seeds, metric].to_numpy(float), B.loc[seeds, metric].to_numpy(float)
            t_p = stats.ttest_rel(xa, xb).pvalue
            try:
                w_p = stats.wilcoxon(xa, xb).pvalue
            except ValueError:
                w_p = np.nan
            # McNemar on identical test windows (per seed), combined by reporting the max p
            mc = []
            for s in seeds:
                fa = os.path.join(d, A.loc[s, "run"] + "_preds.npz")
                fb = os.path.join(d, B.loc[s, "run"] + "_preds.npz")
                ref = glob.glob(os.path.join(d, A.loc[s, "run"] + ".json"))
                if not (os.path.exists(fa) and os.path.exists(fb) and ref):
                    continue
                y = None
                r = json.load(open(ref[0], encoding="utf8"))
                n_test = r["final"]["test"]["n"]
                pa, pb = np.load(fa)["test"], np.load(fb)["test"]
                if len(pa) != n_test or len(pb) != n_test:
                    continue
                y = _test_labels(r, d)
                if y is None:
                    continue
                ca, cb = (pa >= 0.5) == y, (pb >= 0.5) == y
                tab = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
                mc.append(mcnemar(tab, exact=False, correction=True).pvalue)
            out.append({**dict(zip(setting_keys, setting if isinstance(setting, tuple) else (setting,))),
                        "A": a, "B": b, "metric": metric, "mean_A": xa.mean(), "mean_B": xb.mean(),
                        "diff": (xa - xb).mean(), "n_seeds": len(seeds), "p_ttest": t_p, "p_wilcoxon": w_p,
                        "p_mcnemar_max_over_seeds": max(mc) if mc else np.nan})
    res = pd.DataFrame(out)
    if len(res):
        res["p_ttest_holm"] = multipletests(res["p_ttest"].fillna(1), method="holm")[1]
    return res


_LABELS = {}


def _test_labels(r: dict, d: str):
    """Test labels are identical for every run of an experiment that shares the split;
    rebuild them once from the data module."""
    key = (r["config"]["split"], r["config"]["split_seed"], r["config"]["window"],
           r["config"]["eval_stride"], str(r["config"]["exclude_theft_train"]))
    if key not in _LABELS:
        from .config import load_config
        from .data import TheftData
        cfg = load_config(None, extra={k: r["config"][k] for k in ("split", "split_seed", "window", "eval_stride",
                                                                     "raw_dir", "holdout_types", "holdout_sites",
                                                                     "later_period_start_hour")})
        data = TheftData(cfg, "cpu")
        _LABELS[key] = data.sets["test"].y.numpy().astype(bool)
    return _LABELS[key]


def plot_convergence(raw: dict, df: pd.DataFrame, group: list[str], out: str, metric: str = "f1"):
    keys = [g for g in group if g != "algo"] or ["exp_all"]
    df = df.assign(exp_all="all")
    for setting, sub in df[df.algo != "centralized"].groupby(keys, dropna=False):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        for algo, s2 in sub.groupby("algo"):
            curves_v = [[h.get(f"val_{metric}") for h in raw[r]["history"]] for r in s2.run]
            curves_t = [[c.get(metric) for c in raw[r]["checkpoints"]] for r in s2.run]
            rounds_t = [c["round"] for c in raw[s2.run.iloc[0]]["checkpoints"]]
            L = min(map(len, curves_v))
            V = np.array([c[:L] for c in curves_v], float)
            x = np.arange(1, L + 1)
            ax[0].plot(x, V.mean(0), label=ALGO_NAMES.get(algo, algo))
            ax[0].fill_between(x, V.mean(0) - V.std(0), V.mean(0) + V.std(0), alpha=0.2)
            Lt = min(map(len, curves_t))
            T = np.array([c[:Lt] for c in curves_t], float)
            ax[1].errorbar(rounds_t[:Lt], T.mean(0), yerr=T.std(0), marker="o", capsize=3,
                           label=ALGO_NAMES.get(algo, algo))
        ax[0].set(xlabel="Communication round", ylabel=f"Validation {metric.upper()}", title="Validation (every round)")
        ax[1].set(xlabel="Communication round", ylabel=f"Test {metric.upper()}", title="Test checkpoints")
        for a in ax:
            a.grid(alpha=0.3); a.legend()
        name = "_".join(map(str, setting if isinstance(setting, tuple) else (setting,)))
        fig.suptitle(name + f"  (mean ± std over seeds)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"convergence_{name}.png"), dpi=200)
        plt.close(fig)


def plot_per_class(summ: pd.DataFrame, group: list[str], out: str):
    from .data import CLASSES
    cols = [f"rate_{c}_mean" for c in CLASSES]
    if not all(c in summ.columns for c in cols):
        return
    labels = [" / ".join(ALGO_NAMES.get(str(r[g]), str(r[g])) for g in group) for _, r in summ.iterrows()]
    M = summ[cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(labels) + 1.5))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CLASSES)), ["Normal\n(FPR)"] + CLASSES[1:])
    ax.set_yticks(range(len(labels)), labels)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k", fontsize=8)
    fig.colorbar(im, ax=ax, label="Fraction flagged as theft")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_class.png"), dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--group", nargs="*", default=["partition", "alpha", "algo"])
    ap.add_argument("--metrics", nargs="*", default=["accuracy", "f1", "pr_auc", "roc_auc", "fpr", "fnr"])
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    df, raw = load(a.dir)
    if df.empty:
        print("no results"); return
    out = os.path.join(a.dir, "report")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "runs.csv"), index=False)
    summ = summarize(df, a.group)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    md = fmt_table(summ, a.group, a.metrics)
    open(os.path.join(out, "summary.md"), "w", encoding="utf8").write(md + "\n")
    print(md)
    setting = [g for g in a.group if g != "algo"]
    pt = paired_tests(df[df.algo != "centralized"], a.dir, setting or ["partition"])
    if len(pt):
        pt.to_csv(os.path.join(out, "paired_tests.csv"), index=False)
        print("\npaired tests (F1):")
        print(pt.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    if not a.no_plots:
        plot_convergence(raw, df, a.group, out)
        plot_per_class(summ, a.group, out)
    print("\nwritten to", out)


if __name__ == "__main__":
    main()
