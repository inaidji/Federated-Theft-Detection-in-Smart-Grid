"""Builds every results table (LaTeX) and figure (PDF) of the revised manuscript
directly from the run files in results/.  No number in the Results section is typed
by hand: re-running this script after new runs regenerates all of them.

Usage (from code/):  .venv\\Scripts\\python scripts\\paper_artifacts.py
Writes:  ../draft/tables/*.tex  and  ../draft/figures/*.pdf
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
# output folder: $PAPER_DIR, else the manuscript folder next to the code, else ./paper_outputs
_out = Path(os.environ.get("PAPER_DIR", ROOT.parent / "draft"))
if "PAPER_DIR" not in os.environ and not _out.exists():
    _out = ROOT / "paper_outputs"
TAB = _out / "tables"
FIG = _out / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

NAMES = {"centralized": "Centralised", "fedavg": "FedAvg", "fedprox": "FedProx", "fedadam": "FedAdam",
         "trimmed": "Trimmed mean", "median": "Median", "krum": "Krum"}
ORDER = ["fedavg", "fedprox", "fedadam", "trimmed", "median", "krum"]
# validated categorical palette (fixed slot per rule) + a marker per rule as secondary encoding
COLOR = {"fedavg": "#257de0", "fedprox": "#f47230", "fedadam": "#00b894", "trimmed": "#f2a600",
         "median": "#ee7fac", "krum": "#008a17", "centralized": "#444444"}
MARK = {"fedavg": "o", "fedprox": "s", "fedadam": "^", "trimmed": "D", "median": "v", "krum": "P", "centralized": None}
PARTS = [("iid", "IID"), ("dirichlet1.0", r"Dir($\alpha$=1.0)"), ("dirichlet0.1", r"Dir($\alpha$=0.1)"), ("natural", "Natural")]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#888888", "lines.linewidth": 1.4,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------- helpers
def runs(exp: str) -> pd.DataFrame:
    d = pd.read_csv(RES / exp / "report" / "runs.csv")
    d["part"] = np.where(d.partition == "dirichlet", "dirichlet" + d.alpha.astype(str), d.partition)
    return d


def load_json(exp: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(RES / exp / "*.json"))):
        with open(f) as fh:
            out.append(json.load(fh))
    return out


def ms(x, nd=3, pct=False) -> str:
    x = np.asarray(x, dtype=float)
    k = 100 if pct else 1
    if len(x) == 0 or np.all(np.isnan(x)):
        return "--"
    if len(x) == 1:
        return f"{k*x[0]:.{nd}f}"
    return f"{k*np.nanmean(x):.{nd}f}$\\pm${k*np.nanstd(x, ddof=1):.{nd}f}"


def ppv(tpr, fpr, pi):
    tpr, fpr = np.asarray(tpr), np.asarray(fpr)
    return tpr * pi / (tpr * pi + fpr * (1 - pi) + 1e-12)


def write(name: str, body: str):
    (TAB / name).write_text(body, encoding="utf8")
    print("wrote", TAB / name)


def bold_max(cells: list[str], values: list[float]) -> list[str]:
    v = np.array(values, dtype=float)
    if np.all(np.isnan(v)):
        return cells
    i = int(np.nanargmax(v))
    cells = list(cells)
    cells[i] = r"\textbf{" + cells[i] + "}"
    return cells


def r95(hist: list[dict]) -> int:
    h = pd.DataFrame(hist)
    fin = h.val_f1.iloc[-5:].mean()
    return int(h.loc[h.val_f1 >= 0.95 * fin, "round"].iloc[0])


# ----------------------------------------------------------------------------- E1
def e1():
    d = runs("exp1_main")
    js = load_json("exp1_main")
    rr = pd.DataFrame([dict(run=j["config"]["run_name"] if "run_name" in j["config"] else None,
                            algo=j["config"]["algo"], seed=j["config"]["seed"],
                            part=(j["config"]["partition"] + str(j["config"]["alpha"])) if j["config"]["partition"] == "dirichlet" else j["config"]["partition"],
                            r95=r95(j["history"]) if j["config"]["algo"] != "centralized" else np.nan) for j in js])
    d = d.merge(rr[["algo", "seed", "part", "r95"]], on=["algo", "seed", "part"], how="left")

    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Partition & Method & F1 & F1$^{*}$ & PR-AUC & FPR & FNR & $R_{95}$ \\",
             r"\midrule"]
    c = d[d.algo == "centralized"]
    lines.append("-- & Centralised & " + " & ".join([ms(c.f1), ms(c.valthr_f1), ms(c.pr_auc), ms(c.fpr), ms(c.fnr), "--"]) + r" \\")
    for p, pl in PARTS:
        lines.append(r"\midrule")
        sub = d[(d.part == p) & (d.algo != "centralized")]
        algos = [a for a in ORDER if a in set(sub.algo)]
        f1cells = [ms(sub[sub.algo == a].f1) for a in algos]
        f1cells = bold_max(f1cells, [sub[sub.algo == a].f1.mean() for a in algos])
        f1s = [ms(sub[sub.algo == a].valthr_f1) for a in algos]
        f1s = bold_max(f1s, [sub[sub.algo == a].valthr_f1.mean() for a in algos])
        for i, a in enumerate(algos):
            s = sub[sub.algo == a]
            first = rf"\multirow{{{len(algos)}}}{{*}}{{{pl}}}" if i == 0 else ""
            lines.append(f"{first} & {NAMES[a]} & " + " & ".join([f1cells[i], f1s[i], ms(s.pr_auc), ms(s.fpr), ms(s.fnr), ms(s.r95, 1)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e1_main.tex", "\n".join(lines) + "\n")

    # operating point: natural partition + IID FedAvg reference
    rows = [("Centralised", d[d.algo == "centralized"])] + \
           [(f"{NAMES[a]} (natural)", d[(d.part == "natural") & (d.algo == a)]) for a in ["fedavg", "fedprox", "fedadam", "trimmed"]] + \
           [("FedAvg (IID)", d[(d.part == "iid") & (d.algo == "fedavg")])]
    L = [r"\begin{tabular}{lcccccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{False alarms / 1000 normal} & \multicolumn{2}{c}{Missed / 1000 theft} & \multicolumn{2}{c}{PPV at $\pi=1\%$} & & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Method & $t=0.5$ & $t^{*}$ & $t=0.5$ & $t^{*}$ & $t=0.5$ & $t^{*}$ & ECE & \makecell{Min.\ building\\F1} \\", r"\midrule"]
    for lab, s in rows:
        L.append(lab + " & " + " & ".join([
            ms(1000 * s.fpr, 1), ms(1000 * s.valthr_fpr, 1), ms(1000 * s.fnr, 0), ms(1000 * s.valthr_fnr, 0),
            ms(ppv(1 - s.fnr, s.fpr, 0.01), 2), ms(ppv(1 - s.valthr_fnr, s.valthr_fpr, 0.01), 2),
            ms(s.ece), ms(s.series_f1_min)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e1_ops.tex", "\n".join(L) + "\n")

    # per-class detection rates
    cls = ["Normal"] + [f"Theft{i}" for i in range(1, 7)]
    L = [r"\begin{tabular}{l" + "c" * 7 + "}", r"\toprule",
         "Method & " + " & ".join(["Normal$^{\\dagger}$"] + [f"T{i}" for i in range(1, 7)]) + r" \\", r"\midrule"]
    for lab, s in rows:
        L.append(lab + " & " + " & ".join(ms(s[f"rate_{c}"], 3) for c in cls) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e1_classes.tex", "\n".join(L) + "\n")

    # confusion matrices (t = 0.5), mean counts over seeds; confusion = [[TN, FP], [FN, TP]]
    def cm_of(a, p):
        C = [np.array(j["final"]["test"]["confusion"]) for j in js
             if j["config"]["algo"] == a and (a == "centralized" or
             ((j["config"]["partition"] + str(j["config"]["alpha"])) if j["config"]["partition"] == "dirichlet" else j["config"]["partition"]) == p)]
        return np.mean(C, axis=0)
    cm_rows = [("Centralised", "centralized", None)] + \
              [(f"{NAMES[a]} (natural)", a, "natural") for a in ["fedavg", "fedprox", "fedadam", "trimmed"]] + \
              [("FedAvg (IID)", "fedavg", "iid")]
    L = [r"\begin{tabular}{lrrrrc}", r"\toprule",
         r"Method & TN & FP & FN & TP & Macro-F1 \\", r"\midrule"]
    for (lab, a, p), (_, s) in zip(cm_rows, rows):
        m = cm_of(a, p)
        L.append(lab + " & " + " & ".join(f"{v:,.0f}" for v in [m[0, 0], m[0, 1], m[1, 0], m[1, 1]]) + " & " + ms(s.macro_f1) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e1_confusion.tex", "\n".join(L) + "\n")

    # convergence figure
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1), sharey=True)
    cen = [j for j in js if j["config"]["algo"] == "centralized"]
    cen_val = np.mean([j["final"]["val"]["f1"] for j in cen])
    for ax, (p, pl) in zip(axes, PARTS):
        for a in ["fedavg", "fedprox", "fedadam", "trimmed"]:
            H = [pd.DataFrame(j["history"]).set_index("round").val_f1 for j in js
                 if j["config"]["algo"] == a and ((j["config"]["partition"] + str(j["config"]["alpha"])) if j["config"]["partition"] == "dirichlet" else j["config"]["partition"]) == p]
            if not H:
                continue
            M = pd.concat(H, axis=1)
            m, sd = M.mean(axis=1), M.std(axis=1)
            ax.plot(m.index, m.values, color=COLOR[a], label=NAMES[a], marker=MARK[a], markevery=(10, 20), markersize=4)
            ax.fill_between(m.index, (m - sd).values, (m + sd).values, color=COLOR[a], alpha=0.15, linewidth=0)
        ax.axhline(cen_val, color=COLOR["centralized"], linestyle="--", linewidth=1, label="Centralised (final)")
        ax.set_title(pl)
        ax.set_xlabel("Round")
        ax.set_ylim(0.5, 0.96)
    axes[0].set_ylabel("Validation F1")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.savefig(FIG / "fig_e1_convergence.pdf")
    plt.close(fig)

    # per-building-type F1, natural partition
    rows = []
    for j in js:
        cfg = j["config"]
        if cfg["algo"] == "centralized" or cfg["partition"] == "natural":
            for s in j["final"]["test_per_series"]:
                rows.append(dict(algo=cfg["algo"], type=s["type"], f1=s["f1"], fpr=s["fpr"]))
    t = pd.DataFrame(rows).groupby(["type", "algo"]).f1.mean().unstack()
    t = t.sort_values("fedavg")
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    y = np.arange(len(t))
    for a in ["centralized", "fedavg", "fedadam", "trimmed"]:
        ax.plot(t[a].values, y, linestyle="none", marker=MARK[a] or "|", markersize=5 if a != "centralized" else 9,
                color=COLOR[a], label=NAMES[a], markeredgewidth=1.5 if a == "centralized" else 0.8)
    ax.set_yticks(y)
    pretty = {"FullServiceRestaurant": "Full-service restaurant", "QuickServiceRestaurant": "Quick-service restaurant",
              "MidriseApartment": "Mid-rise apartment", "Stand-aloneRetail": "Stand-alone retail", "StripMall": "Strip mall",
              "SuperMarket": "Supermarket", "OutPatient": "Outpatient clinic", "LargeHotel": "Large hotel", "SmallHotel": "Small hotel",
              "LargeOffice": "Large office", "MediumOffice": "Medium office", "SmallOffice": "Small office",
              "PrimarySchool": "Primary school", "SecondarySchool": "Secondary school"}
    ax.set_yticklabels([pretty.get(s, s) for s in t.index])
    ax.set_xlabel("Test F1 (mean of 4 sites, 5 seeds)")
    ax.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.4, 1.0), columnspacing=0.8, handletextpad=0.3)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "fig_e1_building_types.pdf")
    plt.close(fig)
    write("e1_building_types.csv", t.round(4).to_csv())


# ----------------------------------------------------------------------------- E2
def e2():
    e = runs("exp2_sensitivity")
    d = runs("exp1_main")
    base = d[(d.seed < 3) & (d.algo != "centralized") & d.part.isin(["natural", "dirichlet0.1"])]
    a = pd.concat([e, base])
    spec = [("FedProx", r"$\mu=10^{-3}$", (a.algo == "fedprox") & (a.mu == 0.001)),
            ("", r"$\mu=10^{-2}$ (default)", (a.algo == "fedprox") & (a.mu == 0.01)),
            ("", r"$\mu=10^{-1}$", (a.algo == "fedprox") & (a.mu == 0.1)),
            ("", r"$\mu=1$", (a.algo == "fedprox") & (a.mu == 1.0)),
            ("FedAdam", r"$\eta=10^{-3}$", (a.algo == "fedadam") & (a.server_lr == 0.001)),
            ("", r"$\eta=10^{-2}$ (default)", (a.algo == "fedadam") & (a.server_lr == 0.01) & (~a.bias_correction.astype(bool))),
            ("", r"$\eta=10^{-2}$, bias corr.", (a.algo == "fedadam") & (a.server_lr == 0.01) & (a.bias_correction.astype(bool))),
            ("", r"$\eta=10^{-1}$", (a.algo == "fedadam") & (a.server_lr == 0.1)),
            ("Trimmed mean", r"$\beta=0.1$ (default)", (a.algo == "trimmed") & (a.trim_beta == 0.1) & (a.clients_per_round == 16)),
            ("", r"$\beta=0.2$", (a.algo == "trimmed") & (a.trim_beta == 0.2)),
            ("", r"$\beta=0.3$", (a.algo == "trimmed") & (a.trim_beta == 0.3)),
            ("", r"$\beta=0.1$, $K=32$", (a.algo == "trimmed") & (a.clients_per_round == 32)),
            ("FedAvg", r"$K=8$", (a.algo == "fedavg") & (a.clients_per_round == 8)),
            ("", r"$K=16$ (default)", (a.algo == "fedavg") & (a.clients_per_round == 16)),
            ("", r"$K=32$", (a.algo == "fedavg") & (a.clients_per_round == 32))]
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Natural} & \multicolumn{3}{c}{Dir($\alpha$=0.1)} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Rule & Setting & F1 & F1$^{*}$ & PR-AUC & F1 & F1$^{*}$ & PR-AUC \\", r"\midrule"]
    for rule, lab, m in spec:
        if rule and not L[-1].endswith(r"\midrule"):
            L.append(r"\midrule")
        cells = []
        for p in ["natural", "dirichlet0.1"]:
            s = a[m & (a.part == p)]
            assert len(s) == 3, (rule, lab, p, len(s))
            cells += [ms(s.f1), ms(s.valthr_f1), ms(s.pr_auc)]
        L.append(f"{rule} & {lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e2_sensitivity.tex", "\n".join(L) + "\n")


# ----------------------------------------------------------------------------- E3
def e3():
    e = runs("exp3_robustness")
    algos = [x for x in ORDER if x in set(e.algo)]
    atk = [("none", "No attack"), ("label_flip", "Label flipping"), ("sign_flip", "Sign flipping"), ("gaussian", "Gaussian")]
    for metric, fname, nd in [("pr_auc", "tab_e3_prauc.tex", 3), ("valthr_f1", "tab_e3_f1.tex", 3)]:
        L = [r"\begin{tabular}{ll" + "c" * len(algos) + "}", r"\toprule",
             r"Attack & $\rho$ & " + " & ".join(NAMES[x] for x in algos) + r" \\", r"\midrule"]
        for at, alab in atk:
            fr = [0.0] if at == "none" else [0.1, 0.2, 0.3]
            for i, f in enumerate(fr):
                s = e[(e.attack == at) & np.isclose(e.malicious_frac, f)]
                vals = [s[s.algo == x][metric] for x in algos]
                cells = bold_max([ms(v, nd) for v in vals], [v.mean() if len(v) else np.nan for v in vals])
                L.append((alab if i == 0 else "") + f" & {f:.1f} & " + " & ".join(cells) + r" \\")
            L.append(r"\midrule" if at != "gaussian" else r"\bottomrule")
        L.append(r"\end{tabular}")
        write(fname, "\n".join(L) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    for ax, (at, alab) in zip(axes, atk[1:]):
        for x in algos:
            ys, sds = [], []
            for f in [0.0, 0.1, 0.2, 0.3]:
                s = e[(e.algo == x) & ((e.attack == at) if f > 0 else (e.attack == "none")) & np.isclose(e.malicious_frac, f)].pr_auc
                ys.append(s.mean() if len(s) else np.nan)
                sds.append(s.std() if len(s) > 1 else 0)
            ax.errorbar([0, 10, 20, 30], ys, yerr=sds, color=COLOR[x], marker=MARK[x], markersize=4.5, capsize=2, label=NAMES[x])
        ax.set_title(alab)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xlabel(r"Malicious clients $\rho$ (%)")
        ax.axhline(0.40, color="#999999", linestyle=":", linewidth=1)
    axes[0].set_ylabel("Test PR-AUC")
    axes[0].text(29, 0.415, "chance (prevalence)", ha="right", fontsize=6.5, color="#666666")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.savefig(FIG / "fig_e3_robustness.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- E4
def e4():
    rows = []
    for j in load_json("exp4_generalization"):
        c, F = j["config"], j["final"]
        r = dict(split=c["split"], ex=tuple(c["exclude_theft_train"] or []), algo=c["algo"], seed=c["seed"])
        for key in ["test", "test_valthr", "test_unseen", "test_unseen_valthr"]:
            if F.get(key):
                for m in ["f1", "pr_auc", "fpr", "fnr"]:
                    r[f"{key}:{m}"] = F[key][m]
                for k, v in F[key]["per_class"].items():
                    r[f"{key}:rate_{k}"] = v["flagged_rate"]
        rows.append(r)
    d = pd.DataFrame(rows)
    algos = ["centralized", "fedavg", "fedprox", "fedadam", "trimmed"]
    L = [r"\begin{tabular}{l" + "c" * len(algos) + "}", r"\toprule",
         "Protocol / test set & " + " & ".join(NAMES[a] for a in algos) + r" \\", r"\midrule"]
    e1d = runs("exp1_main")
    ref = [e1d[(e1d.seed < 3) & (e1d.algo == a) & ((e1d.part == "natural") | (a == "centralized"))].valthr_f1 for a in algos]
    L.append(r"Week-blocked (E1, seeds 0--2) & " + " & ".join(ms(v) for v in ref) + r" \\")
    for sp, lab, keys in [("later_period", "Later period (Oct--Dec)", [("test_valthr", "")]),
                          ("leave_site_out", "Leave-site-out", [("test_valthr", ": seen sites"), ("test_unseen_valthr", ": unseen site")]),
                          ("leave_type_out", "Leave-type-out", [("test_valthr", ": seen types"), ("test_unseen_valthr", ": unseen types")])]:
        for key, suf in keys:
            cells = [ms(d[(d.split == sp) & (d.algo == a)][f"{key}:f1"]) for a in algos]
            L.append(lab + suf + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e4_generalization.tex", "\n".join(L) + "\n")

    # unseen theft types: detection rate of the excluded type, vs. the same type when seen (E1 natural, seeds 0-2)
    wb = d[d.split == "week_blocked"].copy()
    wb["k"] = wb.ex.apply(lambda t: t[0])
    algos = ["centralized", "fedavg", "trimmed"]
    L = [r"\begin{tabular}{l" + "cc" * len(algos) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{NAMES[a]}}}" for a in algos) + r" \\",
         "".join(rf"\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(algos))),
         "Theft type & " + " & ".join(["seen", "unseen"] * len(algos)) + r" \\", r"\midrule"]
    labels = {1: r"T1 ($\alpha x$)", 2: "T2 (zeros)", 3: r"T3 ($\alpha_h x$)", 4: r"T4 ($\alpha_h\bar{x}$)", 5: r"T5 ($\bar{x}$)", 6: "T6 (reversal)"}
    for k in range(1, 7):
        cells = []
        for a in algos:
            seen = e1d[(e1d.seed < 3) & (e1d.algo == a) & ((e1d.part == "natural") | (a == "centralized"))][f"rate_Theft{k}"]
            un = wb[(wb.k == k) & (wb.algo == a)][f"test:rate_Theft{k}"]
            cells += [ms(seen), ms(un)]
        L.append(labels[k] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e4_unseen_theft.tex", "\n".join(L) + "\n")


# ----------------------------------------------------------------------------- E5
def e5():
    e = runs("exp5_scalability")
    d = runs("exp1_main")
    js = {(j["config"]["algo"], j["config"]["partition"], j["config"]["num_clients"], j["config"]["dropout_rate"], j["config"]["seed"]): j
          for j in load_json("exp5_scalability") + load_json("exp1_main")}
    cfgs = [("IID, $N=64$, $K=16$", d[(d.part == "iid") & (d.seed < 3)], "iid", 64, 0.0),
            ("IID, $N=128$, $K=32$", e[(e.partition == "iid") & (e.num_clients == 128)], "iid", 128, 0.0),
            ("IID, $N=256$, $K=32$", e[(e.partition == "iid") & (e.num_clients == 256)], "iid", 256, 0.0),
            ("Natural, no failures", d[(d.part == "natural") & (d.seed < 3)], "natural", 64, 0.0),
            ("Natural, 10\\% failures", e[(e.partition == "natural") & (e.dropout_rate == 0.1)], "natural", 64, 0.1),
            ("Natural, 30\\% failures", e[(e.partition == "natural") & (e.dropout_rate == 0.3)], "natural", 64, 0.3)]
    L = [r"\begin{tabular}{lccccccr}", r"\toprule",
         r" & \multicolumn{3}{c}{FedAvg} & \multicolumn{3}{c}{Trimmed mean} & \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Configuration & F1 & F1$^{*}$ & PR-AUC & F1 & F1$^{*}$ & PR-AUC & \makecell{Traffic\\(GiB)} \\", r"\midrule"]
    for lab, s, p, n, dr in cfgs:
        cells = []
        for a in ["fedavg", "trimmed"]:
            x = s[s.algo == a]
            cells += [ms(x.f1), ms(x.valthr_f1), ms(x.pr_auc)]
        tb = s[s.algo == "fedavg"].total_MB.mean() / 1024
        L.append(lab + " & " + " & ".join(cells) + f" & {tb:.2f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e5_scalability.tex", "\n".join(L) + "\n")


# ----------------------------------------------------------------------------- E6
def e6():
    p = runs("exp6_privacy")
    d = runs("exp1_main")
    nodp = d[(d.part == "natural") & (d.algo == "fedavg") & (d.seed < 3)]
    L = [r"\begin{tabular}{ccccccc}", r"\toprule",
         r"$z$ & $\varepsilon$ ($\delta=10^{-5}$) & F1 & F1$^{*}$ & PR-AUC & ROC-AUC & MIA AUC \\", r"\midrule",
         r"0 (no DP) & $\infty$ & " + " & ".join([ms(nodp.f1), ms(nodp.valthr_f1), ms(nodp.pr_auc), ms(nodp.roc_auc), ms(nodp.mia_auc)]) + r" \\"]
    for z, s in p.groupby("dp_noise_multiplier"):
        L.append(f"{z:g} & {s.epsilon.mean():.1f} & " + " & ".join([ms(s.f1), ms(s.valthr_f1), ms(s.pr_auc), ms(s.roc_auc), ms(s.mia_auc)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_e6_privacy.tex", "\n".join(L) + "\n")

    # membership inference over all experiments
    allr = pd.concat([runs(x).assign(exp=x) for x in ["exp1_main", "exp2_sensitivity", "exp3_robustness", "exp5_scalability", "exp6_privacy"]])
    m = allr.mia_auc
    summary = dict(n=len(m), mean=m.mean(), min=m.min(), max=m.max(),
                   central=d[d.algo == "centralized"].mia_auc.mean())
    (TAB / "mia_summary.json").write_text(json.dumps(summary, indent=1))
    print("MIA", summary)


# ----------------------------------------------------------------------------- E7
def e7():
    """FedDP-style voting classifier (RF + kNN + bagging) vs. the LSTM, same protocol."""
    js = load_json("exp7_baseline")
    if not js:
        return
    rows = []
    for j in js:
        c, f = j["config"], j["final"]
        part = "--" if c["algo"] == "centralized" else (
            c["partition"] + (str(c["alpha"]) if c["partition"] == "dirichlet" else ""))
        rows.append(dict(model="voting", algo=c["algo"], part=part, seed=c["seed"],
                         f1=f["test"]["f1"], valthr_f1=f["test_valthr"]["f1"], pr_auc=f["test"]["pr_auc"],
                         fpr=f["test"]["fpr"], fnr=f["test"]["fnr"],
                         t6=f["test"]["per_class"]["Theft6"]["flagged_rate"],
                         mb=(j["communication"]["total_upload_bytes"] or np.nan) / 2**20))
    v = pd.DataFrame(rows)
    d = runs("exp1_main")
    d = d[d.seed <= 2]
    lstm = []
    for lab, s in [("Centralised", d[d.algo == "centralized"])] + \
                  [(f"{NAMES[a]}", d[(d.part == p) & (d.algo == a)]) for p in ["natural", "iid", "dirichlet0.1"] for a in ["fedavg", "fedadam"]]:
        lstm.append((lab, s))
    plab = {"--": "--", "natural": "Natural", "iid": "IID", "dirichlet0.1": r"Dir($\alpha$=0.1)", "dirichlet1.0": r"Dir($\alpha$=1.0)"}
    L = [r"\begin{tabular}{lllccccccc}", r"\toprule",
         r"Model & Training & Partition & F1 & F1$^{*}$ & PR-AUC & FPR & FNR & T6 rate & Upload (MiB) \\", r"\midrule"]
    def row(model, train, part, s, mb):
        return " & ".join([model, train, part, ms(s.f1), ms(s.valthr_f1), ms(s.pr_auc), ms(s.fpr), ms(s.fnr), ms(s.t6 if "t6" in s else s.rate_Theft6), mb]) + r" \\"
    for p in ["--", "natural", "iid", "dirichlet0.1"]:
        s = d[d.algo == "centralized"] if p == "--" else None
        if p == "--":
            L.append(row("LSTM", "Centralised", "--", s, "--"))
        else:
            for a in ["fedavg", "fedadam"]:
                s = d[(d.part == p) & (d.algo == a)]
                L.append(row("LSTM", NAMES[a], plab[p], s, f"{1.51 * 1024 / 2:.0f}"))
        sv = v[v.part == p]
        if len(sv):
            mb = "--" if p == "--" else f"{sv.mb.mean():.0f}"
            L.append(row("Voting", "Centralised" if p == "--" else "One-shot ensemble", plab[p], sv, mb))
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write("tab_e7_baseline.tex", "\n".join(L) + "\n")


if __name__ == "__main__":
    e1(); e2(); e3(); e4(); e5(); e6(); e7()
