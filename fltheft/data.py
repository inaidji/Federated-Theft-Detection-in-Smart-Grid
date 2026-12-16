"""Data loading, leakage-free splitting and windowing.

Dataset facts (verified on the raw files):
  * 16 DOE commercial reference building types x 4 sites, each a full 8,760-hour
    year of EnergyPlus-simulated hourly end-use data -> 64 building series,
    560,640 rows in total.
  * 10 numerical channels (electricity and gas end uses) + building type + label.
  * Labels: Normal and Theft1..Theft6, provided by the dataset (not injected by us),
    occurring as contiguous runs of hours.

Protocol (what makes it leakage-free):
  1. Every hour of every series gets a role (train / val / test) BEFORE windowing.
     In the default `week_blocked` split the roles are given to whole calendar weeks,
     identically for all 64 series, stratified over the year.
  2. Windows are cut only inside contiguous runs of a single role, so a training
     window and a test window never share an hour.
  3. Scaling statistics are fitted on training hours only (per series = per meter,
     which is what a meter/gateway can compute locally).
  4. The label of a window is the label of its LAST hour (the hour being classified),
     using only that hour and the W-1 hours before it.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

FEATURES = [
    "Electricity:Facility [kW](Hourly)",
    "Fans:Electricity [kW](Hourly)",
    "Cooling:Electricity [kW](Hourly)",
    "Heating:Electricity [kW](Hourly)",
    "InteriorLights:Electricity [kW](Hourly)",
    "InteriorEquipment:Electricity [kW](Hourly)",
    "Gas:Facility [kW](Hourly)",
    "Heating:Gas [kW](Hourly)",
    "InteriorEquipment:Gas [kW](Hourly)",
    "Water Heater:WaterSystems:Gas [kW](Hourly)",
]
CLASSES = ["Normal", "Theft1", "Theft2", "Theft3", "Theft4", "Theft5", "Theft6"]
HOURS = 8760
NUM_SITES = 4

ROLE_NONE, ROLE_TRAIN, ROLE_VAL, ROLE_TEST, ROLE_TEST_UNSEEN = 0, 1, 2, 3, 4
ROLE_NAMES = {ROLE_TRAIN: "train", ROLE_VAL: "val", ROLE_TEST: "test",
              ROLE_TEST_UNSEEN: "test_unseen"}


# ----------------------------------------------------------------------------- raw
def load_series(raw_dir: str) -> dict:
    """Return X (S,H,10) float32, cls (S,H) int8, types, sites. Cached as .npz."""
    cache = os.path.join(raw_dir, "..", "series_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    files = sorted(glob.glob(os.path.join(raw_dir, "*.xls")) + glob.glob(os.path.join(raw_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(
            f"no raw files in {raw_dir}: place the TDD2022 CSV (560,640 rows) there, see README")
    frames = [pd.read_csv(f) for f in files]
    if all("0" in f.columns for f in frames):
        # split files carrying the row index of the original dataset in column "0"
        df = pd.concat(frames, ignore_index=True).rename(columns={"0": "gidx"})
    else:
        # the public dataset as one file: the row order is the original order
        if len(frames) != 1:
            raise ValueError("expected a single TDD2022 CSV file in " + raw_dir)
        df = frames[0].drop(columns=[c for c in frames[0].columns if c.startswith("Unnamed")])
        df["gidx"] = np.arange(len(df))
    missing = [c for c in FEATURES + ["Class", "theft"] if c not in df.columns]
    if missing:
        raise ValueError(f"raw data lacks columns {missing}")
    df = df.sort_values("gidx").reset_index(drop=True)
    if len(df) != 560640 or not df["gidx"].is_unique:
        raise ValueError(f"unexpected raw data: {len(df)} rows")
    # rows of one building type are contiguous within each site block; blocks are
    # separated by large index jumps
    df["site"] = df.groupby("Class")["gidx"].transform(lambda g: (g.diff() > 1000).cumsum())
    df["hour"] = df.groupby(["Class", "site"]).cumcount()
    types = sorted(df["Class"].unique())
    S = len(types) * NUM_SITES
    X = np.zeros((S, HOURS, len(FEATURES)), np.float32)
    cls = np.zeros((S, HOURS), np.int8)
    stype, ssite = [], []
    for ti, t in enumerate(types):
        for site in range(NUM_SITES):
            s = ti * NUM_SITES + site
            g = df[(df["Class"] == t) & (df["site"] == site)].sort_values("hour")
            if len(g) != HOURS:
                raise ValueError(f"{t} site {site}: {len(g)} hours")
            X[s] = g[FEATURES].to_numpy(np.float32)
            cls[s] = g["theft"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(np.int8)
            stype.append(t)
            ssite.append(site)
    out = {"X": X, "cls": cls, "types": np.array(stype), "sites": np.array(ssite)}
    np.savez_compressed(cache, **out)
    return out


# ----------------------------------------------------------------------------- roles
def week_roles(split_seed: int, ratios=(0.7, 0.1, 0.2), chunk: int = 10) -> np.ndarray:
    """Role of each of the 52 weeks. Within every chunk of `chunk` consecutive weeks
    the test/val weeks are drawn at random, so every season is represented in every
    role. Identical for all series (a test week is a test week everywhere)."""
    rng = np.random.default_rng(split_seed)
    roles = np.full(52, ROLE_TRAIN, np.int8)
    for start in range(0, 52, chunk):
        idx = np.arange(start, min(start + chunk, 52))
        n_test = int(round(ratios[2] * len(idx)))
        n_val = int(round(ratios[1] * len(idx)))
        perm = rng.permutation(idx)
        roles[perm[:n_test]] = ROLE_TEST
        roles[perm[n_test:n_test + n_val]] = ROLE_VAL
    return roles


def hour_week(h: np.ndarray) -> np.ndarray:
    return np.minimum(h // 168, 51)  # the 365th day is attached to week 51


def assign_roles(cfg, types: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """(S,H) array of roles for the configured split protocol."""
    S = len(types)
    hours = np.arange(HOURS)
    wr = week_roles(cfg.split_seed, tuple(cfg.split_ratios))[hour_week(hours)]
    roles = np.tile(wr, (S, 1))
    if cfg.split == "week_blocked":
        return roles
    if cfg.split == "later_period":
        r = np.full(HOURS, ROLE_TRAIN, np.int8)
        start = cfg.later_period_start_hour
        r[start - 14 * 24:start] = ROLE_VAL   # last two weeks before the test period
        r[start:] = ROLE_TEST
        return np.tile(r, (S, 1))
    if cfg.split in ("leave_type_out", "leave_site_out"):
        if cfg.split == "leave_type_out":
            unseen = np.isin(types, cfg.holdout_types)
        else:
            unseen = np.isin(sites, cfg.holdout_sites)
        if not unseen.any():
            raise ValueError("hold-out selection is empty")
        r_unseen = np.where(wr == ROLE_TEST, ROLE_TEST_UNSEEN, ROLE_NONE).astype(np.int8)
        roles[unseen] = r_unseen
        return roles
    raise ValueError(f"unknown split {cfg.split}")


# ----------------------------------------------------------------------------- windows
def make_windows(roles: np.ndarray, W: int, stride_by_role: dict) -> dict:
    """Window end positions per role, cut only inside contiguous same-role runs."""
    out = {r: ([], []) for r in stride_by_role}
    S, H = roles.shape
    for s in range(S):
        r = roles[s]
        change = np.flatnonzero(np.diff(r)) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [H]])
        for a, b in zip(starts, ends):
            role = int(r[a])
            if role not in stride_by_role or b - a < W:
                continue
            e = np.arange(a + W - 1, b, stride_by_role[role])
            out[role][0].append(np.full(len(e), s))
            out[role][1].append(e)
    res = {}
    for role, (ss, ee) in out.items():
        if ss:
            res[role] = (np.concatenate(ss).astype(np.int64), np.concatenate(ee).astype(np.int64))
    return res


# ----------------------------------------------------------------------------- dataset
@dataclass
class WindowSet:
    s: torch.Tensor      # series index
    t: torch.Tensor      # end hour (inclusive)
    y: torch.Tensor      # binary label (float)
    c: torch.Tensor      # class 0..6 (long)

    def __len__(self):
        return int(self.s.shape[0])

    def subset(self, idx) -> "WindowSet":
        return WindowSet(self.s[idx], self.t[idx], self.y[idx], self.c[idx])


class TheftData:
    def __init__(self, cfg, device: str | torch.device = "cpu"):
        raw = load_series(cfg.raw_dir)
        self.types, self.sites = raw["types"], raw["sites"]
        X, cls = raw["X"].astype(np.float32), raw["cls"].astype(np.int64)
        self.S = X.shape[0]
        self.W = cfg.window
        self.roles = assign_roles(cfg, self.types, self.sites)

        # ---- scaling fitted on training hours only
        train_mask = self.roles == ROLE_TRAIN
        if cfg.scaling == "per_series":
            mean = np.zeros((self.S, 1, X.shape[2]), np.float32)
            std = np.ones_like(mean)
            fallback = week_roles(cfg.split_seed, tuple(cfg.split_ratios))[hour_week(np.arange(HOURS))] != ROLE_TEST
            for s in range(self.S):
                m = train_mask[s] if train_mask[s].any() else fallback  # unseen meter: own unlabeled history
                mean[s, 0] = X[s, m].mean(0)
                sd = X[s, m].std(0)
                std[s, 0] = np.where(sd < 1e-6, 1.0, sd)
        elif cfg.scaling == "global_train":
            xm = X[train_mask]
            mean = xm.mean(0)[None, None]
            sd = xm.std(0)
            std = np.where(sd < 1e-6, 1.0, sd)[None, None]
        else:
            raise ValueError(cfg.scaling)
        Xs = (X - mean) / std
        if cfg.time_features:
            h = np.arange(HOURS) % 24
            tf = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], -1).astype(np.float32)
            Xs = np.concatenate([Xs, np.broadcast_to(tf, (self.S, HOURS, 2))], -1)
        self.n_features = Xs.shape[2]
        self.device = torch.device(device)
        self.X = torch.tensor(Xs, dtype=torch.float32, device=self.device)
        self.cls = torch.tensor(cls, device=self.device)
        self.raw_bytes_per_hour = X.shape[2] * 4  # float32 readings, for communication accounting

        strides = {ROLE_TRAIN: cfg.train_stride, ROLE_VAL: cfg.eval_stride,
                   ROLE_TEST: cfg.eval_stride, ROLE_TEST_UNSEEN: cfg.eval_stride}
        wins = make_windows(self.roles, self.W, strides)
        self.sets: dict[str, WindowSet] = {}
        cls_np = cls
        for role, (s, t) in wins.items():
            name = ROLE_NAMES[role]
            if name in ("train", "val") and cfg.exclude_theft_train:
                # drop every window that contains any hour of an excluded theft type
                bad = np.zeros(len(s), bool)
                for k in range(self.W):
                    bad |= np.isin(cls_np[s, t - k], cfg.exclude_theft_train)
                s, t = s[~bad], t[~bad]
            c = cls_np[s, t]
            self.sets[name] = WindowSet(
                torch.tensor(s, device=self.device), torch.tensor(t, device=self.device),
                torch.tensor((c > 0).astype(np.float32), device=self.device),
                torch.tensor(c, device=self.device))
        self._offsets = torch.arange(-self.W + 1, 1, device=self.device)

    def gather(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        idx = t[:, None] + self._offsets[None, :]
        return self.X[s[:, None], idx]

    def summary(self) -> dict:
        out = {"n_series": self.S, "n_features": self.n_features, "window": self.W}
        for k, ws in self.sets.items():
            out[f"n_{k}"] = len(ws)
            out[f"{k}_class_counts"] = torch.bincount(ws.c, minlength=len(CLASSES)).tolist()
        return out
