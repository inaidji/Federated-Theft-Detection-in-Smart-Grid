"""Experiment configuration. Every run is fully described by one Config, which is
saved next to its results so each number in the paper can be traced to a config."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

import yaml


@dataclass
class Config:
    # ---- bookkeeping
    exp: str = "debug"
    run_name: str = ""          # filled automatically if empty
    seed: int = 0               # model init, client sampling, local shuffling
    split_seed: int = 12345     # train/val/test week assignment (fixed across seeds)
    partition_seed: int = -1    # -1 -> use `seed` (partition varies with seed)
    out_dir: str = "results"
    device: str = "cuda"
    save_preds: bool = True

    # ---- data
    raw_dir: str = "data/raw"
    window: int = 24            # hours per input sequence
    train_stride: int = 1
    eval_stride: int = 1
    time_features: bool = True  # add sin/cos hour-of-day
    scaling: str = "per_series"  # per_series | global_train
    # split protocol: week_blocked | later_period | leave_type_out | leave_site_out
    split: str = "week_blocked"
    split_ratios: tuple = (0.7, 0.1, 0.2)
    later_period_start_hour: int = 6552  # 1 Oct (day 273) for later_period
    holdout_types: list = field(default_factory=lambda: [
        "Hospital", "SmallOffice", "Warehouse", "QuickServiceRestaurant"])
    holdout_sites: list = field(default_factory=lambda: [3])
    exclude_theft_train: list = field(default_factory=list)  # e.g. [2] -> Theft2 unseen

    # ---- federation
    partition: str = "natural"   # natural | iid | dirichlet
    num_clients: int = 64        # used by iid / dirichlet (natural = one client per building series)
    alpha: float = 0.5           # Dirichlet concentration
    min_client_size: int = 200
    clients_per_round: int = 16
    rounds: int = 100
    local_epochs: int = 2
    batch_size: int = 64
    lr: float = 1e-3             # local Adam learning rate
    dropout_rate: float = 0.0    # probability that a selected client fails to report in a round

    # ---- algorithm: fedavg | fedprox | fedadam | trimmed | median | krum | centralized
    algo: str = "fedavg"
    mu: float = 0.01             # FedProx proximal coefficient
    server_lr: float = 1e-2      # FedAdam eta
    beta1: float = 0.9
    beta2: float = 0.99
    tau: float = 1e-3            # FedAdam adaptivity / epsilon
    bias_correction: bool = False
    trim_beta: float = 0.1       # fraction trimmed at EACH tail; k = floor(beta*K) must be >= 1
    krum_f: int = 2              # assumed number of Byzantine clients for (multi-)Krum
    multikrum_m: int = 0         # 0 -> plain Krum (select 1)

    # ---- adversarial clients: none | label_flip | sign_flip | gaussian | scaling
    attack: str = "none"
    malicious_frac: float = 0.0
    attack_scale: float = 4.0
    attack_sigma: float = 1.0

    # ---- client-level differential privacy (DP-FedAvg); 0 disables
    dp_clip: float = 0.0
    dp_noise_multiplier: float = 0.0
    dp_delta: float = 1e-5

    # ---- evaluation
    eval_every: int = 1          # validation metrics every n rounds
    test_every: int = 10         # test metrics every n rounds (checkpoints)
    mia_samples: int = 20000     # membership-inference evaluation (0 disables)

    # ---- centralized baseline
    central_epochs: int = 30
    central_patience: int = 3

    def resolve(self) -> "Config":
        if self.partition_seed < 0:
            self.partition_seed = self.seed
        if not self.run_name:
            self.run_name = default_run_name(self)
        return self

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def default_run_name(c: Config) -> str:
    parts = [c.algo, c.partition]
    if c.partition == "dirichlet":
        parts.append(f"a{c.alpha:g}")
    if c.split != "week_blocked":
        parts.append(c.split)
    if c.exclude_theft_train:
        parts.append("noT" + "-".join(map(str, c.exclude_theft_train)))
    if c.algo == "fedprox":
        parts.append(f"mu{c.mu:g}")
    if c.algo == "fedadam":
        parts.append(f"eta{c.server_lr:g}" + ("bc" if c.bias_correction else ""))
    if c.algo == "trimmed":
        parts.append(f"b{c.trim_beta:g}")
    if c.attack != "none":
        parts.append(f"{c.attack}{c.malicious_frac:g}")
    if c.dp_noise_multiplier > 0:
        parts.append(f"dp{c.dp_noise_multiplier:g}c{c.dp_clip:g}")
    if c.dropout_rate > 0:
        parts.append(f"drop{c.dropout_rate:g}")
    if c.partition != "natural":
        parts.append(f"N{c.num_clients}")
    parts.append(f"K{c.clients_per_round}")
    parts.append(f"s{c.seed}")
    return "_".join(parts)


def _coerce(old: Any, value: str) -> Any:
    if isinstance(old, bool):
        return value.lower() in ("1", "true", "yes")
    if isinstance(old, int):
        return int(value)
    if isinstance(old, float):
        return float(value)
    if isinstance(old, (list, tuple)):
        v = yaml.safe_load(value)
        return list(v) if isinstance(v, (list, tuple)) else [v]
    return value


def load_config(path: str | None = None, overrides: list[str] | None = None,
                extra: dict | None = None) -> Config:
    c = Config()
    if path:
        with open(path, encoding="utf8") as f:
            d = yaml.safe_load(f) or {}
        d.pop("grid", None)
        for k, v in d.items():
            if not hasattr(c, k):
                raise KeyError(f"unknown config key {k}")
            setattr(c, k, v)
    for k, v in (extra or {}).items():
        if not hasattr(c, k):
            raise KeyError(f"unknown config key {k}")
        setattr(c, k, v)
    for o in overrides or []:
        k, v = o.split("=", 1)
        if not hasattr(c, k):
            raise KeyError(f"unknown config key {k}")
        setattr(c, k, _coerce(getattr(c, k), v))
    return c.resolve()


def dump(c: Config) -> str:
    return json.dumps(c.to_dict(), indent=2)
