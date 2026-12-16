"""Run one experiment.

    python -m fltheft.run --config configs/base.yaml --set algo=trimmed trim_beta=0.2 seed=3
"""
from __future__ import annotations

import argparse
import json
import math
import os

from .config import load_config
from .fl import run


def _clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    path = os.path.join(cfg.out_dir, cfg.exp, cfg.run_name + ".json")
    if os.path.exists(path) and not a.force:
        print("exists, skipping:", path)
        return
    res = run(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(_clean(res), f)
    os.replace(tmp, path)
    fin = res["final"].get("test", {})
    print(f"DONE {cfg.run_name}: test acc={fin.get('accuracy', float('nan')):.4f} "
          f"f1={fin.get('f1', float('nan')):.4f} pr_auc={fin.get('pr_auc', float('nan')):.4f} "
          f"({res['wall_time_s'] / 60:.1f} min) -> {path}")


if __name__ == "__main__":
    main()
