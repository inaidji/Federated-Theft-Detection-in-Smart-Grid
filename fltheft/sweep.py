"""Run a grid of experiments with several worker processes sharing the GPU.
Resumable: runs whose result file exists are skipped.

YAML format:
    exp: main
    rounds: 100            # any Config key = base value
    grid:                  # cartesian product
      algo: [fedavg, fedprox, fedadam, trimmed]
      seed: [0, 1, 2, 3, 4]
    variants:              # optional; each entry is merged into every grid point
      - {partition: iid}
      - {partition: dirichlet, alpha: 0.1}

    python -m fltheft.sweep configs/main.yaml --workers 3 [--dry]
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

from .config import load_config


def expand(path: str) -> list[dict]:
    with open(path, encoding="utf8") as f:
        d = yaml.safe_load(f)
    grid = d.pop("grid", {}) or {}
    variants = d.pop("variants", None) or [{}]
    keys = list(grid)
    jobs = []
    for combo in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
        for v in variants:
            job = {**d, **dict(zip(keys, combo)), **v}
            jobs.append(job)
    return jobs


def _fmt(v):
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(map(str, v)) + "]"
    return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    jobs = expand(a.spec)
    todo = []
    for j in jobs:
        cfg = load_config(None, extra=j)
        path = os.path.join(cfg.out_dir, cfg.exp, cfg.run_name + ".json")
        if not os.path.exists(path):
            todo.append((cfg.run_name, [f"{k}={_fmt(v)}" for k, v in j.items()], cfg))
    print(f"{len(jobs)} jobs, {len(todo)} to run")
    if a.dry:
        for name, _, _ in todo:
            print("  ", name)
        return
    log_dir = os.path.join("results", "logs")
    os.makedirs(log_dir, exist_ok=True)

    def work(item):
        name, sets, cfg = item
        log = os.path.join(log_dir, f"{cfg.exp}__{name}.log")
        t0 = time.time()
        with open(log, "w", encoding="utf8") as f:
            r = subprocess.run([sys.executable, "-m", "fltheft.run", "--set", *sets],
                               stdout=f, stderr=subprocess.STDOUT)
        status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode}) see {log}"
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {status} {(time.time() - t0) / 60:.1f} min", flush=True)
        return r.returncode

    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(work, todo))
    print(f"finished: {codes.count(0)} ok, {len(codes) - codes.count(0)} failed")


if __name__ == "__main__":
    main()
