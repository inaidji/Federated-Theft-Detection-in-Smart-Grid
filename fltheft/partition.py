"""Assignment of training windows to federated clients + heterogeneity statistics.

natural   : one client per building series (64 meters; 16 building types x 4 sites).
            Feature/quantity skew comes from the buildings themselves.
iid       : training windows shuffled and split into N equal shards.
dirichlet : label skew. For each of the 7 classes (Normal, Theft1..6) the class's
            windows are split over the N clients with proportions p ~ Dir(alpha * 1_N)
            (Hsu et al., 2019). Smaller alpha = more heterogeneous.
"""
from __future__ import annotations

import numpy as np

from .data import CLASSES


def partition(cfg, s: np.ndarray, c: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Return a list of index arrays into the training window set, one per client."""
    n = len(s)
    if cfg.partition == "natural":
        return [np.flatnonzero(s == sid) for sid in np.unique(s)]
    if cfg.partition == "iid":
        return [np.sort(p) for p in np.array_split(rng.permutation(n), cfg.num_clients)]
    if cfg.partition == "dirichlet":
        N, K = cfg.num_clients, len(CLASSES)
        for _attempt in range(20000):  # acceptance ~0.1% at alpha=0.1, N=64, min 200
            parts = [[] for _ in range(N)]
            for k in range(K):
                idx = rng.permutation(np.flatnonzero(c == k))
                p = rng.dirichlet(np.full(N, cfg.alpha))
                cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
                for i, chunk in enumerate(np.split(idx, cuts)):
                    parts[i].append(chunk)
            parts = [np.sort(np.concatenate(p)) for p in parts]
            if min(len(p) for p in parts) >= cfg.min_client_size:
                return parts
        raise RuntimeError("could not satisfy min_client_size; lower it or raise alpha")
    raise ValueError(f"unknown partition {cfg.partition}")


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def heterogeneity(parts: list[np.ndarray], s: np.ndarray, c: np.ndarray, types: np.ndarray) -> dict:
    """Client x class table and summary statistics used in the paper.

    label_jsd_mean : mean Jensen-Shannon divergence (base 2, in [0,1]) between each
                     client's 7-class label distribution and the global one.
    binary_jsd_mean: same, on the normal/theft split only.
    types_per_client / size statistics: feature and quantity skew."""
    K = len(CLASSES)
    table = np.stack([np.bincount(c[p], minlength=K) for p in parts])
    glob = table.sum(0) / table.sum()
    dist = table / table.sum(1, keepdims=True)
    jsd = [_jsd(d, glob) for d in dist]
    bglob = np.array([glob[0], 1 - glob[0]])
    bjsd = [_jsd(np.array([d[0], 1 - d[0]]), bglob) for d in dist]
    sizes = table.sum(1)
    tpc = [len(np.unique(types[s[p]])) for p in parts]
    srt = np.sort(sizes)
    gini = float((2 * np.arange(1, len(srt) + 1) - len(srt) - 1) @ srt / (len(srt) * srt.sum()))
    return {
        "client_class_table": table.tolist(),
        "client_types": [sorted(set(types[s[p]].tolist())) for p in parts],
        "label_jsd_mean": float(np.mean(jsd)),
        "label_jsd_max": float(np.max(jsd)),
        "binary_jsd_mean": float(np.mean(bjsd)),
        "theft_fraction_min": float(1 - dist[:, 0].max()),
        "theft_fraction_max": float(1 - dist[:, 0].min()),
        "size_min": int(sizes.min()), "size_max": int(sizes.max()),
        "size_mean": float(sizes.mean()), "size_gini": gini,
        "types_per_client_mean": float(np.mean(tpc)),
    }
