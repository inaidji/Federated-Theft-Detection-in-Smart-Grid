"""Client-level differential privacy (DP-FedAvg, McMahan et al., ICLR 2018) and its
Renyi-DP accountant for the sampled Gaussian mechanism (Mironov et al., 2019)."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import gammaln, logsumexp


def dp_fedavg(w_global: torch.Tensor, W: torch.Tensor, clip: float, z: float,
              gen: torch.Generator) -> tuple[torch.Tensor, dict]:
    """Clip every client update to L2 norm <= clip, average with a fixed
    denominator K, add Gaussian noise N(0, (z*clip/K)^2 I)."""
    K = W.shape[0]
    D = W - w_global[None, :]
    norms = D.norm(dim=1)
    D = D * torch.clamp(clip / (norms + 1e-12), max=1.0)[:, None]
    noise = torch.randn(w_global.shape, generator=gen, device=W.device) * (z * clip / K)
    return w_global + D.sum(0) / K + noise, {
        "update_norm_median": float(norms.median()), "clipped_frac": float((norms > clip).float().mean())}


def _rdp_sampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """RDP of order alpha (integer >= 2) for the Poisson-sampled Gaussian mechanism."""
    if q == 1.0:
        return alpha / (2 * sigma ** 2)
    k = np.arange(alpha + 1)
    log_binom = gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
    terms = log_binom + (alpha - k) * math.log1p(-q) + k * math.log(q) + (k * k - k) / (2 * sigma ** 2)
    return float(logsumexp(terms)) / (alpha - 1)


def epsilon(q: float, sigma: float, steps: int, delta: float) -> float:
    """(epsilon, delta)-DP after `steps` rounds with client sampling rate q."""
    if sigma <= 0:
        return float("inf")
    best = float("inf")
    for a in range(2, 256):
        rdp = steps * _rdp_sampled_gaussian(q, sigma, a)
        best = min(best, rdp + math.log(1 / delta) / (a - 1))
    return best
