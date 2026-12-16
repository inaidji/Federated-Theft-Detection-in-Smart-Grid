"""Server-side aggregation rules, written explicitly so that the code and the
equations in the paper are the same thing.

Notation (per round t, K sampled clients):
    w_t        global model (flat vector)
    w_k        model returned by client k after local training
    delta_k    = w_k - w_t   (client update)
    p_k        = n_k / sum_j n_j  (sample weights)

All functions take `W` = stacked client models (K, P) and return the new global
vector plus a small info dict (logged for transparency, e.g. what was trimmed).
"""
from __future__ import annotations

import math

import torch


class Aggregator:
    name = "base"

    def __call__(self, w_global: torch.Tensor, W: torch.Tensor, n: torch.Tensor, rnd: int):
        raise NotImplementedError


class FedAvg(Aggregator):
    """w_{t+1} = sum_k p_k w_k  (McMahan et al., 2017). Also used by FedProx, whose
    difference is the proximal term in the *client* objective (see client.py)."""
    name = "fedavg"

    def __call__(self, w_global, W, n, rnd):
        p = (n / n.sum()).to(W.dtype)
        return p @ W, {}


class FedAdam(Aggregator):
    """Server-side Adam on the pseudo-gradient (Reddi et al., ICLR 2021, Alg. 2):

        Delta_t = sum_k p_k (w_k - w_t)
        m_t     = beta1 * m_{t-1} + (1 - beta1) * Delta_t
        v_t     = beta2 * v_{t-1} + (1 - beta2) * Delta_t (*) Delta_t     (elementwise)
        w_{t+1} = w_t + eta * m_hat_t / (sqrt(v_hat_t) + tau)

    with m_0 = v_0 = 0. Without bias correction (Reddi et al.'s formulation, default)
    m_hat = m, v_hat = v; with bias correction m_hat = m/(1-beta1^t), v_hat = v/(1-beta2^t).
    Clients still use Adam locally; that local optimiser state is reset every round
    and is independent of these server moments."""
    name = "fedadam"

    def __init__(self, eta=1e-2, beta1=0.9, beta2=0.99, tau=1e-3, bias_correction=False):
        self.eta, self.b1, self.b2, self.tau, self.bc = eta, beta1, beta2, tau, bias_correction
        self.m = self.v = None
        self.t = 0

    def __call__(self, w_global, W, n, rnd):
        p = (n / n.sum()).to(W.dtype)
        delta = p @ (W - w_global[None, :])
        if self.m is None:
            self.m = torch.zeros_like(w_global)
            self.v = torch.zeros_like(w_global)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * delta
        self.v = self.b2 * self.v + (1 - self.b2) * delta * delta
        m_hat, v_hat = self.m, self.v
        if self.bc:
            m_hat = self.m / (1 - self.b1 ** self.t)
            v_hat = self.v / (1 - self.b2 ** self.t)
        new = w_global + self.eta * m_hat / (v_hat.sqrt() + self.tau)
        return new, {"pseudo_grad_norm": float(delta.norm())}


def trim_count(beta: float, K: int) -> int:
    """Number of client values removed at EACH tail: k = floor(beta * K).
    Must satisfy 1 <= k and 2k < K, otherwise the rule is ill-defined:
    k = 0 silently degenerates to an unweighted mean (the flaw in the original
    experiments with K = 3, beta = 0.1)."""
    k = math.floor(beta * K + 1e-9)
    if k < 1 or 2 * k >= K:
        raise ValueError(f"trimmed mean ill-defined: beta={beta}, K={K} gives k={k}")
    return k


class TrimmedMean(Aggregator):
    """Coordinate-wise trimmed mean (Yin et al., ICML 2018): for every parameter
    coordinate, sort the K client values, drop the k largest and k smallest,
    average the remaining K - 2k (unweighted)."""
    name = "trimmed"

    def __init__(self, beta: float):
        self.beta = beta

    def __call__(self, w_global, W, n, rnd):
        K = W.shape[0]
        try:
            k = trim_count(self.beta, K)
        except ValueError:
            if K < 3:
                raise
            k = 1  # only reachable when client dropout shrinks a round; still trims
        srt, order = torch.sort(W, dim=0)
        kept = srt[k:K - k]
        # how often each client was trimmed (fraction of its coordinates removed)
        removed = torch.cat([order[:k], order[K - k:]]).reshape(-1)
        frac = torch.bincount(removed, minlength=K).float() / W.shape[1]
        return kept.mean(0), {"trim_k": k, "trimmed_frac_per_client": frac.tolist()}


class Median(Aggregator):
    """Coordinate-wise median (Yin et al., 2018)."""
    name = "median"

    def __call__(self, w_global, W, n, rnd):
        return W.median(dim=0).values, {}


class Krum(Aggregator):
    """(Multi-)Krum (Blanchard et al., NeurIPS 2017). Score of client i = sum of
    squared distances to its K - f - 2 nearest neighbours; select the m clients
    with lowest score and average them (m = 1: Krum)."""
    name = "krum"

    def __init__(self, f: int, m: int = 0):
        self.f, self.m = f, m

    def __call__(self, w_global, W, n, rnd):
        K = W.shape[0]
        nn_ = K - self.f - 2
        if nn_ < 1:
            raise ValueError(f"Krum needs K > f + 2 (K={K}, f={self.f})")
        D = torch.cdist(W, W) ** 2
        scores = torch.sort(D, dim=1).values[:, 1:nn_ + 1].sum(1)
        m = self.m if self.m > 0 else 1
        sel = torch.argsort(scores)[:m]
        return W[sel].mean(0), {"selected": sel.tolist()}


def build_aggregator(cfg) -> Aggregator:
    a = cfg.algo
    if a in ("fedavg", "fedprox"):
        return FedAvg()
    if a == "fedadam":
        return FedAdam(cfg.server_lr, cfg.beta1, cfg.beta2, cfg.tau, cfg.bias_correction)
    if a == "trimmed":
        trim_count(cfg.trim_beta, cfg.clients_per_round)  # fail fast
        return TrimmedMean(cfg.trim_beta)
    if a == "median":
        return Median()
    if a == "krum":
        return Krum(cfg.krum_f, cfg.multikrum_m)
    raise ValueError(f"unknown algo {a}")
