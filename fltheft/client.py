"""Client-side local training (honest and malicious)."""
from __future__ import annotations

import torch
from torch import nn

from .model import get_vector, set_vector


def local_train(model: nn.Module, data, ws, w_global: torch.Tensor, cfg, gen: torch.Generator,
                mu: float = 0.0, flip_labels: bool = False) -> tuple[torch.Tensor, float]:
    """E epochs of mini-batch Adam on the client's windows, starting from w_global.

    FedProx: the local objective is F_k(w) + mu/2 * ||w - w_global||^2; the proximal
    gradient is added to every step (Li et al., MLSys 2020). mu = 0 gives FedAvg.
    The local Adam state is created fresh at every round."""
    set_vector(model, w_global)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    lossf = nn.BCEWithLogitsLoss()
    anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    n = len(ws)
    tot, cnt = 0.0, 0
    for _ in range(cfg.local_epochs):
        perm = torch.randperm(n, generator=gen, device=ws.s.device)
        for i in range(0, n, cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            x = data.gather(ws.s[b], ws.t[b])
            y = ws.y[b]
            if flip_labels:
                y = 1.0 - y
            loss = lossf(model(x), y)
            if anchor is not None:
                prox = sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
                loss = loss + 0.5 * mu * prox
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(b)
            cnt += len(b)
    return get_vector(model), tot / max(cnt, 1)


def malicious_update(kind: str, model, data, ws, w_global, cfg, gen) -> torch.Tensor:
    """Model returned by a compromised client.

    label_flip : data poisoning - honest training on flipped labels (theft <-> normal).
    sign_flip  : w_g - s * (w_k - w_g)   (reversed, scaled honest update; s = attack_scale)
    gaussian   : w_g + N(0, sigma^2 I)   (random Byzantine update; sigma = attack_sigma)
    scaling    : w_g + s * (w_k' - w_g) where w_k' is trained on flipped labels
                 (boosted poisoning / model replacement)."""
    if kind == "gaussian":
        noise = torch.randn(w_global.shape, generator=gen, device=w_global.device)
        return w_global + cfg.attack_sigma * noise
    if kind == "label_flip":
        return local_train(model, data, ws, w_global, cfg, gen, flip_labels=True)[0]
    if kind == "sign_flip":
        w, _ = local_train(model, data, ws, w_global, cfg, gen)
        return w_global - cfg.attack_scale * (w - w_global)
    if kind == "scaling":
        w, _ = local_train(model, data, ws, w_global, cfg, gen, flip_labels=True)
        return w_global + cfg.attack_scale * (w - w_global)
    raise ValueError(f"unknown attack {kind}")
