"""Federated simulation loop and centralized baseline."""
from __future__ import annotations

import os
import platform
import time

import numpy as np
import torch
from torch import nn

from . import metrics as M
from .aggregators import build_aggregator
from .client import local_train, malicious_update
from .data import TheftData
from .model import LSTMDetector, get_vector, num_params, set_vector
from .partition import heterogeneity, partition
from .privacy import dp_fedavg, epsilon


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def env_info() -> dict:
    d = {"python": platform.python_version(), "torch": torch.__version__,
         "platform": platform.platform(), "cpu": platform.processor()}
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
        d["cuda"] = torch.version.cuda
    return d


def _log(msg: str):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def final_evaluation(cfg, model, data, w, out_prefix: str | None) -> dict:
    """Threshold chosen on validation; test metrics at 0.5 and at that threshold."""
    set_vector(model, w)
    res = {}
    pv = M.predict(model, data, data.sets["val"])
    yv = data.sets["val"].y.cpu().numpy()
    thr = M.best_threshold(yv, pv)
    res["val"] = M.compute_metrics(yv, data.sets["val"].c.cpu().numpy(), pv, 0.5)
    preds = {}
    for name in ("test", "test_unseen"):
        if name not in data.sets:
            continue
        ws = data.sets[name]
        p = M.predict(model, data, ws)
        y, c = ws.y.cpu().numpy(), ws.c.cpu().numpy()
        res[name] = M.compute_metrics(y, c, p, 0.5)
        res[name + "_valthr"] = M.compute_metrics(y, c, p, thr)
        # per-meter (series) F1: fairness across buildings
        s = ws.s.cpu().numpy()
        per = []
        for sid in np.unique(s):
            m = s == sid
            mm = M.compute_metrics(y[m], c[m], p[m], 0.5)
            per.append({"series": int(sid), "type": str(data.types[sid]), "site": int(data.sites[sid]),
                        "f1": mm["f1"], "accuracy": mm["accuracy"], "fpr": mm["fpr"], "fnr": mm["fnr"]})
        res[name + "_per_series"] = per
        preds[name] = p.astype(np.float16)
    if cfg.mia_samples > 0 and "test" in data.sets:
        res["mia_auc"] = M.membership_inference_auc(model, data, data.sets["train"], data.sets["test"],
                                                    cfg.mia_samples, cfg.seed)
    if out_prefix and cfg.save_preds and preds:
        np.savez_compressed(out_prefix + "_preds.npz", **preds)
    return res


def run_federated(cfg, data: TheftData, out_prefix: str | None = None) -> dict:
    seed_everything(cfg.seed)
    dev = data.device
    gen = torch.Generator(device=dev); gen.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    tr = data.sets["train"]
    s_np, c_np = tr.s.cpu().numpy(), tr.c.cpu().numpy()
    parts = partition(cfg, s_np, c_np, np.random.default_rng(cfg.partition_seed))
    het = heterogeneity(parts, s_np, c_np, data.types)
    clients = [tr.subset(torch.tensor(p, device=dev)) for p in parts]
    N = len(clients)
    K = min(cfg.clients_per_round, N)
    n_k = torch.tensor([len(cw) for cw in clients], dtype=torch.float64, device=dev)

    n_mal = int(round(cfg.malicious_frac * N)) if cfg.attack != "none" else 0
    malicious = set(np.random.default_rng(cfg.seed + 7919).choice(N, n_mal, replace=False).tolist())

    model = LSTMDetector(data.n_features).to(dev)
    w = get_vector(model)
    P = w.numel()
    use_dp = cfg.dp_noise_multiplier > 0 or cfg.dp_clip > 0
    agg = None if use_dp else build_aggregator(cfg)
    mu = cfg.mu if cfg.algo == "fedprox" else 0.0

    _log(f"{cfg.run_name}: N={N} K={K} P={P} train={len(tr)} malicious={n_mal} "
         f"jsd={het['label_jsd_mean']:.3f}")
    hist, ckpt, info_log = [], [], []
    yv = data.sets["val"].y.cpu().numpy()
    t_client, t_agg = [], []
    for rnd in range(1, cfg.rounds + 1):
        sel = rng.choice(N, K, replace=False)
        if cfg.dropout_rate > 0:  # stragglers / failed uploads are simply missing this round
            alive = sel[rng.random(K) >= cfg.dropout_rate]
            sel = alive if len(alive) >= 3 else sel[:3]
        Ws, losses = [], []
        t0 = time.perf_counter()
        for k in sel:
            if k in malicious:
                Ws.append(malicious_update(cfg.attack, model, data, clients[k], w, cfg, gen))
            else:
                wk, lk = local_train(model, data, clients[k], w, cfg, gen, mu=mu)
                Ws.append(wk); losses.append(lk)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_client.append((time.perf_counter() - t0) / len(sel))
        Wt = torch.stack(Ws).to(torch.float64)
        t1 = time.perf_counter()
        if use_dp:
            w_new, info = dp_fedavg(w.double(), Wt, cfg.dp_clip, cfg.dp_noise_multiplier, gen)
        else:
            w_new, info = agg(w.double(), Wt, n_k[sel], rnd)
        w = w_new.float()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_agg.append(time.perf_counter() - t1)
        if rnd % 10:  # keep the per-client trimming record only every 10th round (file size)
            info.pop("trimmed_frac_per_client", None)
        info_log.append({"round": rnd, "selected": sel.tolist(),
                         "malicious_selected": int(sum(int(k) in malicious for k in sel)), **info})

        if not torch.isfinite(w).all():
            _log(f"round {rnd}: non-finite global model, stopping (diverged)")
            hist.append({"round": rnd, "diverged": True})
            break
        if rnd % cfg.eval_every == 0 or rnd == cfg.rounds:
            set_vector(model, w)
            pv = M.predict(model, data, data.sets["val"])
            h = {"round": rnd, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                 **{f"val_{k}": v for k, v in M.quick_metrics(yv, pv).items()}}
            hist.append(h)
        if rnd % cfg.test_every == 0 or rnd == cfg.rounds:
            set_vector(model, w)
            ws = data.sets["test"]
            pt = M.predict(model, data, ws)
            ckpt.append({"round": rnd, **M.quick_metrics(ws.y.cpu().numpy(), pt)})
            _log(f"round {rnd}: val_f1={hist[-1]['val_f1']:.4f} test_acc={ckpt[-1]['accuracy']:.4f} "
                 f"test_f1={ckpt[-1]['f1']:.4f}")

    final = final_evaluation(cfg, model, data, w, out_prefix)
    bytes_model = P * 4
    rounds_done = len(info_log)
    train_hours = int((data.roles == 1).sum())
    comm = {
        "params": P, "bytes_per_model": bytes_model,
        "uplink_bytes_per_round": K * bytes_model, "downlink_bytes_per_round": K * bytes_model,
        "total_bytes": 2 * bytes_model * sum(len(i["selected"]) for i in info_log),
        "per_client_total_bytes_expected": 2 * bytes_model * rounds_done * K / N,
        "raw_training_data_bytes": train_hours * data.raw_bytes_per_hour,
    }
    out = {
        "history": hist, "checkpoints": ckpt, "final": final, "heterogeneity": het,
        "round_info": info_log, "malicious_clients": sorted(malicious),
        "communication": comm,
        "timing": {"client_train_s_mean": float(np.mean(t_client)),
                   "aggregation_s_mean": float(np.mean(t_agg)),
                   "client_train_s_per_window_epoch": float(np.mean(t_client)) /
                   max(float(n_k.mean()) * cfg.local_epochs, 1)},
    }
    if use_dp:
        out["privacy"] = {"epsilon": epsilon(K / N, cfg.dp_noise_multiplier, rounds_done, cfg.dp_delta),
                          "delta": cfg.dp_delta, "q": K / N, "rounds": rounds_done}
    if dev.type == "cuda":
        out["timing"]["gpu_peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    return out


def run_centralized(cfg, data: TheftData, out_prefix: str | None = None) -> dict:
    """Same model trained on the pooled training windows (upper reference that ignores
    privacy). Early stopping on validation loss."""
    seed_everything(cfg.seed)
    dev = data.device
    gen = torch.Generator(device=dev); gen.manual_seed(cfg.seed)
    model = LSTMDetector(data.n_features).to(dev)
    tr = data.sets["train"]
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    lossf = nn.BCEWithLogitsLoss()
    yv = data.sets["val"].y.cpu().numpy()
    best, best_w, bad, hist = float("inf"), get_vector(model), 0, []
    t0 = time.perf_counter()
    for ep in range(1, cfg.central_epochs + 1):
        model.train()
        perm = torch.randperm(len(tr), generator=gen, device=dev)
        tot = 0.0
        for i in range(0, len(tr), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            loss = lossf(model(data.gather(tr.s[b], tr.t[b])), tr.y[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        pv = M.predict(model, data, data.sets["val"])
        q = M.quick_metrics(yv, pv)
        hist.append({"epoch": ep, "train_loss": tot / len(tr), **{f"val_{k}": v for k, v in q.items()}})
        _log(f"epoch {ep}: train_loss={tot / len(tr):.4f} val_f1={q['f1']:.4f} val_loss={q['log_loss']:.4f}")
        if q["log_loss"] < best - 1e-4:
            best, best_w, bad = q["log_loss"], get_vector(model), 0
        else:
            bad += 1
            if bad >= cfg.central_patience:
                break
    train_time = time.perf_counter() - t0
    final = final_evaluation(cfg, model, data, best_w, out_prefix)
    return {"history": hist, "final": final,
            "communication": {"params": num_params(model),
                              "raw_training_data_bytes": int((data.roles == 1).sum()) * data.raw_bytes_per_hour},
            "timing": {"train_s": train_time, "epochs_run": len(hist)}}


def run(cfg) -> dict:
    dev = cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu"
    data = TheftData(cfg, dev)
    os.makedirs(os.path.join(cfg.out_dir, cfg.exp), exist_ok=True)
    prefix = os.path.join(cfg.out_dir, cfg.exp, cfg.run_name)
    t0 = time.time()
    if cfg.algo == "centralized":
        res = run_centralized(cfg, data, prefix)
    else:
        res = run_federated(cfg, data, prefix)
    res["config"] = cfg.to_dict()
    res["data"] = data.summary()
    res["env"] = env_info()
    res["wall_time_s"] = time.time() - t0
    return res
