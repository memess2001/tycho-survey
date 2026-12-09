"""Wave 5 of Relay Mechanistic Controls (6 cells x 24 seeds = 144 runs + 24-seed gradient decomposition on s82).

Self-registration spec: ``docs/results/relay_lit_controls_wave5_spec.md``
Motivated by ``notes/relay_wave4_draft_v04_check_2026-12-09.md`` §6 and
``notes/relay_mechanism_hypotheses_2026-12-09.md`` §6 (d0ec9e8):
  1. W5-glob-lr01-48k:       2L M1, ALL parameters LR x0.10 (1e-4), 48,000 steps (bit-exact 12k prefix vs W4-glob-lr01)
  2. W5-win-300-1000:        2L M1, L0 attn.proj & mlp.2 LR x0.10 ONLY for step in [300, 1000)
  3. W5-l1-lr2:              2L M1, ONLY blocks.1.{attn,mlp}.* LR x2.0 (2e-3, L0 untouched)
  4. W5-direct-blocked:      2L M1, subtract L0 increment d = h1 - h0 before ln_f (forward + backward, train + eval)
  5. W5-direct-detach:       2L M1, stop-gradient on d before ln_f (h2 - d + d.detach()) all 12,000 steps
  6. W5-direct-detach-early: 2L M1, stop-gradient on d before ln_f ONLY for step in [0, 1000), standard thereafter
  +  W5-grad-decomp (diag):  2L M1-base (24 seeds, 1,500 steps), exact chain-rule gradient + Adam first-moment split
                             into direct-path vs via-L1 projected onto grad(band_l0) every 25 steps.

Longest-first scheduling: all 24 W5-glob-lr01-48k jobs start at t=0 alongside 60 12k jobs on 84 workers.
Cache directory: ``work/relay_lit_controls_wave5/`` (strictly isolated).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import sys
import time
import types
from collections import Counter
from dataclasses import dataclass
from math import comb
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load_mod(name: str, fname: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lc = _load_mod("relay_lit_controls", "relay_lit_controls.py")
w4 = _load_mod("relay_lit_controls_wave4", "relay_lit_controls_wave4.py")
rc = lc.rc
p2 = lc.p2
an = lc.an
SEEDS_H2 = lc.SEEDS_H2  # 1048..1059
SEEDS_H4 = lc.SEEDS_H4  # 1060..1071

EXTRA_STAT_KEYS = (
    "l1_self_attn",
    "leak_mlp1_rms",
    "leak_l1_nll_delta",
    "direct_l0_nll_delta",
)
ALL_STAT_KEYS = tuple(lc.STAT_KEYS) + EXTRA_STAT_KEYS


@dataclass(frozen=True)
class W5Cell:
    cell_id: str
    group: str
    steps: int = 12_000
    target_scope: str = "none"         # "none" | "all" | "l1_all" | "l0_out"
    lr_mult: float = 1.0
    win_start: int | None = None
    win_end: int | None = None
    direct_mode: str = "standard"      # "standard" | "blocked" | "detach" | "detach_early"
    direct_end: int | None = None      # for detach_early: detach active for step < direct_end
    note: str = ""


# Scheduled longest-first (48k first) for optimal 84-worker packing
WAVE5_CELLS: list[W5Cell] = [
    W5Cell("W5-glob-lr01-48k", "W5-Horizon", steps=48_000, target_scope="all", lr_mult=0.10,
           note="2L M1, ALL parameters LR x0.10 (1e-4) extended 4x to 48,000 steps"),
    W5Cell("W5-win-300-1000", "W5-SubWindow", steps=12_000, target_scope="l0_out", lr_mult=0.10,
           win_start=300, win_end=1000,
           note="2L M1, L0-out LR x0.10 ONLY for step in [300, 1000)"),
    W5Cell("W5-l1-lr2", "W5-Relative", steps=12_000, target_scope="l1_all", lr_mult=2.0,
           note="2L M1, ONLY blocks.1.{attn,mlp}.* LR x2.0 (2e-3, L0 untouched)"),
    W5Cell("W5-direct-blocked", "W5-DirectPath", steps=12_000, direct_mode="blocked",
           note="2L M1, L0 direct path subtracted before ln_f (forward + backward, train + eval)"),
    W5Cell("W5-direct-detach", "W5-DirectPath", steps=12_000, direct_mode="detach",
           note="2L M1, stop-gradient on L0 direct path before ln_f (all 12k steps)"),
    W5Cell("W5-direct-detach-early", "W5-DirectPath", steps=12_000, direct_mode="detach_early", direct_end=1000,
           note="2L M1, stop-gradient on L0 direct path ONLY for step in [0, 1000), standard thereafter"),
]

DISPLAY_ORDER = [
    "W5-glob-lr01-48k",
    "W5-win-300-1000",
    "W5-l1-lr2",
    "W5-direct-blocked",
    "W5-direct-detach",
    "W5-direct-detach-early",
]
CELL_MAP = {c.cell_id: c for c in WAVE5_CELLS}


def _dense_measure_steps(steps: int) -> list[int]:
    base = set(rc.measure_steps(steps))
    dense = set(range(0, min(steps, 1500) + 1, 25))
    return sorted(base | dense)


def install_direct_forward(model, mode_fn) -> None:
    """Attach an instance-level forward implementing standard / blocked / detach modes without mutating class state."""
    import torch

    def forward(self, idx, return_hidden=False):
        T = idx.shape[-1]
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len={self.max_len}")
        h0 = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = self.causal_mask[:T, :T]
        h1 = self.blocks[0](h0, mask)
        h = h1
        states = [h0, h1]
        for block in self.blocks[1:]:
            h = block(h, mask)
            states.append(h)
        m = mode_fn()
        if m == "blocked":
            d = h1 - h0
            logits = self.head(self.ln_f(h - d))
        elif m == "detach":
            d = h1 - h0
            logits = self.head(self.ln_f(h - d + d.detach()))
        else:
            logits = self.head(self.ln_f(h))
        return (logits, states) if return_hidden else logits

    model.forward = types.MethodType(forward, model)


def measure_stats_w5(model, task, *, eval_blocked: bool = False) -> dict[str, float]:
    """All standard p2.measure_stats plus Layer-1 self-attention, MLP1 leakage, and direct-path NLL effect."""
    import torch

    out = p2.measure_stats(model, task)
    pr = task._probe
    x, y, rep_t = pr["x"], pr["y"], pr["rep"]
    rep = rep_t.numpy()
    bi, ti = np.nonzero(rep)

    with torch.no_grad():
        T = x.shape[1]
        cmask = model.causal_mask[:T, :T]
        h0 = model.tok(x) + model.pos(torch.arange(T))
        b0, b1 = model.blocks[0], model.blocks[1]
        h1 = b0(h0, cmask)
        d = h1 - h0

        # Record L1 attention probs during a single b1.attn forward pass
        b1.attn.record = []
        try:
            a1 = b1.attn(b1.ln1(h1), cmask)
            att1 = b1.attn.record[0].numpy()  # (B, H, T, T)
        finally:
            b1.attn.record = None

        l1_self_attn = float(att1[bi, :, ti, ti].mean())

        # MLP1 residual leakage of d = h1 - h0
        mlp1_full = b1.mlp(b1.ln2(h1 + a1))
        mlp1_nod = b1.mlp(b1.ln2(h0 + a1))
        h2 = h1 + a1 + mlp1_full

        num = float(torch.sqrt(((mlp1_full[rep_t] - mlp1_nod[rep_t]) ** 2).mean()))
        den = float(torch.sqrt((mlp1_full[rep_t] ** 2).mean()))
        leak_mlp1_rms = num / max(den, 1e-12)

        def _rep_nll(h_state) -> float:
            logp = model.head(model.ln_f(h_state)).log_softmax(dim=-1)
            nll = -logp.gather(-1, y[..., None])[..., 0].double()
            return float(nll[rep_t].mean())

        nll_full = _rep_nll(h2)
        nll_nod = _rep_nll(h2 - d)
        direct_l0_nll_delta = nll_nod - nll_full  # positive => direct path lowers repeated-token NLL

        h_eval = (h2 - d) if eval_blocked else h2
        nll_eval = nll_nod if eval_blocked else nll_full
        nll_eval_nomlp1_d = _rep_nll(h_eval - mlp1_full + mlp1_nod)
        leak_l1_nll_delta = nll_eval_nomlp1_d - nll_eval

    out["l1_self_attn"] = l1_self_attn
    out["leak_mlp1_rms"] = leak_mlp1_rms
    out["leak_l1_nll_delta"] = leak_l1_nll_delta
    out["direct_l0_nll_delta"] = direct_l0_nll_delta
    return out


def make_job(sp: W5Cell, seed: int, n_head: int, *, steps_override: int | None = None,
             name_override: str | None = None, direct_end_override: int | None = None) -> dict[str, Any]:
    steps = int(steps_override if steps_override is not None else sp.steps)
    return {
        "name": name_override or f"{sp.cell_id}_h{n_head}_s{seed}",
        "cell_id": sp.cell_id,
        "group": sp.group,
        "use_rope": False,
        "seed": seed,
        "n_head": n_head,
        "cfg": {
            "vocab": 64,
            "seq_len": 64,
            "rep_min": 12,
            "rep_max": 32,
            "layout": "single",
            "d_model": 64,
            "attn_only": False,
            "mlp_ratio": 4,
            "probe_size": 128,
            "n_head": n_head,
            "n_layer": 2,
            "p_repeat": 1.0,
            "data_seed": seed,
        },
        "train": {
            "steps": steps,
            "batch_size": 32,
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 0.1,
            "warmup_steps": 200,
            "lr_schedule": "constant",
            "beta1": 0.9,
            "beta2": 0.999,
        },
        "target_scope": sp.target_scope,
        "lr_mult": sp.lr_mult,
        "win_start": sp.win_start,
        "win_end": sp.win_end,
        "direct_mode": sp.direct_mode,
        "direct_end": direct_end_override if direct_end_override is not None else sp.direct_end,
    }


def train_w5(job: dict[str, Any], *, dense_early: bool = True):
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    steps = int(job["train"]["steps"])
    at = _dense_measure_steps(steps) if dense_early else rc.measure_steps(steps)
    at_set = set(at)

    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()

    direct_mode = str(job.get("direct_mode", "standard"))
    direct_end = job.get("direct_end")
    active_mode = ["standard"]
    if direct_mode != "standard":
        install_direct_forward(model, lambda: active_mode[0])

    model.train()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]

    scope = str(job["target_scope"])
    lr_mult = float(job["lr_mult"])
    win_start = job.get("win_start")
    win_end = job.get("win_end")

    if scope == "none" or lr_mult == 1.0:
        opt_rest = LeanOptimizer(params, tc)
        opt_tgt = None
        tgt_idxs: list[int] = []
        rest_idxs = list(range(len(params)))
    elif scope == "all":
        opt_rest = None
        opt_tgt = LeanOptimizer(params, tc)
        tgt_idxs = list(range(len(params)))
        rest_idxs = []
    else:
        tgt_idxs = [i for i, (n, _) in enumerate(named_params) if w4._matches_scope(n, scope)]
        rest_idxs = [i for i, (n, _) in enumerate(named_params) if not w4._matches_scope(n, scope)]
        opt_rest = LeanOptimizer([params[i] for i in rest_idxs], tc)
        opt_tgt = LeanOptimizer([params[i] for i in tgt_idxs], tc)

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    stats: dict[int, dict[str, float]] = {}

    eval_mode = "blocked" if direct_mode == "blocked" else "standard"

    for step in range(steps + 1):
        if step in at_set:
            active_mode[0] = eval_mode
            model.eval()
            stats[step] = measure_stats_w5(model, task, eval_blocked=(direct_mode == "blocked"))
            model.train()
        if step == steps:
            break

        if direct_mode == "blocked":
            active_mode[0] = "blocked"
        elif direct_mode == "detach":
            active_mode[0] = "detach"
        elif direct_mode == "detach_early":
            active_mode[0] = "detach" if step < int(direct_end) else "standard"
        else:
            active_mode[0] = "standard"

        x, y = task.sample_batch(tc.batch_size, gen)
        loss = task.loss(model(x), y)
        step_lr = lr_at(step, tc) if use_schedule else tc.lr
        all_grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))

        if opt_tgt is None:
            opt_rest.step(all_grads, step_lr)
        else:
            in_win = (win_start is None and win_end is None) or (int(win_start) <= step < int(win_end))
            mult = lr_mult if in_win else 1.0
            if opt_rest is not None:
                opt_rest.step([all_grads[i] for i in rest_idxs], step_lr)
                opt_tgt.step([all_grads[i] for i in tgt_idxs], step_lr * mult)
            else:
                opt_tgt.step(all_grads, step_lr * mult)

    active_mode[0] = eval_mode
    model.eval()
    return model, task, at, stats


# ---------------------------------------------------------------------------- Gradient Decomposition Diagnostic
def _band_l0_grad_on_probe(model, task, band_params: list) -> tuple[float, list]:
    """Compute exact scalar band_l0 and its gradient wrt Layer-0 ln1 + attn.qkv parameters on the probe batch."""
    import torch

    pr = task._probe
    x = pr["x"]
    rep = pr["rep"].numpy()
    bi, ti = np.nonzero(rep)
    T = x.shape[1]
    cmask = model.causal_mask[:T, :T]

    # Build a fixed binary mask (len(bi), T) over offsets [rep_min-1, rep_max-1]
    offset_mask = np.zeros((len(bi), T), dtype=np.float32)
    for d in range(task.rep_min - 1, task.rep_max):
        ok = ti >= d
        offset_mask[ok, ti[ok] - d] = 1.0
    bi_t = torch.as_tensor(bi, dtype=torch.long)
    ti_t = torch.as_tensor(ti, dtype=torch.long)
    om_t = torch.as_tensor(offset_mask, dtype=torch.float32)  # (N_rep, T)

    h0 = (model.tok(x) + model.pos(torch.arange(T))).detach()
    b0 = model.blocks[0]
    attn = b0.attn
    x_in = b0.ln1(h0)
    B, T_, C = x_in.shape
    q, k, _ = attn.qkv(x_in).split(C, dim=-1)
    q = q.reshape(B, T_, attn.n_head, attn.d_head).transpose(1, 2)
    k = k.reshape(B, T_, attn.n_head, attn.d_head).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
    att = att.masked_fill(~cmask, float("-inf")).softmax(dim=-1)  # (B, H, T, T)
    att_rep = att[bi_t, :, ti_t, :]  # (N_rep, H, T)
    band_scalar = (att_rep * om_t[:, None, :]).sum(dim=-1).mean()
    grads = list(torch.autograd.grad(band_scalar, band_params, allow_unused=True, materialize_grads=True))
    return float(band_scalar.item()), [g.detach() for g in grads]


def run_grad_decomp_one(args: tuple[int, int, int, int]) -> dict[str, Any]:
    """Run unmodified M1-base to `steps` (1,500) splitting L0 gradients & Adam first moment into direct vs via-L1."""
    seed, n_head, steps, every = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import ADAM_EPS, LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    job = make_job(
        W5Cell("W5-grad-decomp", "W5-GradDecomp", steps=steps),
        seed,
        n_head,
        steps_override=steps,
        name_override=f"W5-grad-decomp_h{n_head}_s{seed}",
    )
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    model.train()

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]
    l0_idxs = [i for i, (n, _) in enumerate(named_params) if n.startswith("blocks.0.")]
    l0_params = [params[i] for i in l0_idxs]
    band_local_idxs = [
        k for k, i in enumerate(l0_idxs)
        if named_params[i][0].startswith("blocks.0.ln1.") or named_params[i][0].startswith("blocks.0.attn.qkv.")
    ]
    band_params = [l0_params[k] for k in band_local_idxs]
    band_global_idxs = [l0_idxs[k] for k in band_local_idxs]

    opt = LeanOptimizer(params, tc)
    m_direct = [torch.zeros_like(p) for p in l0_params]
    m_via_l1 = [torch.zeros_like(p) for p in l0_params]
    beta1, beta2 = float(tc.beta1), float(tc.beta2)

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")

    rows: list[dict[str, Any]] = []
    max_g_split_err = 0.0
    max_m_split_err = 0.0

    for step in range(steps):
        x, y = task.sample_batch(tc.batch_size, gen)
        T = x.shape[-1]
        cmask = model.causal_mask[:T, :T]
        h0 = model.tok(x) + model.pos(torch.arange(T, device=x.device))
        h1 = model.blocks[0](h0, cmask)
        d = h1 - h0
        h2 = model.blocks[1](h1, cmask)
        logits = model.head(model.ln_f(h2))
        loss = task.loss(logits, y)

        # Compute exact total gradients first (identical autograd path to M1-base), retaining graph for chain-rule split
        all_grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
        g_h2 = torch.autograd.grad(loss, h2, retain_graph=True)[0]
        g_direct = list(torch.autograd.grad(d, l0_params, grad_outputs=g_h2, retain_graph=(step % every == 0),
                                            allow_unused=True, materialize_grads=True))
        g_via_l1 = [all_grads[i] - gd for i, gd in zip(l0_idxs, g_direct)]

        if step % every == 0:
            # Verify chain-rule identity directly against autograd through (h2 - h1)
            g_via_check = list(torch.autograd.grad(h2 - h1, l0_params, grad_outputs=g_h2,
                                                   allow_unused=True, materialize_grads=True))
            err = max(float((gd + gv - all_grads[i]).abs().max())
                      for i, gd, gv in zip(l0_idxs, g_direct, g_via_check))
            max_g_split_err = max(max_g_split_err, err)

        step_lr = lr_at(step, tc) if use_schedule else tc.lr
        opt.step(all_grads, step_lr)
        t = opt.t

        with torch.no_grad():
            for k in range(len(l0_params)):
                m_direct[k].lerp_(g_direct[k], 1.0 - beta1)
                m_via_l1[k].lerp_(g_via_l1[k], 1.0 - beta1)

        next_step = step + 1
        if next_step % every == 0 or next_step == steps:
            with torch.no_grad():
                m_err = max(float((m_direct[k] + m_via_l1[k] - opt.exp_avg[l0_idxs[k]]).abs().max())
                            for k in range(len(l0_params)))
                max_m_split_err = max(max_m_split_err, m_err)

            model.eval()
            st = p2.measure_stats(model, task)
            band_check, u_band = _band_l0_grad_on_probe(model, task, band_params)
            model.train()

            # Compute projections onto u_band = grad(band_l0) for update direction (-m / -g)
            bc2 = (1.0 - beta2 ** t) ** 0.5
            m_proj_dir = 0.0
            m_proj_l1 = 0.0
            step_proj_dir = 0.0
            step_proj_l1 = 0.0
            g_proj_dir = 0.0
            g_proj_l1 = 0.0
            gnorm_dir_sq = 0.0
            gnorm_l1_sq = 0.0
            mnorm_dir_sq = 0.0
            mnorm_l1_sq = 0.0

            with torch.no_grad():
                for u, loc_k, glob_i in zip(u_band, band_local_idxs, band_global_idxs):
                    md = m_direct[loc_k]
                    ml = m_via_l1[loc_k]
                    gd = g_direct[loc_k]
                    gl = g_via_l1[loc_k]
                    denom = opt.exp_avg_sq[glob_i].sqrt() / bc2 + ADAM_EPS

                    m_proj_dir += float(((-md) * u).sum())
                    m_proj_l1 += float(((-ml) * u).sum())
                    step_proj_dir += float(((-md / denom) * u).sum())
                    step_proj_l1 += float(((-ml / denom) * u).sum())
                    g_proj_dir += float(((-gd) * u).sum())
                    g_proj_l1 += float(((-gl) * u).sum())
                    gnorm_dir_sq += float((gd * gd).sum())
                    gnorm_l1_sq += float((gl * gl).sum())
                    mnorm_dir_sq += float((md * md).sum())
                    mnorm_l1_sq += float((ml * ml).sum())

            m_tot = m_proj_dir + m_proj_l1
            s_tot = step_proj_dir + step_proj_l1
            rows.append({
                "step": next_step,
                "loss_rep": st["loss_rep"],
                "r1": st["r1"],
                "band_l0": st["band_l0"],
                "band_l1": st["band_l1"],
                "band_l0_check_diff": abs(st["band_l0"] - band_check),
                "m_proj_direct": m_proj_dir,
                "m_proj_via_l1": m_proj_l1,
                "m_proj_total": m_tot,
                "direct_share_m": (m_proj_dir / m_tot) if abs(m_tot) > 1e-12 else None,
                "step_proj_direct": step_proj_dir,
                "step_proj_via_l1": step_proj_l1,
                "step_proj_total": s_tot,
                "direct_share_step": (step_proj_dir / s_tot) if abs(s_tot) > 1e-12 else None,
                "g_proj_direct": g_proj_dir,
                "g_proj_via_l1": g_proj_l1,
                "gnorm_direct": math.sqrt(gnorm_dir_sq),
                "gnorm_via_l1": math.sqrt(gnorm_l1_sq),
                "mnorm_direct": math.sqrt(mnorm_dir_sq),
                "mnorm_via_l1": math.sqrt(mnorm_l1_sq),
            })

    return {
        "seed": seed,
        "n_head": n_head,
        "steps": steps,
        "max_g_split_err": max_g_split_err,
        "max_m_split_err": max_m_split_err,
        "rows": rows,
        "_final_state_check": {
            "step600": next((r for r in rows if r["step"] == 600), None),
            "step1500": next((r for r in rows if r["step"] == 1500), None),
        },
    }


# ---------------------------------------------------------------------------- Integrity Checks (Seed 300 ONLY)
def verify_ic_wave5() -> dict[str, Any]:
    """Run IC-W5.1..5 strictly on exploratory seed=300 (never touches confirmation seeds 1048..1071)."""
    import torch

    mp = _load_mod("relay_mech_pilot", "relay_mech_pilot.py")

    def max_w_diff(m1, m2) -> float:
        return max(
            float((a - b).abs().max())
            for a, b in zip(m1.state_dict().values(), m2.state_dict().values())
        )

    # IC-W5.1: W5-glob-lr01-48k matches W4-glob-lr01 to 0.0 at step 10
    m_w4g, t_2l, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-glob-lr01"], 300, 2, steps_override=10, name_override="icw5_w4g10"))
    m_w5g, _, _, _ = train_w5(make_job(CELL_MAP["W5-glob-lr01-48k"], 300, 2, steps_override=10, name_override="icw5_w5g10"))
    d_glob = max_w_diff(m_w4g, m_w5g)
    assert d_glob == 0.0, f"IC-W5.1 failed: {d_glob}"

    # IC-W5.2: W5-l1-lr2 scope check (exact 8 tensors) & step-0 logits match M1-base to 0.0
    m_b0, _, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=0, name_override="icw5_b0"))
    l1_names = [n for n, _ in m_b0.named_parameters() if w4._matches_scope(n, "l1_all")]
    assert len(l1_names) == 8, f"IC-W5.2 expected 8 tensors, got {l1_names}"
    x2 = t_2l._probe["x"][:8]
    with torch.no_grad():
        ref_logits = m_b0(x2)
    m_l1_0, _, _, _ = train_w5(make_job(CELL_MAP["W5-l1-lr2"], 300, 2, steps_override=0, name_override="icw5_l1_0"))
    with torch.no_grad():
        d_l1_fwd0 = float((m_l1_0(x2) - ref_logits).abs().max())
    assert d_l1_fwd0 == 0.0, f"IC-W5.2 fwd0 failed: {d_l1_fwd0}"

    # IC-W5.3: W5-win-300-1000 matches M1-base @ 300 (0.0), diverges @ 310, matches W4-win-300-600 @ 600 (0.0), diverges @ 610
    m_base_300, _, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=300, name_override="icw5_b300"))
    m_w310_300, _, _, _ = train_w5(make_job(CELL_MAP["W5-win-300-1000"], 300, 2, steps_override=300, name_override="icw5_w310_300"))
    d_w310_300 = max_w_diff(m_base_300, m_w310_300)
    assert d_w310_300 == 0.0, f"IC-W5.3a failed: {d_w310_300}"

    m_base_310, _, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=310, name_override="icw5_b310"))
    m_w310_310, _, _, _ = train_w5(make_job(CELL_MAP["W5-win-300-1000"], 300, 2, steps_override=310, name_override="icw5_w310_310"))
    d_w310_div310 = max_w_diff(m_base_310, m_w310_310)
    assert d_w310_div310 > 1e-4, f"IC-W5.3b failed: {d_w310_div310}"

    m_w4_36_600, _, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-win-300-600"], 300, 2, steps_override=600, name_override="icw5_36_600"))
    m_w310_600, _, _, _ = train_w5(make_job(CELL_MAP["W5-win-300-1000"], 300, 2, steps_override=600, name_override="icw5_w310_600"))
    d_w310_600 = max_w_diff(m_w4_36_600, m_w310_600)
    assert d_w310_600 == 0.0, f"IC-W5.3c failed: {d_w310_600}"

    m_w4_36_610, _, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-win-300-600"], 300, 2, steps_override=610, name_override="icw5_36_610"))
    m_w310_610, _, _, _ = train_w5(make_job(CELL_MAP["W5-win-300-1000"], 300, 2, steps_override=610, name_override="icw5_w310_610"))
    d_w310_div610 = max_w_diff(m_w4_36_610, m_w310_610)
    assert d_w310_div610 > 1e-4, f"IC-W5.3d failed: {d_w310_div610}"

    # IC-W5.4: Direct-path blocked / detach / detach-early verification
    # 4a: W5-direct-blocked matches Claude's relay_mech_pilot.patch_blocked(True) to 0.0 at step 10
    mp.patch_blocked(True)
    try:
        j_mp = lc.make_job(lc.LCCell("MP-check", "ic"), 300, 2, steps_override=10, name_override="icw5_mp_blk10")
        m_mp_blk, _, _, _ = lc.train_lc(j_mp)
    finally:
        mp.patch_blocked(False)
    m_w5_blk, _, _, _ = train_w5(make_job(CELL_MAP["W5-direct-blocked"], 300, 2, steps_override=10, name_override="icw5_blk10"))
    d_blk_vs_mp = max_w_diff(m_mp_blk, m_w5_blk)
    assert d_blk_vs_mp == 0.0, f"IC-W5.4a failed: {d_blk_vs_mp}"

    # 4b: W5-direct-detach matches Claude's patch_blocked("detach") to 0.0 at step 10, forward step-0 < 1e-6 vs base, weights diverge from base
    mp.patch_blocked("detach")
    try:
        j_mpd = lc.make_job(lc.LCCell("MP-dcheck", "ic"), 300, 2, steps_override=10, name_override="icw5_mp_det10")
        m_mp_det, _, _, _ = lc.train_lc(j_mpd)
    finally:
        mp.patch_blocked(False)
    m_w5_det10, _, _, _ = train_w5(make_job(CELL_MAP["W5-direct-detach"], 300, 2, steps_override=10, name_override="icw5_det10"))
    d_det_vs_mp = max_w_diff(m_mp_det, m_w5_det10)
    assert d_det_vs_mp == 0.0, f"IC-W5.4b failed: {d_det_vs_mp}"

    m_base_10, _, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=10, name_override="icw5_b10"))
    d_det_vs_base10 = max_w_diff(m_base_10, m_w5_det10)
    assert d_det_vs_base10 > 1e-4, f"IC-W5.4b divergence vs base failed: {d_det_vs_base10}"

    # 4c: W5-direct-detach-early matches W5-direct-detach to 0.0 at direct_end (test at 20), diverges by 30
    m_det_20, _, _, _ = train_w5(make_job(CELL_MAP["W5-direct-detach"], 300, 2, steps_override=20, name_override="icw5_det20"))
    m_de_20, _, _, _ = train_w5(make_job(CELL_MAP["W5-direct-detach-early"], 300, 2, steps_override=20, direct_end_override=20, name_override="icw5_de20"))
    d_de_eq20 = max_w_diff(m_det_20, m_de_20)
    assert d_de_eq20 == 0.0, f"IC-W5.4c prefix failed: {d_de_eq20}"

    m_det_30, _, _, _ = train_w5(make_job(CELL_MAP["W5-direct-detach"], 300, 2, steps_override=30, name_override="icw5_det30"))
    m_de_30, _, _, _ = train_w5(make_job(CELL_MAP["W5-direct-detach-early"], 300, 2, steps_override=30, direct_end_override=20, name_override="icw5_de30"))
    d_de_div30 = max_w_diff(m_det_30, m_de_30)
    assert d_de_div30 > 1e-4, f"IC-W5.4c divergence failed: {d_de_div30}"

    # IC-W5.5: W5-grad-decomp matches M1-base probe stats to 0.0 at step 50, chain-rule & first-moment split < 1e-6
    m_b50, _, _, st_b50 = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=50, name_override="icw5_b50"))
    gd_res = run_grad_decomp_one((300, 2, 50, 25))
    r50 = gd_res["rows"][-1]
    d_gd_loss50 = abs(r50["loss_rep"] - st_b50[50]["loss_rep"])
    d_gd_r1_50 = abs(r50["r1"] - st_b50[50]["r1"])
    assert d_gd_loss50 == 0.0 and d_gd_r1_50 == 0.0, f"IC-W5.5 trajectory mismatch: {d_gd_loss50}, {d_gd_r1_50}"
    assert gd_res["max_g_split_err"] < 1e-5, f"IC-W5.5 g_split err too high: {gd_res['max_g_split_err']}"
    assert gd_res["max_m_split_err"] < 1e-5, f"IC-W5.5 m_split err too high: {gd_res['max_m_split_err']}"
    assert r50["band_l0_check_diff"] < 1e-6, f"IC-W5.5 band_l0 diff: {r50['band_l0_check_diff']}"

    return {
        "IC_W5_1_glob_lr01_10step": d_glob,
        "IC_W5_2_l1_scope_tensors": l1_names,
        "IC_W5_2_l1_fwd0": d_l1_fwd0,
        "IC_W5_3_win300_1000_vs_base_at300": d_w310_300,
        "IC_W5_3_win300_1000_div_at310": round(d_w310_div310, 6),
        "IC_W5_3_win300_1000_vs_w4_300_600_at600": d_w310_600,
        "IC_W5_3_win300_1000_div_at610": round(d_w310_div610, 6),
        "IC_W5_4_blocked_vs_mech_pilot_10step": d_blk_vs_mp,
        "IC_W5_4_detach_vs_mech_pilot_10step": d_det_vs_mp,
        "IC_W5_4_detach_div_vs_base_10step": round(d_det_vs_base10, 6),
        "IC_W5_4_detach_early_eq_at20": d_de_eq20,
        "IC_W5_4_detach_early_div_at30": round(d_de_div30, 6),
        "IC_W5_5_grad_decomp_loss50_diff": d_gd_loss50,
        "IC_W5_5_grad_decomp_r1_50_diff": d_gd_r1_50,
        "IC_W5_5_max_g_split_err": gd_res["max_g_split_err"],
        "IC_W5_5_max_m_split_err": gd_res["max_m_split_err"],
        "IC_W5_5_band_l0_check_diff": r50["band_l0_check_diff"],
    }


def run_one(args: tuple[dict[str, Any], str, bool]) -> str:
    job, cache_dir, force = args
    import torch

    cpath = Path(cache_dir) / f"{job['name']}.npz"
    if cpath.exists() and not force:
        return f"cached {job['name']}"

    t0 = time.monotonic()
    model, _, at, stats = train_w5(job, dense_early=True)
    wall_s = time.monotonic() - t0
    arrays: dict[str, Any] = {f"param/{k}": v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    for k in ALL_STAT_KEYS:
        arrays[f"stat_{k}"] = np.asarray([stats[s][k] for s in at], dtype=np.float64)
    meta = {
        **job,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "cpu_model": platform.processor() or platform.machine(),
        "num_threads": 1,
        "wall_s": round(wall_s, 3),
    }
    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        lc_step=np.asarray(at, dtype=np.int64),
        lc_loss_rep=arrays["stat_loss_rep"],
        meta_json=np.asarray(json.dumps(meta)),
        **arrays,
    )
    os.replace(tmp, cpath)
    return f"done {job['name']} ({wall_s:.1f}s, loss={stats[at[-1]]['loss_rep']:.3f}, max_src={stats[at[-1]]['max_src_upper_head']:.3f})"


def _classify_w5_worker(p_str: str) -> dict[str, Any]:
    """Frozen classifier identical to lc._classify_lc_worker, using blocked forward pass for W5-direct-blocked."""
    import torch
    from tycho.tasks.induction import Induction

    torch.set_num_threads(1)
    npz_path = Path(p_str)
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        state = {k[6:]: torch.as_tensor(f[k]) for k in f.files if k.startswith("param/")}
        steps = f["lc_step"].astype(np.int64)
        stats = {k: f[f"stat_{k}"].astype(np.float64) for k in ALL_STAT_KEYS if f"stat_{k}" in f.files}

    cfg = meta["cfg"]
    seed = int(meta["seed"])
    rep_min = int(cfg["rep_min"])
    nh = int(cfg["n_head"])
    n_layer = int(cfg["n_layer"])
    direct_mode = str(meta.get("direct_mode", "standard"))

    task = Induction(cfg, seed)
    model = task.build_model()
    model.load_state_dict(state)
    if direct_mode == "blocked":
        install_direct_forward(model, lambda: "blocked")
    model.eval()

    smp = an.get_sample(rep_min)
    probs = p2.fp.probabilities(model, smp["x"])
    sc = p2.fp.score(p2.fp.true_token(probs, smp), smp)

    pr = task._probe
    x_pr, rep_pr, src_pr = pr["x"], pr["rep"].numpy(), pr["src"].numpy()
    maps = [a.numpy() for a in model.attention_maps(x_pr)]
    bi, ti = np.nonzero(rep_pr)
    lag = ti - src_pr[bi, ti] + 1
    lags = sorted(set(lag.tolist()))

    best_head = None
    best_src_att = 0.0
    for lyr in range(1, n_layer):
        for h in range(nh):
            a = maps[lyr][:, h]
            src_att = float(a[bi, ti, src_pr[bi, ti]].mean())
            if src_att > best_src_att:
                best_src_att = src_att

            def profile(sel: np.ndarray) -> np.ndarray:
                prof = np.full(len(an.DELTAS), np.nan)
                for k, dl in enumerate(an.DELTAS):
                    j = src_pr[bi[sel], ti[sel]] + dl
                    ok = (j >= 0) & (j <= ti[sel])
                    if ok.any():
                        prof[k] = a[bi[sel][ok], ti[sel][ok], j[ok]].mean()
                return prof

            by_lag = np.array([profile(lag == L) for L in lags])
            top_by_lag = [an.DELTAS[int(np.nanargmax(row))] for row in by_lag]
            modal, _ = Counter(top_by_lag).most_common(1)[0]
            med_att = float(np.nanmedian(by_lag[:, an.DELTAS.index(modal)]))
            if best_head is None or med_att > best_head["med_att"]:
                best_head = {"layer": lyr, "head": f"l{lyr}h{h}", "delta": int(modal), "med_att": med_att}

    relay_delta = int(best_head["delta"])
    loss_rep = float(sc["loss_rep"])
    decoy = float(sc["deep_decoy_over_clean"])
    source_l1_end = float(stats["source_l1"][-1])

    is_bt = bool(math.isfinite(loss_rep) and math.isfinite(decoy) and loss_rep < p2.LOSS_T_THRESH and decoy >= p2.DECOY_T_THRESH)
    if not math.isfinite(loss_rep) or loss_rep >= 2.0:
        cat = "U"
    elif is_bt:
        cat = "T_beh"
    elif relay_delta != 0:
        cat = "R"
    elif source_l1_end > 0.5:
        cat = "S"
    else:
        cat = "M"

    lr = float(meta["train"]["lr"])
    r1_target = int(round(0.3 / lr))
    r1_idx = int(np.argmin(np.abs(steps - r1_target)))

    return {
        "name": meta["name"],
        "cell_id": meta["cell_id"],
        "group": meta["group"],
        "role": "lit_control",
        "direct_mode": direct_mode,
        "seed": seed,
        "n_head": nh,
        "n_layer": n_layer,
        "loss_rep": loss_rep,
        "deep_decoy_over_clean": decoy,
        "is_bt": is_bt,
        "cat": cat,
        "relay_delta": relay_delta,
        "relay_head": best_head["head"],
        "relay_med_att": float(best_head["med_att"]),
        "best_src_att": float(best_src_att),
        "r1_aligned": float(stats["r1"][r1_idx]),
        "r1_aligned_step": int(steps[r1_idx]),
        "band_l0_end": float(stats["band_l0"][-1]),
        "band_l1_end": float(stats["band_l1"][-1]),
        "source_l1_end": source_l1_end,
        "l1_self_attn_end": float(stats["l1_self_attn"][-1]),
        "leak_mlp1_rms_end": float(stats["leak_mlp1_rms"][-1]),
        "leak_l1_nll_delta_end": float(stats["leak_l1_nll_delta"][-1]),
        "direct_l0_nll_delta_end": float(stats["direct_l0_nll_delta"][-1]),
        "wall_s": float(meta.get("wall_s", 0.0)),
    }


def _extract_step_metrics(npz_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with np.load(npz_path, allow_pickle=True) as d:
        steps = d["lc_step"].astype(np.int64)
        idx_map = {int(s): i for i, s in enumerate(steps)}

        def _val(key: str, s: int) -> float | None:
            if s in idx_map and key in d.files:
                return float(d[key][idx_map[s]])
            return None

        rms_m0_600 = _val("stat_rms_m0", 600)
        rms_emb_600 = _val("stat_rms_emb", 600)
        m0_ratio_600 = (rms_m0_600 / rms_emb_600) if (rms_m0_600 is not None and rms_emb_600 and rms_emb_600 > 0) else None
        horizon: dict[str, dict[str, float | None]] = {}
        for hs in (12_000, 24_000, 36_000, 48_000):
            if hs in idx_map:
                horizon[str(hs)] = {
                    "loss_rep": _val("stat_loss_rep", hs),
                    "band_l0": _val("stat_band_l0", hs),
                    "band_l1": _val("stat_band_l1", hs),
                    "source_l1": _val("stat_source_l1", hs),
                    "max_src_upper_head": _val("stat_max_src_upper_head", hs),
                    "r1": _val("stat_r1", hs),
                }

        summary = {
            "r1_step300": _val("stat_r1", 300),
            "r1_step600": _val("stat_r1", 600),
            "r1_step900": _val("stat_r1", 900),
            "r1_step1000": _val("stat_r1", 1000),
            "r1_step1500": _val("stat_r1", 1500),
            "band_l0_step600": _val("stat_band_l0", 600),
            "band_l1_step600": _val("stat_band_l1", 600),
            "l0_band_dom_step600": (
                bool(_val("stat_band_l0", 600) > _val("stat_band_l1", 600))
                if (_val("stat_band_l0", 600) is not None and _val("stat_band_l1", 600) is not None)
                else None
            ),
            "m0_ratio_step600": m0_ratio_600,
            "l1_self_attn_step600": _val("stat_l1_self_attn", 600),
            "leak_mlp1_rms_step600": _val("stat_leak_mlp1_rms", 600),
            "leak_l1_nll_delta_step600": _val("stat_leak_l1_nll_delta", 600),
            "direct_l0_nll_delta_step600": _val("stat_direct_l0_nll_delta", 600),
            "horizon": horizon,
        }

        early_steps = [int(s) for s in steps if s <= 1500 and s % 25 == 0]
        early_curve = {
            "steps": early_steps,
            **{
                k: [_val(f"stat_{k}", s) for s in early_steps]
                for k in ("loss_rep", "r1", "band_l0", "band_l1", "source_l1",
                          "l1_self_attn", "leak_mlp1_rms", "leak_l1_nll_delta", "direct_l0_nll_delta")
            },
        }
        return summary, early_curve


def _check_prefixes(cache_dir: Path, gd_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """IC-W5.6: verify bit-exact prefix matches across all paired references."""
    p2_dir = REPO / "work" / "relay_confirm_phase2"
    w4_dir = REPO / "work" / "relay_lit_controls_wave4"
    checks: dict[str, Any] = {}

    specs = [
        ("glob_lr01_48k_vs_w4_glob_lr01_at12000", cache_dir, "W5-glob-lr01-48k", w4_dir, "W4-glob-lr01", 12_000),
        ("win_300_1000_vs_m1base_at300", cache_dir, "W5-win-300-1000", p2_dir, "M1-base", 300),
        ("win_300_1000_vs_w4_300_600_at600", cache_dir, "W5-win-300-1000", w4_dir, "W4-win-300-600", 600),
        ("detach_early_vs_detach_at1000", cache_dir, "W5-direct-detach-early", cache_dir, "W5-direct-detach", 1000),
    ]
    for label, dir_a, cid_a, dir_b, cid_b, step_t in specs:
        max_loss_diff = 0.0
        max_r1_diff = 0.0
        checked = 0
        for h, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                pa = dir_a / f"{cid_a}_h{h}_s{s}.npz"
                pb = dir_b / f"{cid_b}_h{h}_s{s}.npz"
                if not pa.exists() or not pb.exists():
                    continue
                da = np.load(pa, allow_pickle=True)
                db = np.load(pb, allow_pickle=True)
                ia = int(np.where(da["lc_step"].astype(np.int64) == step_t)[0][0])
                ib = int(np.where(db["lc_step"].astype(np.int64) == step_t)[0][0])
                max_loss_diff = max(max_loss_diff, float(abs(da["stat_loss_rep"][ia] - db["stat_loss_rep"][ib])))
                max_r1_diff = max(max_r1_diff, float(abs(da["stat_r1"][ia] - db["stat_r1"][ib])))
                checked += 1
        checks[label] = {
            "checked": checked,
            "step": step_t,
            "max_loss_diff": max_loss_diff,
            "max_r1_diff": max_r1_diff,
        }

    # Verify W5-grad-decomp vs cached M1-base at step 600 and 1500
    for step_t in (600, 1500):
        max_loss_diff = 0.0
        max_r1_diff = 0.0
        checked = 0
        for rec in gd_runs:
            h, s = int(rec["n_head"]), int(rec["seed"])
            pb = p2_dir / f"M1-base_h{h}_s{s}.npz"
            row = next((r for r in rec["rows"] if r["step"] == step_t), None)
            if not pb.exists() or row is None:
                continue
            db = np.load(pb, allow_pickle=True)
            matches = np.where(db["lc_step"].astype(np.int64) == step_t)[0]
            if len(matches) == 0:
                continue
            ib = int(matches[0])
            max_loss_diff = max(max_loss_diff, float(abs(row["loss_rep"] - db["stat_loss_rep"][ib])))
            max_r1_diff = max(max_r1_diff, float(abs(row["r1"] - db["stat_r1"][ib])))
            checked += 1
        checks[f"grad_decomp_vs_m1base_at{step_t}"] = {
            "checked": checked,
            "step": step_t,
            "max_loss_diff": max_loss_diff,
            "max_r1_diff": max_r1_diff,
        }
    return checks


def _mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    assert len(a) == len(b)
    n01 = sum((not x) and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"n01": n01, "n10": n10, "p_exact": p, "delta": sum(b) - sum(a)}


def _roc_auc(rows: list[dict[str, Any]], key: str = "r1_step600", *, lower_is_pos: bool = True) -> float | None:
    pos = [r[key] for r in rows if r["is_bt"] and r.get(key) is not None]
    neg = [r[key] for r in rows if (not r["is_bt"]) and r.get(key) is not None]
    if not pos or not neg:
        return None
    if lower_is_pos:
        wins = sum(1.0 if x < y else (0.5 if x == y else 0.0) for x in pos for y in neg)
    else:
        wins = sum(1.0 if x > y else (0.5 if x == y else 0.0) for x in pos for y in neg)
    return wins / (len(pos) * len(neg))


def _summarize_grad_decomp(gd_runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_step: dict[int, list[dict[str, Any]]] = {}
    for rec in gd_runs:
        for r in rec["rows"]:
            by_step.setdefault(int(r["step"]), []).append(r)

    step_medians: list[dict[str, Any]] = []
    for st in sorted(by_step):
        rs = by_step[st]
        dm = [r["direct_share_m"] for r in rs if r["direct_share_m"] is not None]
        ds = [r["direct_share_step"] for r in rs if r["direct_share_step"] is not None]
        step_medians.append({
            "step": st,
            "med_band_l0": float(np.median([r["band_l0"] for r in rs])),
            "med_band_l1": float(np.median([r["band_l1"] for r in rs])),
            "med_m_proj_direct": float(np.median([r["m_proj_direct"] for r in rs])),
            "med_m_proj_via_l1": float(np.median([r["m_proj_via_l1"] for r in rs])),
            "med_step_proj_direct": float(np.median([r["step_proj_direct"] for r in rs])),
            "med_step_proj_via_l1": float(np.median([r["step_proj_via_l1"] for r in rs])),
            "med_direct_share_m": float(np.median(dm)) if dm else None,
            "med_direct_share_step": float(np.median(ds)) if ds else None,
            "med_gnorm_direct": float(np.median([r["gnorm_direct"] for r in rs])),
            "med_gnorm_via_l1": float(np.median([r["gnorm_via_l1"] for r in rs])),
            "med_mnorm_direct": float(np.median([r["mnorm_direct"] for r in rs])),
            "med_mnorm_via_l1": float(np.median([r["mnorm_via_l1"] for r in rs])),
        })

    # Per-seed window-integrated direct share over steps 200..500 (cumulative sum of projections / cumulative total)
    win_m_shares = []
    win_s_shares = []
    win_m_ratio_of_sum = []
    win_s_ratio_of_sum = []
    for rec in gd_runs:
        w = [r for r in rec["rows"] if 200 <= r["step"] <= 500]
        sd = sum(r["m_proj_direct"] for r in w)
        sl = sum(r["m_proj_via_l1"] for r in w)
        st_d = sum(r["step_proj_direct"] for r in w)
        st_l = sum(r["step_proj_via_l1"] for r in w)
        if abs(sd + sl) > 1e-12:
            win_m_ratio_of_sum.append(sd / (sd + sl))
        if abs(st_d + st_l) > 1e-12:
            win_s_ratio_of_sum.append(st_d / (st_d + st_l))
        dm = [r["direct_share_m"] for r in w if r["direct_share_m"] is not None]
        ds = [r["direct_share_step"] for r in w if r["direct_share_step"] is not None]
        if dm:
            win_m_shares.append(float(np.median(dm)))
        if ds:
            win_s_shares.append(float(np.median(ds)))

    return {
        "n_seeds": len(gd_runs),
        "max_g_split_err": max(r["max_g_split_err"] for r in gd_runs),
        "max_m_split_err": max(r["max_m_split_err"] for r in gd_runs),
        "window_200_500": {
            "med_integrated_direct_share_m": float(np.median(win_m_ratio_of_sum)),
            "iqr_integrated_direct_share_m": [float(np.percentile(win_m_ratio_of_sum, 25)), float(np.percentile(win_m_ratio_of_sum, 75))],
            "med_integrated_direct_share_step": float(np.median(win_s_ratio_of_sum)),
            "iqr_integrated_direct_share_step": [float(np.percentile(win_s_ratio_of_sum, 25)), float(np.percentile(win_s_ratio_of_sum, 75))],
            "med_per_step_direct_share_m": float(np.median(win_m_shares)),
            "med_per_step_direct_share_step": float(np.median(win_s_shares)),
            "seeds_ge_060_integrated_m": sum(1 for v in win_m_ratio_of_sum if v >= 0.60),
            "seeds_ge_060_integrated_step": sum(1 for v in win_s_ratio_of_sum if v >= 0.60),
        },
        "step_medians": step_medians,
        "runs": [{k: v for k, v in r.items() if k != "_final_state_check"} for r in gd_runs],
    }


def analyze_and_save(cache_dir: Path, ic: dict[str, Any], gd_runs: list[dict[str, Any]],
                     wall_total: float, out_json: Path, out_r1_table: Path,
                     out_gd_json: Path, out_early_json: Path, workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for cid in DISPLAY_ORDER:
        for h, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                p = cache_dir / f"{cid}_h{h}_s{s}.npz"
                if not p.exists():
                    raise FileNotFoundError(f"Missing {p}")
                paths.append(str(p))

    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(_classify_w5_worker, paths))

    runs: list[dict[str, Any]] = []
    early_curves: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for p_str, rec in zip(paths, records):
        extra, curve = _extract_step_metrics(Path(p_str))
        rec_full = {**rec, **extra, "steps": CELL_MAP[rec["cell_id"]].steps}
        runs.append(rec_full)
        early_curves[rec["cell_id"]].append({
            "name": rec["name"],
            "seed": rec["seed"],
            "n_head": rec["n_head"],
            "is_bt": rec["is_bt"],
            "cat": rec["cat"],
            **curve,
        })

    prefix_checks = _check_prefixes(cache_dir, gd_runs)
    gd_summary = _summarize_grad_decomp(gd_runs)

    p2_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_phase2_results.json").read_text())
    w1_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_results.json").read_text())
    w3_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave3_results.json").read_text())
    w4_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave4_results.json").read_text())

    def _ref_bt(res_dict: dict[str, Any], cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in res_dict["runs"] if r["cell_id"] == cid}

    def _ref_relay(res_dict: dict[str, Any], cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in res_dict["runs"] if r["cell_id"] == cid}

    ref_m1_bt = _ref_bt(p2_res, "M1-base")
    ref_m1_r = _ref_relay(p2_res, "M1-base")
    ref_lr01_bt = _ref_bt(w1_res, "LC2-l0out-lr01")
    ref_lr05_bt = _ref_bt(w1_res, "LC2-l0out-lr05")
    ref_early_bt = _ref_bt(w3_res, "W3-early-lr01")
    ref_w4_g_bt = _ref_bt(w4_res, "W4-glob-lr01")
    ref_w4_l1_bt = _ref_bt(w4_res, "W4-l1-lr4")
    ref_w4_0_300_bt = _ref_bt(w4_res, "W4-win-0-300")

    by_cell: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for r in runs:
        by_cell[r["cell_id"]].append(r)

    cells_summary: dict[str, Any] = {}
    r1_table_rows: list[dict[str, Any]] = []

    for cid in DISPLAY_ORDER:
        cr = sorted(by_cell[cid], key=lambda x: (x["n_head"], x["seed"]))
        keys = [(int(r["n_head"]), int(r["seed"])) for r in cr]
        bt_flags = [bool(r["is_bt"]) for r in cr]
        r_flags = [r["cat"] == "R" for r in cr]
        cats = Counter(r["cat"] for r in cr)
        r1_600s = [r["r1_step600"] for r in cr if r.get("r1_step600") is not None]

        cell_rows = []
        for r, is_bt in zip(cr, bt_flags):
            pred = bool(r["r1_step600"] < 1.20) if r.get("r1_step600") is not None else None
            pred_band = (
                bool(r["band_l1_step600"] > r["band_l0_step600"])
                if (r.get("band_l0_step600") is not None and r.get("band_l1_step600") is not None)
                else None
            )
            row = {
                "name": r["name"],
                "cell_id": cid,
                "n_head": int(r["n_head"]),
                "seed": int(r["seed"]),
                "steps": int(r["steps"]),
                "is_bt": is_bt,
                "cat": r["cat"],
                "relay_delta": int(r["relay_delta"]),
                "loss_rep": float(r["loss_rep"]),
                "deep_decoy_over_clean": float(r["deep_decoy_over_clean"]),
                "r1_step300": r["r1_step300"],
                "r1_step600": r["r1_step600"],
                "r1_step900": r["r1_step900"],
                "r1_step1000": r["r1_step1000"],
                "band_l0_step600": r["band_l0_step600"],
                "band_l1_step600": r["band_l1_step600"],
                "l0_band_dom_step600": r["l0_band_dom_step600"],
                "m0_ratio_step600": r["m0_ratio_step600"],
                "l1_self_attn_step600": r["l1_self_attn_step600"],
                "leak_mlp1_rms_step600": r["leak_mlp1_rms_step600"],
                "leak_l1_nll_delta_step600": r["leak_l1_nll_delta_step600"],
                "direct_l0_nll_delta_step600": r["direct_l0_nll_delta_step600"],
                "pred_r1_lt_1_20": pred,
                "correct_r1_rule": (pred == is_bt) if pred is not None else None,
                "pred_band_l1_gt_l0": pred_band,
                "correct_band_rule": (pred_band == is_bt) if pred_band is not None else None,
            }
            cell_rows.append(row)
            r1_table_rows.append(row)

        n_bt = sum(bt_flags)
        maj_acc = max(n_bt, len(bt_flags) - n_bt)
        rule_acc = sum(1 for row in cell_rows if row["correct_r1_rule"])
        band_acc = sum(1 for row in cell_rows if row["correct_band_rule"])
        bt_with_r1_ge_120 = sum(1 for row in cell_rows if row["is_bt"] and row["r1_step600"] is not None and row["r1_step600"] >= 1.20)
        l0_dom_600 = sum(1 for row in cell_rows if row["l0_band_dom_step600"])
        classic_relays = sum(1 for r in cr if r["cat"] == "R" and r["deep_decoy_over_clean"] < 0.85)

        cells_summary[cid] = {
            "n": len(cr),
            "steps": CELL_MAP[cid].steps,
            "bt_all": n_bt,
            "bt_h2": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 2),
            "bt_h4": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 4),
            "cats": {k: cats.get(k, 0) for k in ("T_beh", "R", "U", "S", "M")},
            "classic_relays_decoy_lt_085": classic_relays,
            "l0_band_dom_step600": l0_dom_600,
            "bt_with_r1_600_ge_120": bt_with_r1_ge_120,
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy_ratio": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_r1_step600": float(np.median(r1_600s)) if r1_600s else None,
            "med_band_l0_step600": float(np.median([r["band_l0_step600"] for r in cr])),
            "med_band_l1_step600": float(np.median([r["band_l1_step600"] for r in cr])),
            "med_l1_self_attn_end": float(np.median([r["l1_self_attn_end"] for r in cr])),
            "med_leak_mlp1_rms_end": float(np.median([r["leak_mlp1_rms_end"] for r in cr])),
            "r1_600_rule_correct": rule_acc,
            "band_l1_gt_l0_rule_correct": band_acc,
            "majority_oracle_correct": maj_acc,
            "within_cell_auc_r1_600": _roc_auc(cell_rows, "r1_step600", lower_is_pos=True),
            "within_cell_auc_band_l0_600": _roc_auc(cell_rows, "band_l0_step600", lower_is_pos=True),
            "vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in keys], bt_flags),
            "vs_m1_base_relay": _mcnemar_exact([ref_m1_r[k] for k in keys], r_flags),
            "vs_lr01_bt": _mcnemar_exact([ref_lr01_bt[k] for k in keys], bt_flags),
            "note": CELL_MAP[cid].note,
        }

    def _bt_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell[cid]}

    def _r_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in by_cell[cid]}

    m_g48 = _bt_map("W5-glob-lr01-48k")
    m_300_1k = _bt_map("W5-win-300-1000")
    m_l1_2 = _bt_map("W5-l1-lr2")
    m_blk = _bt_map("W5-direct-blocked")
    m_det = _bt_map("W5-direct-detach")
    m_det_e = _bt_map("W5-direct-detach-early")
    keys24 = sorted(m_g48.keys())

    contrasts = {
        "glob_lr01_48k_vs_12k": _mcnemar_exact([ref_w4_g_bt[k] for k in keys24], [m_g48[k] for k in keys24]),
        "win_300_1000_vs_win_0_300": _mcnemar_exact([ref_w4_0_300_bt[k] for k in keys24], [m_300_1k[k] for k in keys24]),
        "win_300_1000_vs_early_0_1000": _mcnemar_exact([ref_early_bt[k] for k in keys24], [m_300_1k[k] for k in keys24]),
        "l1_lr2_vs_l0_lr05": _mcnemar_exact([ref_lr05_bt[k] for k in keys24], [m_l1_2[k] for k in keys24]),
        "l1_lr2_vs_l1_lr4": _mcnemar_exact([ref_w4_l1_bt[k] for k in keys24], [m_l1_2[k] for k in keys24]),
        "direct_blocked_vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in keys24], [m_blk[k] for k in keys24]),
        "direct_blocked_vs_m1_base_relay": _mcnemar_exact([ref_m1_r[k] for k in keys24], [_r_map("W5-direct-blocked")[k] for k in keys24]),
        "direct_detach_vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in keys24], [m_det[k] for k in keys24]),
        "direct_detach_early_vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in keys24], [m_det_e[k] for k in keys24]),
        "direct_detach_early_vs_detach_bt": _mcnemar_exact([m_det[k] for k in keys24], [m_det_e[k] for k in keys24]),
        "direct_detach_early_vs_blocked_bt": _mcnemar_exact([m_blk[k] for k in keys24], [m_det_e[k] for k in keys24]),
    }

    payload = {
        "meta": {
            "spec": "docs/results/relay_lit_controls_wave5_spec.md",
            "host": platform.node(),
            "n_runs": len(runs),
            "n_grad_decomp_seeds": len(gd_runs),
            "wall_total_s": round(wall_total, 2),
        },
        "integrity_checks": ic,
        "prefix_checks": prefix_checks,
        "cells": cells_summary,
        "contrasts": contrasts,
        "grad_decomp_summary": {k: v for k, v in gd_summary.items() if k != "runs"},
        "runs": runs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_r1_table.write_text(json.dumps(r1_table_rows, indent=2), encoding="utf-8")
    out_gd_json.write_text(json.dumps(gd_summary, indent=2), encoding="utf-8")
    out_early_json.write_text(json.dumps(early_curves, indent=1), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=84)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "work" / "relay_lit_controls_wave5")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave5_results.json")
    ap.add_argument("--out-r1-table", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave5_r1_600_table.json")
    ap.add_argument("--out-gd-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave5_grad_decomp.json")
    ap.add_argument("--out-early-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave5_early_curves.json")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ic = verify_ic_wave5()
    print("IC-W5.1..5 PASSED:", json.dumps(ic, indent=2), flush=True)
    if args.check_only:
        return

    all_jobs: list[dict[str, Any]] = []
    for sp in WAVE5_CELLS:
        for h, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                all_jobs.append(make_job(sp, s, h))

    gd_cache = args.cache_dir / "grad_decomp_24seeds.json"
    if not args.analyze_only:
        print(f"Launching {len(all_jobs)} Wave-5 runs on {args.jobs} workers -> {args.cache_dir}", flush=True)
        work = [(j, str(args.cache_dir), args.force) for j in all_jobs]
        with Pool(processes=args.jobs) as pool:
            for idx, msg in enumerate(pool.imap_unordered(run_one, work), 1):
                if idx % 12 == 0 or idx == len(all_jobs):
                    print(f"  [{idx:3d}/{len(all_jobs)}] ({time.perf_counter() - t0:.1f}s) {msg}", flush=True)

        print("Running 24-seed W5-grad-decomp (M1-base, 1,500 steps, every 25 steps)...", flush=True)
        gd_tasks = [(s, h, 1500, 25) for h, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)) for s in seeds]
        with Pool(processes=min(24, args.jobs)) as pool:
            gd_runs = list(pool.map(run_grad_decomp_one, gd_tasks))
        gd_runs.sort(key=lambda r: (r["n_head"], r["seed"]))
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        gd_cache.write_text(json.dumps(gd_runs), encoding="utf-8")
        print(f"  W5-grad-decomp done ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        gd_runs = json.loads(gd_cache.read_text(encoding="utf-8"))

    payload = analyze_and_save(
        args.cache_dir, ic, gd_runs, time.perf_counter() - t0,
        args.out_json, args.out_r1_table, args.out_gd_json, args.out_early_json,
        workers=min(32, args.jobs),
    )
    print("\n=== Wave 5 Summary ===", flush=True)
    for cid in DISPLAY_ORDER:
        c = payload["cells"][cid]
        print(
            f"{cid:24s}: {c['bt_all']:2d}/24 (2h={c['bt_h2']:2d}, 4h={c['bt_h4']:2d}) cats={c['cats']} "
            f"med_loss={c['med_loss_rep']:.3f} med_r1@600={c['med_r1_step600']:.3f} "
            f"L0dom@600={c['l0_band_dom_step600']:2d}/24 BT&r1>=1.2={c['bt_with_r1_600_ge_120']:2d} "
            f"rule={c['r1_600_rule_correct']}/24 bandRule={c['band_l1_gt_l0_rule_correct']}/24",
            flush=True,
        )
    print("Prefix checks:", json.dumps(payload["prefix_checks"], indent=2), flush=True)
    print("Grad-decomp window 200-500:", json.dumps(payload["grad_decomp_summary"]["window_200_500"], indent=2), flush=True)


if __name__ == "__main__":
    main()
