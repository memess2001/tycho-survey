"""Self-registered Wave 7 Supplement (S1-S4: 11 full cells = 264 runs + 5-cohort 24-seed Layer-1 band accounting).

Spec: docs/results/relay_lit_controls_wave7_supp_spec.md
Advisor pre-run plan & predictions: notes/relay_wave7_followup_predictions_2026-12-10.md (f48b714)
Cache (isolated): work/relay_lit_controls_wave7_supp/

Supports:
  - S1: 3-segment forward schedule on LC2-l0out-lr01 (stop_l1_in on [350,600) and [0,350), 12k)
  - S2: 6 cells extended 4x to 48k with bit-exact 12k prefixes vs Wave 6/7
  - S3: p_repeat density controls (0.81, 0.67) on M1 default (12, 32), 12k
  - S4: 2L RoPE + MLP (1e-3) + direct-path blocked, 12k
  - L1-Acct: formal 24-seed trapezoid-rule Layer-1 band accounting on 5 cohorts (steps=800),
    generalizing scripts/analysis_v2/relay_band_l1_accounting.py to A1-6 (attn_only) and r24-32.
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
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, rel: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w7 = _load("relay_lit_controls_wave7", "scripts/analysis_v2/relay_lit_controls_wave7.py")
w6 = w7.w6
w4 = w7.w4
p2 = w7.p2
rc = w7.rc
an = w7.an

W7S_STAT_KEYS = w7.W7_STAT_KEYS


@dataclass(frozen=True)
class W7SCell:
    cell_id: str
    group: str
    seed_block: str = "p2_24"       # "p2_24" | "p1_24"
    d_model: int = 64
    n_layer: int = 2
    attn_only: bool = False
    use_rope: bool = False
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.1
    warmup_steps: int = 200
    steps: int = 12_000
    rep_min: int = 12
    rep_max: int = 32
    p_repeat: float = 1.0
    target_scope: str = "none"
    lr_mult: float = 1.0
    # 3-segment forward mode: mode_win active for win_mode_start <= step < win_mode_end, else mode_outer
    mode_win: str = "standard"
    mode_outer: str = "standard"
    win_mode_start: int = 0
    win_mode_end: int = 0
    direct_k: float = 1.0
    note: str = ""


W7S_CELLS: list[W7SCell] = [
    # S1: 3-segment time-split stop_l1_in on LC2-l0out-lr01 (12k)
    W7SCell("W7S-S1a-lr01-stop350-600", "S1", target_scope="l0_out", lr_mult=0.10,
            mode_win="stop_l1_in", mode_outer="standard", win_mode_start=350, win_mode_end=600,
            note="LC2-l0out-lr01 + stop_l1_in ONLY on [350, 600) (12k)"),
    W7SCell("W7S-S1b-lr01-stop0-350", "S1", target_scope="l0_out", lr_mult=0.10,
            mode_win="stop_l1_in", mode_outer="standard", win_mode_start=0, win_mode_end=350,
            note="LC2-l0out-lr01 + stop_l1_in ONLY on [0, 350) (12k)"),

    # S2: 6 cells extended 4x to 48k (bit-exact 12k prefixes)
    W7SCell("W7S-S2-base-stopL1-48k", "S2", steps=48_000,
            mode_win="stop_l1_in", mode_outer="standard", win_mode_start=0, win_mode_end=600,
            note="W7-1-base-stopL1 extended 4x to 48k"),
    W7SCell("W7S-S2-r12-24-base-48k", "S2", steps=48_000, rep_min=12, rep_max=24,
            note="W7-4-r12-24-base extended 4x to 48k"),
    W7SCell("W7S-S2-r12-24-blocked-48k", "S2", steps=48_000, rep_min=12, rep_max=24,
            mode_win="blocked", mode_outer="blocked", win_mode_start=0, win_mode_end=48_000,
            note="W7-4-r12-24-blocked extended 4x to 48k"),
    W7SCell("W7S-S2-r12-18-base-48k", "S2", steps=48_000, rep_min=12, rep_max=18,
            note="W7-4-r12-18-base extended 4x to 48k"),
    W7SCell("W7S-S2-r12-18-blocked-48k", "S2", steps=48_000, rep_min=12, rep_max=18,
            mode_win="blocked", mode_outer="blocked", win_mode_start=0, win_mode_end=48_000,
            note="W7-4-r12-18-blocked extended 4x to 48k"),
    W7SCell("W7S-S2-base-k200-48k", "S2", steps=48_000,
            mode_win="scale_k", mode_outer="standard", win_mode_start=0, win_mode_end=1000, direct_k=2.0,
            note="W6-1B-base-k200 extended 4x to 48k"),

    # S3: p_repeat density controls on default (12, 32) M1 base (12k)
    W7SCell("W7S-S3-prep081-base", "S3", p_repeat=0.81,
            note="M1 (12,32) base with p_repeat=0.81 (~27% predictable tokens/batch)"),
    W7SCell("W7S-S3-prep067-base", "S3", p_repeat=0.67,
            note="M1 (12,32) base with p_repeat=0.67 (~22% predictable tokens/batch)"),

    # S4: 2L RoPE + MLP (1e-3) + direct-path blocked (12k)
    W7SCell("W7S-S4-rope-1e3-blocked", "S4", use_rope=True,
            mode_win="blocked", mode_outer="blocked", win_mode_start=0, win_mode_end=12_000,
            note="2L RoPE + MLP (1e-3) + direct-path blocked (12k)"),
]

DISPLAY_ORDER = [c.cell_id for c in W7S_CELLS]
CELL_MAP = {c.cell_id: c for c in W7S_CELLS}


def _w7s_measure_steps(steps: int) -> list[int]:
    base = set(rc.measure_steps(steps))
    early = set(range(0, min(steps, 1500) + 1, 25))
    mid = set(range(1750, min(steps, 12_000) + 1, 250)) if steps >= 1750 else set()
    late = set(range(14_000, steps + 1, 2_000)) if steps > 12_000 else set()
    return sorted(base | early | mid | late)


def make_job(sp: W7SCell, seed: int, n_head: int, *, steps_override: int | None = None,
             name_override: str | None = None,
             win_start_override: int | None = None, win_end_override: int | None = None) -> dict[str, Any]:
    steps = int(steps_override if steps_override is not None else sp.steps)
    ws = int(win_start_override if win_start_override is not None else sp.win_mode_start)
    we = int(win_end_override if win_end_override is not None else sp.win_mode_end)
    return {
        "name": name_override or f"{sp.cell_id}_h{n_head}_s{seed}",
        "cell_id": sp.cell_id,
        "group": sp.group,
        "seed_block": sp.seed_block,
        "use_rope": sp.use_rope,
        "seed": seed,
        "n_head": n_head,
        "cfg": {
            "vocab": 64,
            "seq_len": 64,
            "rep_min": sp.rep_min,
            "rep_max": sp.rep_max,
            "layout": "single",
            "d_model": sp.d_model,
            "attn_only": sp.attn_only,
            "mlp_ratio": 4,
            "probe_size": 128,
            "n_head": n_head,
            "n_layer": sp.n_layer,
            "p_repeat": sp.p_repeat,
            "data_seed": seed,
        },
        "train": {
            "steps": steps,
            "batch_size": 32,
            "optimizer": sp.optimizer,
            "lr": sp.lr,
            "weight_decay": sp.weight_decay,
            "warmup_steps": sp.warmup_steps,
            "lr_schedule": "constant",
            "beta1": 0.9,
            "beta2": 0.999,
        },
        "target_scope": sp.target_scope,
        "lr_mult": sp.lr_mult,
        "mode_win": sp.mode_win,
        "mode_outer": sp.mode_outer,
        "win_mode_start": ws,
        "win_mode_end": we,
        "mode_late": sp.mode_outer,   # for compatibility with w7._classify_w7_worker!
        "direct_k": sp.direct_k,
    }


def train_w7s(job: dict[str, Any], *, dense: bool = True):
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    steps = int(job["train"]["steps"])
    at = _w7s_measure_steps(steps) if dense else rc.measure_steps(steps)
    at_set = set(at)

    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    if job.get("use_rope"):
        p2.patch_model_for_rope(model)

    mode_win = str(job.get("mode_win", "standard"))
    mode_outer = str(job.get("mode_outer", "standard"))
    ws = int(job.get("win_mode_start", 0))
    we = int(job.get("win_mode_end", 0))
    direct_k = float(job.get("direct_k", 1.0))

    active_mode = ["standard"]
    active_k = [1.0]
    if mode_win != "standard" or mode_outer != "standard":
        w7.install_w7_forward(model, lambda: active_mode[0], lambda: active_k[0])

    model.train()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]

    scope = str(job["target_scope"])
    lr_mult = float(job["lr_mult"])
    if scope == "none" or lr_mult == 1.0:
        opt_rest = LeanOptimizer(params, tc)
        opt_tgt = None
        tgt_idxs: list[int] = []
        rest_idxs = list(range(len(params)))
    else:
        tgt_idxs = [i for i, (n, _) in enumerate(named_params) if w4._matches_scope(n, scope)]
        rest_idxs = [i for i, (n, _) in enumerate(named_params) if not w4._matches_scope(n, scope)]
        opt_rest = LeanOptimizer([params[i] for i in rest_idxs], tc)
        opt_tgt = LeanOptimizer([params[i] for i in tgt_idxs], tc)

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    stats: dict[int, dict[str, float]] = {}

    for step in range(steps + 1):
        cur_m = mode_win if (ws <= step < we) else mode_outer
        eval_blk = (cur_m == "blocked")
        if step in at_set:
            active_mode[0] = "blocked" if eval_blk else "standard"
            active_k[0] = 1.0
            model.eval()
            stats[step] = w7.measure_stats_w7(model, task, eval_blocked=eval_blk)
            model.train()
        if step == steps:
            break

        active_mode[0] = cur_m
        active_k[0] = direct_k if cur_m == "scale_k" else 1.0

        x, y = task.sample_batch(tc.batch_size, gen)
        loss = task.loss(model(x), y)
        step_lr = lr_at(step, tc) if use_schedule else tc.lr
        all_grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))

        if opt_tgt is None:
            opt_rest.step(all_grads, step_lr)
        else:
            opt_rest.step([all_grads[i] for i in rest_idxs], step_lr)
            opt_tgt.step([all_grads[i] for i in tgt_idxs], step_lr * lr_mult)

    final_blk = (mode_outer == "blocked")
    active_mode[0] = "blocked" if final_blk else "standard"
    active_k[0] = 1.0
    model.eval()
    return model, task, at, stats


# ---------------------------------------------------------------------------- Formal 24-Seed Layer-1 Band Accounting
PATHS_EMB = ("identity", "l0_direct", "l1_only", "l0_then_l1")
PATHS_L0 = ("direct", "via_l1")
L1_KEYS = (
    [f"{e}/{p}" for e in ("tok", "pos") for p in PATHS_EMB]
    + [f"{g}/{p}" for g in ("l0pat", "l0val", "l0mlp") for p in PATHS_L0]
    + ["l1pat/own", "rest/emb", "rest/l0", "rest/l1"]
)


def run_l1_accounting_one(args: tuple[dict[str, Any], int]) -> dict[str, Any]:
    """Exact trapezoid-rule Layer-1 band accounting (generalizing relay_band_l1_accounting.py to A1-6 & r24-32)."""
    job, steps = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import ADAM_EPS, LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    job_full = dict(job)
    job_full["train"] = {**job["train"], "steps": 12_000}
    tc = TrainConfig.from_dict(job_full["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    model.train()

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    index = {n: i for i, (n, _) in enumerate(named)}

    scope = str(job.get("target_scope", "none"))
    lr_mult = float(job.get("lr_mult", 1.0))
    if scope == "none" or lr_mult == 1.0:
        opts = [(1.0, list(range(len(params))), LeanOptimizer(params, tc))]
    else:
        tgt_idxs = [i for i, (n, _) in enumerate(named) if w4._matches_scope(n, scope)]
        rest_idxs = [i for i, (n, _) in enumerate(named) if not w4._matches_scope(n, scope)]
        opts = [
            (1.0, rest_idxs, LeanOptimizer([params[i] for i in rest_idxs], tc)),
            (lr_mult, tgt_idxs, LeanOptimizer([params[i] for i in tgt_idxs], tc)),
        ]
    where = {i: (m, opt, k) for m, idx, opt in opts for k, i in enumerate(idx)}

    emb_names = ["tok.weight", "pos.weight"]
    l0_names = [n for n, _ in named if n.startswith("blocks.0.")]
    l1_names = ["blocks.1.ln1.weight", "blocks.1.ln1.bias", "blocks.1.attn.qkv.weight", "blocks.1.attn.qkv.bias"]
    emb = [params[index[n]] for n in emb_names]
    l0 = [params[index[n]] for n in l0_names]
    l1 = [params[index[n]] for n in l1_names]
    tracked = emb + l0 + l1
    tracked_idx = [index[n] for n in emb_names + l0_names + l1_names]
    n_e, n_0 = len(emb), len(l0)
    C = model.tok.weight.shape[1]

    m_emb = {p: [torch.zeros_like(t) for t in emb] for p in PATHS_EMB}
    m_l0 = {p: [torch.zeros_like(t) for t in l0] for p in PATHS_L0}
    m_l1 = [torch.zeros_like(t) for t in l1]
    beta1, beta2 = float(tc.beta1), float(tc.beta2)

    def l0_group(name: str) -> list[tuple[str, slice | None]]:
        if ".ln1." in name:
            return [("l0pat", None)]
        if ".attn.qkv." in name:
            return [("l0pat", slice(0, 2 * C)), ("l0val", slice(2 * C, 3 * C))]
        if ".attn.proj." in name:
            return [("l0val", None)]
        return [("l0mlp", None)]

    pr = task._probe
    xp, yp, rep = pr["x"], pr["y"], pr["rep"].numpy()
    T = xp.shape[1]
    cmask = model.causal_mask[:T, :T]
    bi, ti, om = w7._band_mask(task, rep, T)
    b0, b1 = model.blocks[0], model.blocks[1]
    pos_idx = torch.arange(T)

    def band1_and_grad():
        h0 = model.tok(xp) + model.pos(pos_idx)
        band1 = w7._band_of(b1, b0(h0, cmask), cmask, bi, ti, om)
        u = torch.autograd.grad(band1, tracked, allow_unused=True, materialize_grads=True)
        return float(band1.detach()), [g.detach() for g in u]

    def probe():
        with torch.no_grad():
            h0 = model.tok(xp) + model.pos(pos_idx)
            h1 = b0(h0, cmask)
            d = h1 - h0
            h2 = b1(h1, cmask)

            def nll(res):
                lp = model.head(model.ln_f(res)).log_softmax(-1)
                return float(-lp[bi, ti, yp[bi, ti]].mean())

            base = nll(h2)
            return {
                "band_l0": float(w7._band_of(b0, h0, cmask, bi, ti, om)),
                "band_l1": float(w7._band_of(b1, h1, cmask, bi, ti, om)),
                "nll_rep": base,
                "gain_l0_direct": nll(h2 - d) - base,
                "gain_l1": nll(h1) - base,
            }

    mode_win = str(job.get("mode_win", "standard"))
    ws = int(job.get("win_mode_start", 0))
    we = int(job.get("win_mode_end", 0))

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    per_step = {k: np.zeros(steps, dtype=np.float64) for k in L1_KEYS}
    band1_series = np.zeros(steps + 1, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    max_split_err = 0.0

    band1_series[0], u = band1_and_grad()
    for step in range(steps):
        if step % 25 == 0:
            rows.append({"step": step, **probe()})
        x, y = task.sample_batch(tc.batch_size, gen)
        Tb = x.shape[-1]
        mask = model.causal_mask[:Tb, :Tb]
        h0 = model.tok(x) + model.pos(torch.arange(Tb))
        h1 = b0(h0, mask)
        d = h1 - h0
        cut = (mode_win == "stop_l1_in") and (ws <= step < we)
        if cut:
            x_in = h1.detach() + (h0 - h0.detach())
            a1 = b1.attn(b1.ln1(x_in), mask)
            h2 = ((h1 + a1) + b1.mlp(b1.ln2(x_in + a1))) if b1.mlp is not None else (h1 + a1)
        else:
            h2 = b1(h1, mask)
        loss = task.loss(model.head(model.ln_f(h2)), y)
        lr = lr_at(step, tc) if use_schedule else tc.lr

        grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
        g_h2 = torch.autograd.grad(loss, h2, retain_graph=True)[0]
        g_l0_dir = torch.autograd.grad(d, l0, grad_outputs=g_h2, retain_graph=True, allow_unused=True, materialize_grads=True)
        ge_id = torch.autograd.grad(h0, emb, grad_outputs=g_h2, retain_graph=True)
        ge_dir = torch.autograd.grad(d, emb, grad_outputs=g_h2, retain_graph=True)
        tot_emb = [grads[index[n]] for n in emb_names]
        if cut:
            ge_l1 = [t - a - b for t, a, b in zip(tot_emb, ge_id, ge_dir)]
            ge_l0l1 = [torch.zeros_like(t) for t in emb]
        else:
            g_x = torch.autograd.grad(loss, h1, retain_graph=True)[0] - g_h2
            ge_l1 = torch.autograd.grad(h0, emb, grad_outputs=g_x, retain_graph=True)
            ge_l0l1 = [t - a - b - c for t, a, b, c in zip(tot_emb, ge_id, ge_dir, ge_l1)]
            if step % 100 == 0:
                chk = torch.autograd.grad(d, emb, grad_outputs=g_x, retain_graph=True)
                max_split_err = max(max_split_err, max(float((c - v).abs().max()) for c, v in zip(chk, ge_l0l1)))

        tot_l0 = [grads[index[n]] for n in l0_names]
        g_l0 = {"direct": g_l0_dir, "via_l1": [t - a for t, a in zip(tot_l0, g_l0_dir)]}
        ge = {"identity": ge_id, "l0_direct": ge_dir, "l1_only": ge_l1, "l0_then_l1": ge_l0l1}
        g_l1own = [grads[index[n]] for n in l1_names]

        before = [p.detach().clone() for p in tracked]
        for m, idx, opt in opts:
            opt.step([grads[i] for i in idx], lr * m)

        band1_series[step + 1], u_new = band1_and_grad()
        u_mid = [0.5 * (a + b) for a, b in zip(u, u_new)]
        with torch.no_grad():
            for p in PATHS_EMB:
                for mk, gk in zip(m_emb[p], ge[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            for p in PATHS_L0:
                for mk, gk in zip(m_l0[p], g_l0[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            for mk, gk in zip(m_l1, g_l1own):
                mk.lerp_(gk, 1.0 - beta1)
            t_now = opts[0][2].t
            bc2 = (1.0 - beta2 ** t_now) ** 0.5
            scales, denoms = [], []
            for i in tracked_idx:
                mlt, opt, k = where[i]
                scales.append(-(lr * mlt / (1.0 - beta1 ** t_now)))
                denoms.append(opt.exp_avg_sq[k].sqrt() / bc2 + ADAM_EPS)
            actual = [float(((p.detach() - b) * uk).sum()) for p, b, uk in zip(tracked, before, u_mid)]
            acc = {"emb": 0.0, "l0": 0.0, "l1": 0.0}
            for j, e in enumerate(("tok", "pos")):
                for p in PATHS_EMB:
                    v = float((scales[j] * m_emb[p][j] / denoms[j] * u_mid[j]).sum())
                    per_step[f"{e}/{p}"][step] = v
                    acc["emb"] += v
            for j, name in enumerate(l0_names):
                jj = n_e + j
                for p in PATHS_L0:
                    contrib = scales[jj] * m_l0[p][j] / denoms[jj] * u_mid[jj]
                    for gname, sl in l0_group(name):
                        v = float((contrib if sl is None else contrib[sl]).sum())
                        per_step[f"{gname}/{p}"][step] += v
                        acc["l0"] += v
            for j in range(len(l1_names)):
                jj = n_e + n_0 + j
                v = float((scales[jj] * m_l1[j] / denoms[jj] * u_mid[jj]).sum())
                per_step["l1pat/own"][step] += v
                acc["l1"] += v
            per_step["rest/emb"][step] = sum(actual[:n_e]) - acc["emb"]
            per_step["rest/l0"][step] = sum(actual[n_e:n_e + n_0]) - acc["l0"]
            per_step["rest/l1"][step] = sum(actual[n_e + n_0:]) - acc["l1"]
        u = u_new

    rows.append({"step": steps, **probe()})
    per25_bins = list(range(0, steps, 25))
    per25 = {k: [round(float(per_step[k][s:s + 25].sum()), 6) for s in per25_bins] for k in L1_KEYS}
    return {
        "cohort": job["cell_id"],
        "seed": int(job["seed"]),
        "n_head": int(job["n_head"]),
        "steps": steps,
        "max_split_err": max_split_err,
        "band_l1_every25": [round(float(band1_series[s]), 6) for s in range(0, steps + 1, 25)],
        "per25_bins": per25_bins,
        "per25": per25,
        "rows": rows,
    }


def _build_l1_accounting_cohorts() -> list[tuple[str, W7SCell]]:
    return [
        ("L1A-LC2-lr01", W7SCell("L1A-LC2-lr01", "L1A", target_scope="l0_out", lr_mult=0.10)),
        ("L1A-W7-1-lr01-stopL1", W7SCell("L1A-W7-1-lr01-stopL1", "L1A", target_scope="l0_out", lr_mult=0.10,
                                         mode_win="stop_l1_in", mode_outer="standard", win_mode_start=0, win_mode_end=600)),
        ("L1A-M1-base", W7SCell("L1A-M1-base", "L1A")),
        ("L1A-A16", W7SCell("L1A-A16", "L1A", seed_block="p1_24", attn_only=True, optimizer="adam", weight_decay=0.0, warmup_steps=0)),
        ("L1A-r24-32-base", W7SCell("L1A-r24-32-base", "L1A", rep_min=24, rep_max=32)),
    ]


def _summarize_l1_accounting(by_cohort: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cname, runs in by_cohort.items():
        bins = runs[0]["per25_bins"]
        wsum: dict[str, Any] = {}
        for lo, hi in ((100, 250), (200, 350), (250, 450), (200, 500), (500, 800)):
            idxs = [i for i, b in enumerate(bins) if lo <= b < hi]
            if not idxs or (hi // 25) >= len(runs[0]["band_l1_every25"]):
                continue
            acts, tots, cls = [], [], []
            own_l, via_all_l, pos_l0l1_l, l0_via_l, l1_only_l, dir_all_l = [], [], [], [], [], []
            for r in runs:
                p = r["per25"]
                act = r["band_l1_every25"][hi // 25] - r["band_l1_every25"][lo // 25]
                s_k = {k: sum(p[k][i] for i in idxs) for k in L1_KEYS}
                tot = sum(s_k.values())
                own = s_k["l1pat/own"]
                pos_l0l1 = s_k["pos/l0_then_l1"]
                l0_via = s_k["l0pat/via_l1"] + s_k["l0val/via_l1"] + s_k["l0mlp/via_l1"]
                via_all = s_k["tok/l0_then_l1"] + pos_l0l1 + l0_via
                l1_only = s_k["tok/l1_only"] + s_k["pos/l1_only"]
                dir_all = (s_k["tok/l0_direct"] + s_k["pos/l0_direct"]
                           + s_k["l0pat/direct"] + s_k["l0val/direct"] + s_k["l0mlp/direct"])
                acts.append(act); tots.append(tot)
                if abs(act) > 1e-4:
                    cls.append(tot / act)
                own_l.append(own); via_all_l.append(via_all); pos_l0l1_l.append(pos_l0l1)
                l0_via_l.append(l0_via); l1_only_l.append(l1_only); dir_all_l.append(dir_all)
            wsum[f"{lo}-{hi}"] = {
                "n": len(runs),
                "med_actual": round(float(np.median(acts)), 5),
                "med_accounted": round(float(np.median(tots)), 5),
                "med_closure": round(float(np.median(cls)), 4) if cls else None,
                "med_l1pat_own": round(float(np.median(own_l)), 5),
                "l1pat_own_pos": sum(x > 0 for x in own_l),
                "med_via_l0_to_l1_all": round(float(np.median(via_all_l)), 5),
                "via_l0_to_l1_pos": sum(x > 0 for x in via_all_l),
                "med_pos_l0_then_l1": round(float(np.median(pos_l0l1_l)), 5),
                "med_l0_params_via_l1": round(float(np.median(l0_via_l)), 5),
                "med_l1_direct_emb": round(float(np.median(l1_only_l)), 5),
                "l1_direct_emb_pos": sum(x > 0 for x in l1_only_l),
                "med_direct_all": round(float(np.median(dir_all_l)), 5),
                "direct_all_pos": sum(x > 0 for x in dir_all_l),
            }
        per25_med = {k: [round(float(v), 6) for v in np.median([r["per25"][k] for r in runs], axis=0)] for k in L1_KEYS}
        out[cname] = {
            "n_seeds": len(runs),
            "max_split_err": max(r["max_split_err"] for r in runs),
            "windows": wsum,
            "per25_bins": bins,
            "per25_med": per25_med,
            "per_seed": [
                {
                    "seed": r["seed"],
                    "n_head": r["n_head"],
                    "band_l1_every25": r["band_l1_every25"],
                    "per25": r["per25"],
                }
                for r in runs
            ],
        }
    return out


# ---------------------------------------------------------------------------- Integrity Checks (Seed 300 ONLY)
def verify_ic_w7s() -> dict[str, Any]:
    """Run IC-W7S.1..4 strictly on exploratory seed=300 (never touches confirmation seeds)."""
    import torch

    def max_w_diff(m1, m2) -> float:
        return max(float((a - b).abs().max()) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))

    # IC-W7S.1: S1-a matches LC2-l0out-lr01 to 0.0 before win_mode_start, diverges inside window; S1-b matches W7-1 before switch
    j_lr01 = make_job(W7SCell("ic-lr01", "ic", target_scope="l0_out", lr_mult=0.10), 300, 2, steps_override=10)
    m_lr10, _, _, _ = train_w7s(j_lr01, dense=False)
    m_s1a10, _, _, _ = train_w7s(make_job(CELL_MAP["W7S-S1a-lr01-stop350-600"], 300, 2, steps_override=10, win_start_override=10, win_end_override=20), dense=False)
    d_s1a_pre = max_w_diff(m_lr10, m_s1a10)
    assert d_s1a_pre == 0.0, f"IC-W7S.1 S1a pre failed: {d_s1a_pre}"

    m_lr20, _, _, _ = train_w7s(make_job(W7SCell("ic-lr01", "ic", target_scope="l0_out", lr_mult=0.10), 300, 2, steps_override=20), dense=False)
    m_s1a20, _, _, _ = train_w7s(make_job(CELL_MAP["W7S-S1a-lr01-stop350-600"], 300, 2, steps_override=20, win_start_override=10, win_end_override=20), dense=False)
    d_s1a_div = max_w_diff(m_lr20, m_s1a20)
    assert d_s1a_div > 1e-4, f"IC-W7S.1 S1a div failed: {d_s1a_div}"

    m_w71_10, _, _, _ = w7.train_w7(w7.make_job(w7.CELL_MAP["W7-1-lr01-stopL1"], 300, 2, steps_override=10), dense=False)
    m_s1b_10, _, _, _ = train_w7s(make_job(CELL_MAP["W7S-S1b-lr01-stop0-350"], 300, 2, steps_override=10, win_start_override=0, win_end_override=10), dense=False)
    d_s1b_pre = max_w_diff(m_w71_10, m_s1b_10)
    assert d_s1b_pre == 0.0, f"IC-W7S.1 S1b pre failed: {d_s1b_pre}"

    # IC-W7S.2: S2 bit-exact prefix match vs W6-1B-base-k200 and W7-1-base-stopL1 at step 20
    m_k200_w6, _, _, _ = w6.train_w6(w6.make_job(w6.CELL_MAP["W6-1B-base-k200"], 300, 2, steps_override=20), dense=False)
    m_k200_s2, _, _, _ = train_w7s(make_job(CELL_MAP["W7S-S2-base-k200-48k"], 300, 2, steps_override=20), dense=False)
    d_k200_pre = max_w_diff(m_k200_w6, m_k200_s2)
    assert d_k200_pre == 0.0, f"IC-W7S.2 k200 prefix failed: {d_k200_pre}"

    m_bsl_w7, _, _, _ = w7.train_w7(w7.make_job(w7.CELL_MAP["W7-1-base-stopL1"], 300, 2, steps_override=20), dense=False)
    m_bsl_s2, _, _, _ = train_w7s(make_job(CELL_MAP["W7S-S2-base-stopL1-48k"], 300, 2, steps_override=20), dense=False)
    d_bsl_pre = max_w_diff(m_bsl_w7, m_bsl_s2)
    assert d_bsl_pre == 0.0, f"IC-W7S.2 base-stopL1 prefix failed: {d_bsl_pre}"

    # IC-W7S.3: S3 p_repeat & S4 RoPE blocked smoke
    m_p67, t_p67, _, st_p67 = train_w7s(make_job(CELL_MAP["W7S-S3-prep067-base"], 300, 2, steps_override=10), dense=False)
    assert bool(t_p67._probe["rep"].any(dim=1).all()), "IC-W7S.3 probe must retain repeats"
    m_rpb, _, _, st_rpb = train_w7s(make_job(CELL_MAP["W7S-S4-rope-1e3-blocked"], 300, 2, steps_override=10), dense=False)
    assert float(m_rpb.pos.weight.abs().max()) == 0.0 and not m_rpb.pos.weight.requires_grad
    assert math.isfinite(st_rpb[10]["loss_rep"])

    # IC-W7S.4: L1-Acct exact match vs advisor relay_band_l1_accounting.py on seed 300 + split_err on A1-6 & r24-32
    rbl1 = _load("relay_band_l1_accounting", "scripts/analysis_v2/relay_band_l1_accounting.py")
    rbl1.ba.N_HEAD[300] = 2
    ref_lr = rbl1.run(("lr01", 300, 25, 0, 0, False))
    ours_lr = run_l1_accounting_one((make_job(W7SCell("L1A-LC2-lr01", "L1A", target_scope="l0_out", lr_mult=0.10), 300, 2, steps_override=25), 25))
    d_l1_b1 = abs(ref_lr["band_l1_every25"][-1] - ours_lr["band_l1_every25"][-1])
    d_l1_p25 = max(abs(ref_lr["per25"][k][0] - ours_lr["per25"][k][0]) for k in L1_KEYS)
    assert d_l1_b1 < 1e-6 and d_l1_p25 < 1e-6, f"IC-W7S.4 L1-Acct mismatch vs advisor script: {d_l1_b1}, {d_l1_p25}"

    l1_errs = {"lr01": ours_lr["max_split_err"]}
    for tag, sp in [
        ("stopL1", W7SCell("ic-sl1", "L1A", target_scope="l0_out", lr_mult=0.10, mode_win="stop_l1_in", win_mode_start=0, win_mode_end=600)),
        ("a16", W7SCell("ic-a16", "L1A", seed_block="p1_24", attn_only=True, optimizer="adam", weight_decay=0.0, warmup_steps=0)),
        ("r24_32", W7SCell("ic-r24", "L1A", rep_min=24, rep_max=32)),
    ]:
        rr = run_l1_accounting_one((make_job(sp, 300, 2, steps_override=25), 25))
        assert rr["max_split_err"] < 1e-5, f"IC-W7S.4 {tag} split err: {rr['max_split_err']}"
        l1_errs[tag] = rr["max_split_err"]

    return {
        "IC_W7S_1_s1a_pre10": d_s1a_pre,
        "IC_W7S_1_s1a_div20": round(d_s1a_div, 6),
        "IC_W7S_1_s1b_pre10": d_s1b_pre,
        "IC_W7S_2_k200_pre20": d_k200_pre,
        "IC_W7S_2_base_stopL1_pre20": d_bsl_pre,
        "IC_W7S_3_rope_blk_loss10": round(st_rpb[10]["loss_rep"], 4),
        "IC_W7S_4_vs_advisor_l1_band_diff": d_l1_b1,
        "IC_W7S_4_vs_advisor_l1_per25_diff": d_l1_p25,
        "IC_W7S_4_l1_split_errs": l1_errs,
    }


def run_one(args: tuple[dict[str, Any], str, bool]) -> str:
    job, cache_dir, force = args
    import torch

    cpath = Path(cache_dir) / f"{job['name']}.npz"
    if cpath.exists() and not force:
        return f"cached {job['name']}"

    t0 = time.monotonic()
    model, _, at, stats = train_w7s(job, dense=True)
    wall_s = time.monotonic() - t0
    arrays: dict[str, Any] = {f"param/{k}": v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    for k in W7S_STAT_KEYS:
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
    np.savez(
        tmp,
        meta_json=np.array(json.dumps(meta)),
        lc_step=np.asarray(at, dtype=np.int64),
        lc_loss_rep=arrays["stat_loss_rep"],
        **arrays,
    )
    os.replace(tmp, cpath)
    return f"done {job['name']} ({wall_s:.1f}s, loss={stats[at[-1]]['loss_rep']:.3f}, max_src={stats[at[-1]]['max_src_upper_head']:.3f})"


def _check_w7s_prefixes(cache_dir: Path) -> dict[str, Any]:
    w1_dir = REPO / "work" / "relay_lit_controls"
    w6_dir = REPO / "work" / "relay_lit_controls_wave6"
    w7_dir = REPO / "work" / "relay_lit_controls_wave7"
    specs = [
        ("W7S-S1a_vs_LC2-l0out-lr01_at300", "W7S-S1a-lr01-stop350-600", w1_dir, "LC2-l0out-lr01", 300),
        ("W7S-S1b_vs_W7-1-lr01-stopL1_at350", "W7S-S1b-lr01-stop0-350", w7_dir, "W7-1-lr01-stopL1", 350),
        ("W7S-S2-base-stopL1-48k_vs_W7-1_at12000", "W7S-S2-base-stopL1-48k", w7_dir, "W7-1-base-stopL1", 12_000),
        ("W7S-S2-r12-24-base-48k_vs_W7-4_at12000", "W7S-S2-r12-24-base-48k", w7_dir, "W7-4-r12-24-base", 12_000),
        ("W7S-S2-r12-24-blocked-48k_vs_W7-4_at12000", "W7S-S2-r12-24-blocked-48k", w7_dir, "W7-4-r12-24-blocked", 12_000),
        ("W7S-S2-r12-18-base-48k_vs_W7-4_at12000", "W7S-S2-r12-18-base-48k", w7_dir, "W7-4-r12-18-base", 12_000),
        ("W7S-S2-r12-18-blocked-48k_vs_W7-4_at12000", "W7S-S2-r12-18-blocked-48k", w7_dir, "W7-4-r12-18-blocked", 12_000),
        ("W7S-S2-base-k200-48k_vs_W6-1B_at12000", "W7S-S2-base-k200-48k", w6_dir, "W6-1B-base-k200", 12_000),
    ]
    checks: dict[str, Any] = {}
    for label, cid_new, ref_dir, ref_cid, step_t in specs:
        max_l, max_r, n = 0.0, 0.0, 0
        for h, s in w7._seed_pairs_for("p2_24"):
            pa = cache_dir / f"{cid_new}_h{h}_s{s}.npz"
            pb = ref_dir / f"{ref_cid}_h{h}_s{s}.npz"
            if not pa.exists() or not pb.exists():
                continue
            with np.load(pa, allow_pickle=True) as da, np.load(pb, allow_pickle=True) as db:
                ma = np.where(da["lc_step"].astype(np.int64) == step_t)[0]
                mb = np.where(db["lc_step"].astype(np.int64) == step_t)[0]
                if len(ma) == 0 or len(mb) == 0:
                    continue
                ia, ib = int(ma[0]), int(mb[0])
                max_l = max(max_l, float(abs(da["stat_loss_rep"][ia] - db["stat_loss_rep"][ib])))
                max_r = max(max_r, float(abs(da["stat_r1"][ia] - db["stat_r1"][ib])))
                n += 1
        checks[label] = {"checked": n, "step": step_t, "max_loss_diff": max_l, "max_r1_diff": max_r}
    return checks


def _extract_w7s_metrics(npz_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with np.load(npz_path, allow_pickle=True) as d:
        steps = d["lc_step"].astype(np.int64)
        idx_map = {int(s): i for i, s in enumerate(steps)}

        def _val(key: str, s: int) -> float | None:
            if s in idx_map and key in d.files:
                return float(d[key][idx_map[s]])
            return None

        b0_600 = _val("stat_band_l0", 600)
        b1_600 = _val("stat_band_l1", 600)
        summary = {
            "r1_step300": _val("stat_r1", 300),
            "r1_step600": _val("stat_r1", 600),
            "r1_step1000": _val("stat_r1", 1000),
            "band_l0_step350": _val("stat_band_l0", 350),
            "band_l1_step350": _val("stat_band_l1", 350),
            "band_l0_step600": b0_600,
            "band_l1_step600": b1_600,
            "band_l0_step800": _val("stat_band_l0", 800),
            "band_l1_step800": _val("stat_band_l1", 800),
            "band_l0_step1000": _val("stat_band_l0", 1000),
            "l0_band_dom_step600": (bool(b0_600 > b1_600) if (b0_600 is not None and b1_600 is not None) else None),
            "l1_self_attn_step600": _val("stat_l1_self_attn", 600),
            "direct_l0_nll_step400": _val("stat_direct_l0_nll_delta", 400),
            "l1_write_nll_step400": _val("stat_l1_write_nll_delta", 400),
            "direct_l0_nll_end": float(d["stat_direct_l0_nll_delta"][-1]),
            "l1_write_nll_end": float(d["stat_l1_write_nll_delta"][-1]),
        }
        csteps = [int(s) for s in steps if (s <= 1500 and s % 25 == 0) or (1500 < s <= 12_000 and s % 250 == 0) or (s > 12_000 and s % 2000 == 0)]
        curve = {
            "steps": csteps,
            **{
                k: [_val(f"stat_{k}", s) for s in csteps]
                for k in ("loss_rep", "r1", "band_l0", "band_l1", "source_l1",
                          "direct_l0_nll_delta", "l1_write_nll_delta")
            },
        }
        return summary, curve


def analyze_and_save(cache_dir: Path, ic: dict[str, Any], l1a_by_cohort: dict[str, list[dict[str, Any]]],
                     wall_total: float, out_json: Path, out_r1_table: Path, out_l1a_json: Path,
                     out_curves_json: Path, workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for cid in DISPLAY_ORDER:
        sp = CELL_MAP[cid]
        for h, s in w7._seed_pairs_for(sp.seed_block):
            p = cache_dir / f"{cid}_h{h}_s{s}.npz"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}")
            paths.append(str(p))

    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(w7._classify_w7_worker, paths))

    runs: list[dict[str, Any]] = []
    curves_by_cell: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for p_str, rec in zip(paths, records):
        extra, curve = _extract_w7s_metrics(Path(p_str))
        u_sub = None
        if rec["cat"] == "U":
            u_sub = "U_unstarted" if (not math.isfinite(rec["loss_rep"]) or rec["loss_rep"] > 3.9) else "U_solo"
        rec_full = {**rec, **extra, "u_subtype": u_sub, "steps": CELL_MAP[rec["cell_id"]].steps}
        runs.append(rec_full)
        curves_by_cell[rec["cell_id"]].append(curve)

    curves_summary: dict[str, Any] = {}
    for cid in DISPLAY_ORDER:
        cs = curves_by_cell[cid]
        csteps = cs[0]["steps"]
        cobj: dict[str, Any] = {"steps": csteps, "n": len(cs)}
        for k in ("loss_rep", "r1", "band_l0", "band_l1", "source_l1", "direct_l0_nll_delta", "l1_write_nll_delta"):
            arr = np.asarray([[c[k][i] for i in range(len(csteps))] for c in cs], dtype=np.float64)
            cobj[f"{k}_med"] = [round(float(v), 5) for v in np.nanmedian(arr, axis=0)]
            cobj[f"{k}_q25"] = [round(float(v), 5) for v in np.nanpercentile(arr, 25, axis=0)]
            cobj[f"{k}_q75"] = [round(float(v), 5) for v in np.nanpercentile(arr, 75, axis=0)]
        curves_summary[cid] = cobj

    prefix_checks = _check_w7s_prefixes(cache_dir)
    l1a_summary = _summarize_l1_accounting(l1a_by_cohort)

    w1_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_results.json").read_text())
    w6_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave6_results.json").read_text())
    w7_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_results.json").read_text())

    def _ref_bt(d: dict[str, Any], cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in d["runs"] if r["cell_id"] == cid}

    def _ref_r(d: dict[str, Any], cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in d["runs"] if r["cell_id"] == cid}

    by_cell: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for r in runs:
        by_cell[r["cell_id"]].append(r)

    cells_summary: dict[str, Any] = {}
    r1_table_rows: list[dict[str, Any]] = []
    for cid in DISPLAY_ORDER:
        cr = sorted(by_cell[cid], key=lambda x: (x["n_head"], x["seed"]))
        bt_flags = [bool(r["is_bt"]) for r in cr]
        cats = Counter(r["cat"] for r in cr)
        t12 = [
            sum(r["loss_rep"] < lt and r["deep_decoy_over_clean"] >= dt for r in cr)
            for lt in (0.25, 0.30, 0.35, 0.50)
            for dt in (0.85, 0.90, 0.95)
        ]
        for r, is_bt in zip(cr, bt_flags):
            r1_table_rows.append({
                "name": r["name"], "cell_id": cid, "group": CELL_MAP[cid].group,
                "n_head": int(r["n_head"]), "seed": int(r["seed"]), "is_bt": is_bt, "cat": r["cat"],
                "u_subtype": r["u_subtype"], "relay_delta": int(r["relay_delta"]),
                "loss_rep": float(r["loss_rep"]), "deep_decoy_over_clean": float(r["deep_decoy_over_clean"]),
                "r1_step600": r["r1_step600"], "band_l0_step350": r["band_l0_step350"],
                "band_l1_step350": r["band_l1_step350"], "band_l0_step600": r["band_l0_step600"],
                "band_l1_step600": r["band_l1_step600"], "band_l0_step800": r["band_l0_step800"],
                "band_l1_step800": r["band_l1_step800"], "band_l0_step1000": r["band_l0_step1000"],
                "direct_l0_nll_end": r["direct_l0_nll_end"], "l1_write_nll_end": r["l1_write_nll_end"],
            })
        b0_600s = [r["band_l0_step600"] for r in cr if r.get("band_l0_step600") is not None]
        cells_summary[cid] = {
            "group": CELL_MAP[cid].group,
            "n": len(cr),
            "bt_all": sum(bt_flags),
            "bt_h2": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 2),
            "bt_h4": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 4),
            "cats": {k: cats.get(k, 0) for k in ("T_beh", "R", "U", "S", "M")},
            "u_solo": sum(r["u_subtype"] == "U_solo" for r in cr),
            "u_unstarted": sum(r["u_subtype"] == "U_unstarted" for r in cr),
            "loss_lt_2": sum(math.isfinite(r["loss_rep"]) and r["loss_rep"] < 2.0 for r in cr),
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy_ratio": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_band_l0_step600": float(np.median(b0_600s)) if b0_600s else None,
            "med_band_l1_step600": float(np.median([r["band_l1_step600"] for r in cr if r.get("band_l1_step600") is not None])),
            "l0_band_dom_step600": sum(1 for r in cr if r.get("l0_band_dom_step600")),
            "med_direct_l0_nll_end": float(np.median([r["direct_l0_nll_end"] for r in cr])),
            "med_l1_write_nll_end": float(np.median([r["l1_write_nll_end"] for r in cr])),
            "thresh12_range": [min(t12), max(t12)],
            "note": CELL_MAP[cid].note,
        }

    def _bt_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell[cid]}

    def _r_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in by_cell[cid]}

    k24 = sorted(_bt_map("W7S-S1a-lr01-stop350-600").keys())
    ref_lr01_bt = _ref_bt(w1_res, "LC2-l0out-lr01")
    ref_rope_bt = _ref_bt(w7_res, "W7-5-rope-1e3")
    ref_rope_r = _ref_r(w7_res, "W7-5-rope-1e3")

    contrasts = {
        "S1a_stop350_600_vs_lr01_bt": w6._mcnemar_exact([ref_lr01_bt[k] for k in k24], [_bt_map("W7S-S1a-lr01-stop350-600")[k] for k in k24]),
        "S1b_stop0_350_vs_lr01_bt": w6._mcnemar_exact([ref_lr01_bt[k] for k in k24], [_bt_map("W7S-S1b-lr01-stop0-350")[k] for k in k24]),
        "S2_r12_24_blk_48k_vs_12k_bt": w6._mcnemar_exact([_ref_bt(w7_res, "W7-4-r12-24-blocked")[k] for k in k24], [_bt_map("W7S-S2-r12-24-blocked-48k")[k] for k in k24]),
        "S2_base_stopL1_48k_vs_12k_relay": w6._mcnemar_exact([_ref_r(w7_res, "W7-1-base-stopL1")[k] for k in k24], [_r_map("W7S-S2-base-stopL1-48k")[k] for k in k24]),
        "S2_r12_24_base_48k_vs_12k_relay": w6._mcnemar_exact([_ref_r(w7_res, "W7-4-r12-24-base")[k] for k in k24], [_r_map("W7S-S2-r12-24-base-48k")[k] for k in k24]),
        "S2_base_k200_48k_vs_12k_relay": w6._mcnemar_exact([_ref_r(w6_res, "W6-1B-base-k200")[k] for k in k24], [_r_map("W7S-S2-base-k200-48k")[k] for k in k24]),
        "S4_rope_blocked_vs_rope_base_bt": w6._mcnemar_exact([ref_rope_bt[k] for k in k24], [_bt_map("W7S-S4-rope-1e3-blocked")[k] for k in k24]),
        "S4_rope_blocked_vs_rope_base_relay": w6._mcnemar_exact([ref_rope_r[k] for k in k24], [_r_map("W7S-S4-rope-1e3-blocked")[k] for k in k24]),
    }

    payload = {
        "meta": {
            "spec": "docs/results/relay_lit_controls_wave7_supp_spec.md",
            "host": platform.node(),
            "n_full_runs": len(runs),
            "n_l1_acct_cohorts": len(l1a_summary),
            "wall_total_s": round(wall_total, 2),
        },
        "integrity_checks": ic,
        "prefix_checks": prefix_checks,
        "cells": cells_summary,
        "contrasts": contrasts,
        "l1_accounting_overview": {
            cname: {"n_seeds": g["n_seeds"], "max_split_err": g["max_split_err"], "windows": g["windows"]}
            for cname, g in l1a_summary.items()
        },
        "runs": runs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_r1_table.write_text(json.dumps(r1_table_rows, indent=2), encoding="utf-8")
    out_l1a_json.write_text(json.dumps(l1a_summary, indent=1), encoding="utf-8")
    out_curves_json.write_text(json.dumps(curves_summary, indent=1), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=84)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "work" / "relay_lit_controls_wave7_supp")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_supp_results.json")
    ap.add_argument("--out-r1-table", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_supp_r1_600_table.json")
    ap.add_argument("--out-l1a-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_supp_l1_accounting.json")
    ap.add_argument("--out-curves-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_supp_early_curves_summary.json")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ic = verify_ic_w7s()
    print("IC-W7S.1..4 PASSED:", json.dumps(ic, indent=2), flush=True)
    if args.check_only:
        return

    # Schedule longest-first: 48k S2 cells first, then 12k S1/S3/S4
    sched_cells = sorted(W7S_CELLS, key=lambda c: (-c.steps, c.cell_id))
    all_jobs = [make_job(sp, s, h) for sp in sched_cells for h, s in w7._seed_pairs_for(sp.seed_block)]

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    l1a_cache = args.cache_dir / "l1_accounting_5cohorts.json"

    if not args.analyze_only:
        print(f"Launching {len(all_jobs)} Wave-7 Supplement full runs on {args.jobs} workers -> {args.cache_dir}", flush=True)
        work = [(j, str(args.cache_dir), args.force) for j in all_jobs]
        with Pool(processes=args.jobs) as pool:
            for idx, msg in enumerate(pool.imap_unordered(run_one, work), 1):
                if idx % 24 == 0 or idx == len(all_jobs):
                    print(f"  [{idx:3d}/{len(all_jobs)}] ({time.perf_counter() - t0:.1f}s) {msg}", flush=True)

        l1_tasks = []
        for cname, sp in _build_l1_accounting_cohorts():
            for h, s in w7._seed_pairs_for(sp.seed_block):
                j = make_job(sp, s, h, steps_override=800, name_override=f"{cname}_h{h}_s{s}")
                j["cell_id"] = cname
                l1_tasks.append((j, 800))
        print(f"Running {len(l1_tasks)} formal 24-seed Layer-1 band-accounting replays (5 cohorts, 800 steps)...", flush=True)
        with Pool(processes=min(args.jobs, len(l1_tasks))) as pool:
            l1_flat = list(pool.map(run_l1_accounting_one, l1_tasks))
        l1a_by_cohort: dict[str, list[dict[str, Any]]] = {}
        for rec in l1_flat:
            l1a_by_cohort.setdefault(rec["cohort"], []).append(rec)
        for k in l1a_by_cohort:
            l1a_by_cohort[k].sort(key=lambda r: (r["n_head"], r["seed"]))
        l1a_cache.write_text(json.dumps(l1a_by_cohort), encoding="utf-8")
        print(f"  All 5 Layer-1 accounting cohorts done ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        l1a_by_cohort = json.loads(l1a_cache.read_text(encoding="utf-8"))

    payload = analyze_and_save(
        args.cache_dir, ic, l1a_by_cohort, time.perf_counter() - t0,
        args.out_json, args.out_r1_table, args.out_l1a_json, args.out_curves_json,
        workers=min(32, args.jobs),
    )

    print("\n=== Wave 7 Supplement Summary (11 Cells, 264 Runs) ===", flush=True)
    for cid in DISPLAY_ORDER:
        c = payload["cells"][cid]
        print(
            f"{cid:28s} [{c['group']}]: {c['bt_all']:2d}/{c['n']} (2h={c['bt_h2']:2d}, 4h={c['bt_h4']:2d}) "
            f"cats={c['cats']} (solo={c['u_solo']}, unst={c['u_unstarted']}) med_loss={c['med_loss_rep']:.3f} "
            f"bL0@600={c['med_band_l0_step600']:.3f} bL1@600={c['med_band_l1_step600']:.3f} t12={c['thresh12_range']}",
            flush=True,
        )
    print("\n=== L1 Band Accounting Overview (200-350) ===", flush=True)
    for cname, g in payload["l1_accounting_overview"].items():
        w = g["windows"].get("200-350")
        if not w:
            continue
        print(
            f"  {cname:22s}: act={w['med_actual']:+.3f} acc={w['med_accounted']:+.3f} cl={w['med_closure']} "
            f"own={w['med_l1pat_own']:+.3f} ({w['l1pat_own_pos']}/24) viaL0={w['med_via_l0_to_l1_all']:+.3f} ({w['via_l0_to_l1_pos']}/24) "
            f"dir={w['med_direct_all']:+.3f}",
            flush=True,
        )
    print("Prefix checks:", json.dumps(payload["prefix_checks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
