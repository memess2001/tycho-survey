"""Wave 7 of Relay Mechanistic Controls (W7-1..W7-8: 26 cells = 672 full runs + 25-cohort closed accounting + 2A 4k counterfactual).

Self-registration spec: ``docs/results/relay_lit_controls_wave7_spec.md``
Advisor plans: ``notes/relay_mechanism_followup_plan_2026-12-09.md`` (abf7604/0281a1f) and
``notes/relay_review_of_wave3_to_wave6_checks_2026-12-09.md`` §6 (eabca63).

Groups (26 full cells = 672 runs):
  - W7-1 (2x24=48):  Forward-invariant stop-gradient at Layer-1 input [0, 600) on LC2-l0out-lr01 & M1-base (replaces 2E)
  - W7-2 (2x48=96):  Fresh-seed (1072..1119) replication of LC2-l0out-lr01 k=4 & M1-base k=0.25 [0, 1000)
  - W7-3 (4x24=96):  Late-stage 2x3 completion (M1 det->blk, blk->std, blk->det; M2b blk->std)
  - W7-4 (10x24=240): rep_min/rep_max sweep {(8,32),(16,32),(24,32),(12,24),(12,18)} x {base, blocked}
  - W7-5 (1x24=24):  2L RoPE+MLP AdamW 1e-3 baseline
  - W7-6 (1x24=24):  4L abs-pos 24k steps, Layer-0 direct path blocked (h4 - d0 before ln_f)
  - W7-7 (5x24=120): Per-seed stability (1e-7 init noise) on base, lr01, detach-early, win0300, l1-lr2
  - W7-8 (1x24=24):  M2b detach-early extended 2x to 24k steps (bit-exact 12k prefix vs W6)
Plus:
  - 25 cohorts of exact per-step closed first-order band accounting (steps=800, ~1.00 closure, RoPE-aware, per-layer NLL removal)
  - 3x24 extended 4,000-step counterfactual direct-pull diagnostic for 2A (M1-base, detach, detach-early).

Longest-first scheduling on 84 cores: 4L 24k -> M2b 24k -> M2b 12k -> 2L d=64 12k.
Cache directory: ``work/relay_lit_controls_wave7/`` (strictly isolated, atomic .tmp.npz writes).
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
w5 = _load_mod("relay_lit_controls_wave5", "relay_lit_controls_wave5.py")
w6 = _load_mod("relay_lit_controls_wave6", "relay_lit_controls_wave6.py")
rc = lc.rc
p2 = lc.p2
an = lc.an

SEEDS_P2_H2 = lc.SEEDS_H2               # 1048..1059
SEEDS_P2_H4 = lc.SEEDS_H4               # 1060..1071
SEEDS_1A_H2 = tuple(range(1072, 1096))  # 1072..1095
SEEDS_1A_H4 = tuple(range(1096, 1120))  # 1096..1119
SEEDS_P1_H2 = tuple(range(1000, 1012))  # 1000..1011
SEEDS_P1_H4 = tuple(range(1012, 1024))  # 1012..1023

W7_STAT_KEYS = tuple(w5.ALL_STAT_KEYS) + ("l1_write_nll_delta",)


@dataclass(frozen=True)
class W7Cell:
    cell_id: str
    group: str
    seed_block: str = "p2_24"          # "p2_24" | "fresh_48" | "p1_24"
    steps: int = 12_000
    n_layer: int = 2
    d_model: int = 64
    use_rope: bool = False
    attn_only: bool = False
    rep_min: int = 12
    rep_max: int = 32
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.1
    warmup_steps: int = 200
    target_scope: str = "none"         # "none" | "l0_out" | "l1_all"
    lr_mult: float = 1.0
    win_start: int | None = None
    win_end: int | None = None
    # Two-stage forward/backward direct-path schedule: mode_early for step < switch_step, mode_late for step >= switch_step
    # Modes: "standard" | "blocked" | "detach" | "scale_k" | "stop_l1_in"
    mode_early: str = "standard"
    mode_late: str = "standard"
    switch_step: int = 1000
    direct_k: float = 1.0
    init_noise_std: float = 0.0
    l0_out_scale: float | None = None  # only for closed-accounting replay of M1-both05
    note: str = ""


WAVE7_CELLS: list[W7Cell] = [
    # W7-1: Forward-invariant stop-gradient at Layer-1 input [0, 600) (replaces 2E)
    W7Cell("W7-1-lr01-stopL1", "W7-1", target_scope="l0_out", lr_mult=0.10,
           mode_early="stop_l1_in", mode_late="standard", switch_step=600,
           note="LC2-l0out-lr01 + stop-grad on d entering Layer 1 for step in [0,600)"),
    W7Cell("W7-1-base-stopL1", "W7-1",
           mode_early="stop_l1_in", mode_late="standard", switch_step=600,
           note="M1-base + stop-grad on d entering Layer 1 for step in [0,600) (control)"),

    # W7-2: Fresh 48-seed replication (1072..1119) of cleanest forward-invariant 1B arms
    W7Cell("W7-2-lr01-k400", "W7-2", seed_block="fresh_48", target_scope="l0_out", lr_mult=0.10,
           mode_early="scale_k", mode_late="standard", switch_step=1000, direct_k=4.0,
           note="LC2-l0out-lr01 + direct grad x4.0 on [0,1000), 48 fresh seeds"),
    W7Cell("W7-2-base-k025", "W7-2", seed_block="fresh_48",
           mode_early="scale_k", mode_late="standard", switch_step=1000, direct_k=0.25,
           note="M1-base + direct grad x0.25 on [0,1000), 48 fresh seeds"),

    # W7-3 (2A): Late-stage 2x3 completion on M1 + M2b blocked->standard
    W7Cell("W7-3-M1-det-blk", "W7-3", mode_early="detach", mode_late="blocked", switch_step=1000,
           note="M1: detach [0,1000) -> blocked [1000,12000) (eval blocked)"),
    W7Cell("W7-3-M1-blk-std", "W7-3", mode_early="blocked", mode_late="standard", switch_step=1000,
           note="M1: blocked [0,1000) -> standard [1000,12000) (standard Transformer at inference!)"),
    W7Cell("W7-3-M1-blk-det", "W7-3", mode_early="blocked", mode_late="detach", switch_step=1000,
           note="M1: blocked [0,1000) -> detach [1000,12000) (eval standard)"),
    W7Cell("W7-3-M2b-blk-std", "W7-3", d_model=128, lr=5e-4,
           mode_early="blocked", mode_late="standard", switch_step=1000,
           note="M2b d=128: blocked [0,1000) -> standard [1000,12000)"),

    # W7-4 (2D): rep_min / rep_max sweep on M1 (base & blocked)
    W7Cell("W7-4-r8-32-base", "W7-4", rep_min=8, rep_max=32, note="M1 rep_min=8, rep_max=32 base"),
    W7Cell("W7-4-r8-32-blocked", "W7-4", rep_min=8, rep_max=32, mode_early="blocked", mode_late="blocked",
           note="M1 rep_min=8, rep_max=32 blocked"),
    W7Cell("W7-4-r16-32-base", "W7-4", rep_min=16, rep_max=32, note="M1 rep_min=16, rep_max=32 base"),
    W7Cell("W7-4-r16-32-blocked", "W7-4", rep_min=16, rep_max=32, mode_early="blocked", mode_late="blocked",
           note="M1 rep_min=16, rep_max=32 blocked"),
    W7Cell("W7-4-r24-32-base", "W7-4", rep_min=24, rep_max=32, note="M1 rep_min=24, rep_max=32 base"),
    W7Cell("W7-4-r24-32-blocked", "W7-4", rep_min=24, rep_max=32, mode_early="blocked", mode_late="blocked",
           note="M1 rep_min=24, rep_max=32 blocked"),
    W7Cell("W7-4-r12-24-base", "W7-4", rep_min=12, rep_max=24, note="M1 rep_min=12, rep_max=24 base"),
    W7Cell("W7-4-r12-24-blocked", "W7-4", rep_min=12, rep_max=24, mode_early="blocked", mode_late="blocked",
           note="M1 rep_min=12, rep_max=24 blocked"),
    W7Cell("W7-4-r12-18-base", "W7-4", rep_min=12, rep_max=18, note="M1 rep_min=12, rep_max=18 base"),
    W7Cell("W7-4-r12-18-blocked", "W7-4", rep_min=12, rep_max=18, mode_early="blocked", mode_late="blocked",
           note="M1 rep_min=12, rep_max=18 blocked"),

    # W7-5 (3A): 2L RoPE+MLP AdamW 1e-3 baseline
    W7Cell("W7-5-rope-1e3", "W7-5", use_rope=True, note="2L RoPE+MLP AdamW 1e-3 warmup 200"),

    # W7-6 (3B): 4L abs-pos 24k, Layer-0 direct path blocked (h4 - d0 before ln_f)
    W7Cell("W7-6-4L-blocked", "W7-6", n_layer=4, steps=24_000, mode_early="blocked", mode_late="blocked",
           note="4L abs-pos 24k, Layer-0 direct path subtracted before ln_f"),

    # W7-7 (3C): Per-seed perturbation stability (N(0, 1e-7^2) init noise)
    W7Cell("W7-7-stab-base", "W7-7", init_noise_std=1e-7, note="M1-base + 1e-7 init noise"),
    W7Cell("W7-7-stab-lr01", "W7-7", target_scope="l0_out", lr_mult=0.10, init_noise_std=1e-7,
           note="LC2-l0out-lr01 + 1e-7 init noise"),
    W7Cell("W7-7-stab-detach-early", "W7-7", mode_early="detach", mode_late="standard", switch_step=1000,
           init_noise_std=1e-7, note="W5-direct-detach-early + 1e-7 init noise"),
    W7Cell("W7-7-stab-win0300", "W7-7", target_scope="l0_out", lr_mult=0.10, win_start=0, win_end=300,
           init_noise_std=1e-7, note="W4-win-0-300 + 1e-7 init noise"),
    W7Cell("W7-7-stab-l1-lr2", "W7-7", target_scope="l1_all", lr_mult=2.0, init_noise_std=1e-7,
           note="W5-l1-lr2 + 1e-7 init noise"),

    # W7-8: M2b detach-early extended 2x to 24k steps
    W7Cell("W7-8-M2b-de-24k", "W7-8", d_model=128, lr=5e-4, steps=24_000,
           mode_early="detach", mode_late="standard", switch_step=1000,
           note="M2b d=128 detach-early extended 2x to 24k steps (bit-exact 12k prefix)"),
]

DISPLAY_ORDER = [c.cell_id for c in WAVE7_CELLS]
CELL_MAP = {c.cell_id: c for c in WAVE7_CELLS}


def _seed_pairs_for(seed_block: str) -> list[tuple[int, int]]:
    return w6._seed_pairs_for(seed_block)


def _w7_measure_steps(steps: int) -> list[int]:
    base = set(rc.measure_steps(steps))
    early = set(range(0, min(steps, 1500) + 1, 25))
    late = set(range(1750, steps + 1, 250)) if steps >= 1750 else set()
    return sorted(base | early | late)


def install_w7_forward(model, mode_fn, k_fn) -> None:
    """Instance-level forward supporting standard, blocked, detach, scale_k, and stop_l1_in (2L & 4L)."""
    import torch

    def forward(self, idx, return_hidden=False):
        T = idx.shape[-1]
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len={self.max_len}")
        h0 = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = self.causal_mask[:T, :T]
        h1 = self.blocks[0](h0, mask)
        m = mode_fn()
        if m == "stop_l1_in":
            assert len(self.blocks) == 2, "stop_l1_in is defined for 2-layer models"
            # Mathematically identical Jacobian to x_in = h0 + d.detach(), h = (h0 + d) + a1 + m1,
            # while avoiding 1-ULP float32 cancellation in h0 + (h1 - h0) so forward is bit-exact 0.0 vs standard.
            x_in = h1.detach() + (h0 - h0.detach())
            b1 = self.blocks[1]
            a1 = b1.attn(b1.ln1(x_in), mask)
            if b1.mlp is not None:
                m1 = b1.mlp(b1.ln2(x_in + a1))
                h = (h1 + a1) + m1
            else:
                h = h1 + a1
            states = [h0, h1, h]
            logits = self.head(self.ln_f(h))
            return (logits, states) if return_hidden else logits

        h = h1
        states = [h0, h1]
        for block in self.blocks[1:]:
            h = block(h, mask)
            states.append(h)
        if m == "blocked":
            d = h1 - h0
            logits = self.head(self.ln_f(h - d))
        elif m == "detach":
            d = h1 - h0
            logits = self.head(self.ln_f(h - d + d.detach()))
        elif m == "scale_k":
            k = float(k_fn())
            d = h1 - h0
            logits = self.head(self.ln_f(h + (k - 1.0) * (d - d.detach())))
        else:
            logits = self.head(self.ln_f(h))
        return (logits, states) if return_hidden else logits

    model.forward = types.MethodType(forward, model)


def measure_stats_w7(model, task, *, eval_blocked: bool = False) -> dict[str, float]:
    """All standard p2.measure_stats plus leakage & per-layer readout removal losses (works for 2L, 4L, RoPE, attn_only)."""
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

        b1.attn.record = []
        try:
            a1 = b1.attn(b1.ln1(h1), cmask)
            att1 = b1.attn.record[0].numpy()
        finally:
            b1.attn.record = None

        l1_self_attn = float(att1[bi, :, ti, ti].mean())

        if b1.mlp is not None:
            mlp1_full = b1.mlp(b1.ln2(h1 + a1))
            mlp1_nod = b1.mlp(b1.ln2(h0 + a1))
            h2 = h1 + a1 + mlp1_full
            num = float(torch.sqrt(((mlp1_full[rep_t] - mlp1_nod[rep_t]) ** 2).mean()))
            den = float(torch.sqrt((mlp1_full[rep_t] ** 2).mean()))
            leak_mlp1_rms = num / max(den, 1e-12)
        else:
            mlp1_full = None
            mlp1_nod = None
            h2 = h1 + a1
            leak_mlp1_rms = 0.0

        d1 = h2 - h1
        h_final = h2
        for blk in model.blocks[2:]:
            h_final = blk(h_final, cmask)

        def _rep_nll(h_state) -> float:
            logp = model.head(model.ln_f(h_state)).log_softmax(dim=-1)
            nll = -logp.gather(-1, y[..., None])[..., 0].double()
            return float(nll[rep_t].mean())

        nll_full = _rep_nll(h_final)
        nll_nod = _rep_nll(h_final - d)
        direct_l0_nll_delta = nll_nod - nll_full

        h_eval = (h_final - d) if eval_blocked else h_final
        nll_eval = nll_nod if eval_blocked else nll_full
        l1_write_nll_delta = _rep_nll(h_eval - d1) - nll_eval

        if mlp1_full is not None and len(model.blocks) == 2:
            leak_l1_nll_delta = _rep_nll(h_eval - mlp1_full + mlp1_nod) - nll_eval
        else:
            leak_l1_nll_delta = 0.0

    out["l1_self_attn"] = l1_self_attn
    out["leak_mlp1_rms"] = leak_mlp1_rms
    out["leak_l1_nll_delta"] = leak_l1_nll_delta
    out["direct_l0_nll_delta"] = direct_l0_nll_delta
    out["l1_write_nll_delta"] = l1_write_nll_delta
    return out


def make_job(sp: W7Cell, seed: int, n_head: int, *, steps_override: int | None = None,
             name_override: str | None = None, switch_override: int | None = None) -> dict[str, Any]:
    steps = int(steps_override if steps_override is not None else sp.steps)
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
            "p_repeat": 1.0,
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
        "win_start": sp.win_start,
        "win_end": sp.win_end,
        "mode_early": sp.mode_early,
        "mode_late": sp.mode_late,
        "switch_step": int(switch_override if switch_override is not None else sp.switch_step),
        "direct_k": sp.direct_k,
        "init_noise_std": sp.init_noise_std,
        "l0_out_scale": sp.l0_out_scale,
    }


def _apply_init_noise(model, seed: int, std: float) -> None:
    import torch
    from tycho.tasks.base import torch_generator

    if std <= 0.0:
        return
    g = torch_generator(seed, "perturb_1e7")
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * std)


def train_w7(job: dict[str, Any], *, dense: bool = True):
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    steps = int(job["train"]["steps"])
    at = _w7_measure_steps(steps) if dense else rc.measure_steps(steps)
    at_set = set(at)

    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    if job.get("use_rope"):
        p2.patch_model_for_rope(model)
    _apply_init_noise(model, int(job["seed"]), float(job.get("init_noise_std", 0.0)))

    mode_early = str(job.get("mode_early", "standard"))
    mode_late = str(job.get("mode_late", "standard"))
    switch_step = int(job.get("switch_step", 1000))
    direct_k = float(job.get("direct_k", 1.0))

    active_mode = ["standard"]
    active_k = [1.0]
    if mode_early != "standard" or mode_late != "standard":
        install_w7_forward(model, lambda: active_mode[0], lambda: active_k[0])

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
    else:
        tgt_idxs = [i for i, (n, _) in enumerate(named_params) if w4._matches_scope(n, scope)]
        rest_idxs = [i for i, (n, _) in enumerate(named_params) if not w4._matches_scope(n, scope)]
        opt_rest = LeanOptimizer([params[i] for i in rest_idxs], tc)
        opt_tgt = LeanOptimizer([params[i] for i in tgt_idxs], tc)

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    stats: dict[int, dict[str, float]] = {}

    for step in range(steps + 1):
        cur_m = mode_early if step < switch_step else mode_late
        eval_blk = (cur_m == "blocked")
        if step in at_set:
            active_mode[0] = "blocked" if eval_blk else "standard"
            active_k[0] = 1.0
            model.eval()
            stats[step] = measure_stats_w7(model, task, eval_blocked=eval_blk)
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
            in_win = (win_start is None and win_end is None) or (int(win_start) <= step < int(win_end))
            mult = lr_mult if in_win else 1.0
            opt_rest.step([all_grads[i] for i in rest_idxs], step_lr)
            opt_tgt.step([all_grads[i] for i in tgt_idxs], step_lr * mult)

    final_blk = (mode_late == "blocked")
    active_mode[0] = "blocked" if final_blk else "standard"
    active_k[0] = 1.0
    model.eval()
    return model, task, at, stats


# ---------------------------------------------------------------------------- Closed First-Order Band Accounting (All 25 Cohorts!)
def _band_mask(task, rep: np.ndarray, T: int):
    import torch

    bi, ti = np.nonzero(rep)
    om = np.zeros((len(bi), T), dtype=np.float32)
    for d in range(task.rep_min - 1, task.rep_max):
        ok = ti >= d
        om[ok, ti[ok] - d] = 1.0
    return torch.as_tensor(bi), torch.as_tensor(ti), torch.as_tensor(om)


def _band_of(block, h_in, cmask, bi, ti, om, rope_cs=None):
    """Differentiable mean attention mass of `block` on [rep_min-1, rep_max-1], RoPE-aware when rope_cs is provided."""
    attn = block.attn
    x_in = block.ln1(h_in)
    B, T, C = x_in.shape
    q, k, _ = attn.qkv(x_in).split(C, dim=-1)
    q = q.reshape(B, T, attn.n_head, attn.d_head).transpose(1, 2)
    k = k.reshape(B, T, attn.n_head, attn.d_head).transpose(1, 2)
    if rope_cs is not None:
        cos, sin = rope_cs
        q = p2.apply_rope(q, cos, sin)
        k = p2.apply_rope(k, cos, sin)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
    att = att.masked_fill(~cmask, float("-inf")).softmax(dim=-1)
    return (att[bi, :, ti, :] * om[:, None, :]).sum(dim=-1).mean()


def run_closed_accounting_one(args: tuple[dict[str, Any], int, int]) -> dict[str, Any]:
    """Exact per-step closed first-order account of band_l0 (adapted from relay_band_accounting.py to all 25 cohorts)."""
    job, steps, every = args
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
    use_rope = bool(job.get("use_rope", False))
    if use_rope:
        p2.patch_model_for_rope(model)
        rope_cs = p2.rope_cos_sin(model.max_len, model.blocks[0].attn.d_head)
    else:
        rope_cs = None

    # Optional M1-both05 Layer-0 output scaling (exact same wrapping as p2.train_p2!)
    l0_scale = job.get("l0_out_scale")
    if l0_scale is not None:
        fac = float(l0_scale)
        a0 = model.blocks[0].attn
        ia0 = a0.forward
        a0.forward = (lambda x, mask, ia0=ia0, fac=fac: fac * ia0(x, mask))
        if model.blocks[0].mlp is not None:
            m0 = model.blocks[0].mlp
            im0 = m0.forward
            m0.forward = (lambda x, im0=im0, fac=fac: fac * im0(x))

    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    index = {n: i for i, (n, _) in enumerate(named)}

    scope = str(job.get("target_scope", "none"))
    lr_mult = float(job.get("lr_mult", 1.0))
    win_start = job.get("win_start")
    win_end = job.get("win_end")
    mode_early = str(job.get("mode_early", "standard"))
    switch_step = int(job.get("switch_step", 1000))
    direct_k = float(job.get("direct_k", 1.0))

    if scope == "none" or lr_mult == 1.0:
        opt_rest = LeanOptimizer(params, tc)
        opt_tgt = None
        tgt_idxs: list[int] = []
        rest_idxs = list(range(len(params)))
        where = {i: (opt_rest, i) for i in range(len(params))}
    else:
        tgt_idxs = [i for i, (n, _) in enumerate(named) if w4._matches_scope(n, scope)]
        rest_idxs = [i for i, (n, _) in enumerate(named) if not w4._matches_scope(n, scope)]
        opt_rest = LeanOptimizer([params[i] for i in rest_idxs], tc)
        opt_tgt = LeanOptimizer([params[i] for i in tgt_idxs], tc)
        where = {}
        for loc, gi in enumerate(rest_idxs):
            where[gi] = (opt_rest, loc)
        for loc, gi in enumerate(tgt_idxs):
            where[gi] = (opt_tgt, loc)

    # Tracked parameters influencing band_l0: tok (+ pos if learned) + blocks.0.{ln1, attn.qkv}
    emb_names = ["tok.weight"] if use_rope else ["tok.weight", "pos.weight"]
    emb_tags = ("tok",) if use_rope else ("tok", "pos")
    att_names = ["blocks.0.ln1.weight", "blocks.0.ln1.bias", "blocks.0.attn.qkv.weight", "blocks.0.attn.qkv.bias"]
    emb = [params[index[n]] for n in emb_names]
    att = [params[index[n]] for n in att_names]
    tracked = emb + att
    tracked_idx = [index[n] for n in emb_names + att_names]
    # Note: none of tracked_idx are in l0_out scope (attn.proj/mlp.2), so all run at 1.0 * lr!

    PATHS_EMB = ("identity", "l0_direct", "l1_only", "l0_then_l1")
    PATHS_ATT = ("l0_direct", "via_l1")
    m_emb = {p: [torch.zeros_like(t) for t in emb] for p in PATHS_EMB}
    m_att = {p: [torch.zeros_like(t) for t in att] for p in PATHS_ATT}
    beta1, beta2 = float(tc.beta1), float(tc.beta2)

    pr = task._probe
    xp, yp, rep = pr["x"], pr["y"], pr["rep"].numpy()
    Tp = xp.shape[1]
    cmask = model.causal_mask[:Tp, :Tp]
    bi, ti, om = _band_mask(task, rep, Tp)
    b0, b1 = model.blocks[0], model.blocks[1]
    pos_idx = torch.arange(Tp)

    def band0_and_grad():
        h0 = model.tok(xp) + model.pos(pos_idx)
        band = _band_of(b0, h0, cmask, bi, ti, om, rope_cs=rope_cs)
        return float(band.detach()), [g.detach() for g in torch.autograd.grad(band, tracked)]

    def readout_probe():
        with torch.no_grad():
            h0 = model.tok(xp) + model.pos(pos_idx)
            h1 = b0(h0, cmask)
            d = h1 - h0
            h2 = b1(h1, cmask)
            band1 = float(_band_of(b1, h1, cmask, bi, ti, om, rope_cs=rope_cs))

            def rep_nll(res):
                lp = model.head(model.ln_f(res)).log_softmax(-1)
                return float(-lp[bi, ti, yp[bi, ti]].double().mean())

            nll_full = rep_nll(h2)
            nll_no_l0 = rep_nll(h2 - d)
            nll_no_l1 = rep_nll(h1)
            # Also compute r1 cleanly
            y0 = b0.attn(b0.ln1(h0), cmask)
            rms_emb = float(torch.sqrt((h0[pr["rep"]] ** 2).mean()))
            rms_y0 = float(torch.sqrt((y0[pr["rep"]] ** 2).mean()))
            return {
                "band_l1": band1,
                "loss_rep": nll_full,
                "r1": rms_y0 / rms_emb if rms_emb > 0 else float("nan"),
                "nll_gain_l0_direct": nll_no_l0 - nll_full,
                "nll_gain_l1": nll_no_l1 - nll_full,
            }

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    keys = ([f"{e}/{p}" for e in emb_tags for p in PATHS_EMB] + [f"att/{p}" for p in PATHS_ATT]
            + [f"{e}/wd" for e in emb_tags] + ["att/wd"])
    per_step = {k: np.zeros(steps, dtype=np.float64) for k in keys}
    band_series = np.zeros(steps + 1, dtype=np.float64)
    probes: list[dict[str, Any]] = []
    max_split_err = 0.0

    band_now, u = band0_and_grad()
    band_series[0] = band_now

    for step in range(steps):
        if step % every == 0:
            probes.append({"step": step, "band_l0": band_now, **readout_probe()})

        x, y = task.sample_batch(tc.batch_size, gen)
        Tb = x.shape[-1]
        mask = model.causal_mask[:Tb, :Tb]
        h0 = model.tok(x) + model.pos(torch.arange(Tb))
        h1 = b0(h0, mask)
        d = h1 - h0

        cur_m = mode_early if step < switch_step else "standard"
        if cur_m == "stop_l1_in":
            x_in = h1.detach() + (h0 - h0.detach())
            a1 = b1.attn(b1.ln1(x_in), mask)
            if b1.mlp is not None:
                m1 = b1.mlp(b1.ln2(x_in + a1))
                h2 = (h1 + a1) + m1
            else:
                h2 = h1 + a1
            z = h2
            k_eff = 1.0
        elif cur_m == "scale_k":
            h2 = b1(h1, mask)
            k_eff = direct_k
            z = h2 + (k_eff - 1.0) * (d - d.detach())
        else:
            h2 = b1(h1, mask)
            z = h2
            k_eff = 1.0

        loss = task.loss(model.head(model.ln_f(z)), y)
        grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
        g_z = torch.autograd.grad(loss, z, retain_graph=True)[0]
        g_dir_out = k_eff * g_z
        if cur_m == "stop_l1_in":
            # Layer 1 reads h0 + d.detach(), so g_l1_into_d == 0; g_l1_into_h0 = grad(loss, x_in) - 0 (x_in feeds b1 only)
            g_x_in = torch.autograd.grad(loss, x_in, retain_graph=True)[0]
            ga_dir = torch.autograd.grad(d, att, grad_outputs=g_dir_out, retain_graph=True)
            ge_id = torch.autograd.grad(h0, emb, grad_outputs=g_z, retain_graph=True)
            ge_dir = torch.autograd.grad(d, emb, grad_outputs=g_dir_out, retain_graph=True)
            ge_l1 = torch.autograd.grad(h0, emb, grad_outputs=g_x_in, retain_graph=True)
            tot_att = [grads[index[n]] for n in att_names]
            tot_emb = [grads[index[n]] for n in emb_names]
            ga = {"l0_direct": ga_dir, "via_l1": [t - a for t, a in zip(tot_att, ga_dir)]}
            ge = {"identity": ge_id, "l0_direct": ge_dir, "l1_only": ge_l1,
                  "l0_then_l1": [t - a - b - c for t, a, b, c in zip(tot_emb, ge_id, ge_dir, ge_l1)]}
            if step % 100 == 0:
                err = max(max(float(v.abs().max()) for v in ga["via_l1"]),
                          max(float(v.abs().max()) for v in ge["l0_then_l1"]))
                max_split_err = max(max_split_err, err)
        else:
            g_h1 = torch.autograd.grad(loss, h1, retain_graph=True)[0]
            g_l1 = g_h1 - g_dir_out
            ga_dir = torch.autograd.grad(d, att, grad_outputs=g_dir_out, retain_graph=True)
            ge_id = torch.autograd.grad(h0, emb, grad_outputs=g_z, retain_graph=True)
            ge_dir = torch.autograd.grad(d, emb, grad_outputs=g_dir_out, retain_graph=True)
            ge_l1 = torch.autograd.grad(h0, emb, grad_outputs=g_l1, retain_graph=True)
            tot_att = [grads[index[n]] for n in att_names]
            tot_emb = [grads[index[n]] for n in emb_names]
            ga = {"l0_direct": ga_dir, "via_l1": [t - a for t, a in zip(tot_att, ga_dir)]}
            ge = {"identity": ge_id, "l0_direct": ge_dir, "l1_only": ge_l1,
                  "l0_then_l1": [t - a - b - c for t, a, b, c in zip(tot_emb, ge_id, ge_dir, ge_l1)]}
            if step % 100 == 0:
                chk_a = torch.autograd.grad(d, att, grad_outputs=g_l1, retain_graph=True)
                chk_e2 = torch.autograd.grad(d, emb, grad_outputs=g_l1, retain_graph=True)
                err = max(max(float((c - v).abs().max()) for c, v in zip(chk_a, ga["via_l1"])),
                          max(float((c2 - v).abs().max()) for c2, v in zip(chk_e2, ge["l0_then_l1"])))
                max_split_err = max(max_split_err, err)

        lr = lr_at(step, tc) if use_schedule else tc.lr
        before = [p.detach().clone() for p in tracked]
        if opt_tgt is None:
            opt_rest.step(grads, lr)
        else:
            in_win = (win_start is None and win_end is None) or (int(win_start) <= step < int(win_end))
            mult = lr_mult if in_win else 1.0
            opt_rest.step([grads[i] for i in rest_idxs], lr)
            opt_tgt.step([grads[i] for i in tgt_idxs], lr * mult)

        with torch.no_grad():
            for p in PATHS_EMB:
                for mk, gk in zip(m_emb[p], ge[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            for p in PATHS_ATT:
                for mk, gk in zip(m_att[p], ga[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            t_now = opt_rest.t
            scale = -(lr / (1.0 - beta1 ** t_now))
            bc2 = (1.0 - beta2 ** t_now) ** 0.5
            denoms = []
            for gi in tracked_idx:
                opt_ref, loc = where[gi]
                denoms.append(opt_ref.exp_avg_sq[loc].sqrt() / bc2 + ADAM_EPS)
            n_emb = len(emb)
            for p in PATHS_EMB:
                for e, mk, dn, uk in zip(emb_tags, m_emb[p], denoms[:n_emb], u[:n_emb]):
                    per_step[f"{e}/{p}"][step] = float((scale * mk / dn * uk).sum())
            for p in PATHS_ATT:
                per_step[f"att/{p}"][step] = sum(
                    float((scale * mk / dn * uk).sum())
                    for mk, dn, uk in zip(m_att[p], denoms[n_emb:], u[n_emb:])
                )
            wd = lr * float(tc.weight_decay) if tc.optimizer == "adamw" else 0.0
            for e, b, uk in zip(emb_tags, before[:n_emb], u[:n_emb]):
                per_step[f"{e}/wd"][step] = float((-wd * b * uk).sum())
            per_step["att/wd"][step] = sum(float((-wd * b * uk).sum()) for b, uk in zip(before[n_emb:], u[n_emb:]))

        band_now, u = band0_and_grad()
        band_series[step + 1] = band_now

    probes.append({"step": steps, "band_l0": band_now, **readout_probe()})

    windows: dict[str, dict[str, float]] = {}
    for lo, hi in ((200, 350), (350, 500), (200, 500), (500, 800)):
        if hi > steps:
            continue
        parts = {k: float(per_step[k][lo:hi].sum()) for k in keys}
        total = sum(parts.values())
        actual = float(band_series[hi] - band_series[lo])
        dir_all = parts["att/l0_direct"] + sum(parts[f"{e}/l0_direct"] for e in emb_tags)
        via_l1_all = parts["att/via_l1"] + sum(parts[f"{e}/l0_then_l1"] for e in emb_tags)
        l1_only_all = sum(parts[f"{e}/l1_only"] for e in emb_tags)
        id_wd_all = sum(parts[f"{e}/identity"] + parts[f"{e}/wd"] for e in emb_tags) + parts["att/wd"]
        windows[f"{lo}-{hi}"] = {
            "actual": actual,
            "first_order_total": total,
            "closure": (total / actual) if abs(actual) > 1e-4 else float("nan"),
            "direct_all": dir_all,
            "via_l1_through_l0": via_l1_all,
            "l1_direct_emb": l1_only_all,
            "id_and_wd": id_wd_all,
            "direct_share_of_fo": (dir_all / total) if abs(total) > 1e-5 else float("nan"),
            "pos_total": sum(parts[f"pos/{p}"] for p in PATHS_EMB) + parts["pos/wd"] if "pos" in emb_tags else 0.0,
            "att_total": parts["att/l0_direct"] + parts["att/via_l1"] + parts["att/wd"],
            **parts,
        }

    # Per-25-step subtotals (allows exact custom rising-period windows for A1-6, M2b, RoPE, etc.)
    per25_steps = list(range(0, steps, 25))
    per25: dict[str, list[float]] = {k: [] for k in keys}
    per25["actual"] = []
    per25["first_order_total"] = []
    per25["direct_all"] = []
    per25["via_l1_through_l0"] = []
    per25["l1_direct_emb"] = []
    per25["id_and_wd"] = []
    per25["pos_total"] = []
    per25["att_total"] = []
    for lo in per25_steps:
        hi = min(lo + 25, steps)
        p_bin = {k: float(per_step[k][lo:hi].sum()) for k in keys}
        tot_bin = sum(p_bin.values())
        act_bin = float(band_series[hi] - band_series[lo])
        dir_bin = p_bin["att/l0_direct"] + sum(p_bin[f"{e}/l0_direct"] for e in emb_tags)
        via_bin = p_bin["att/via_l1"] + sum(p_bin[f"{e}/l0_then_l1"] for e in emb_tags)
        l1e_bin = sum(p_bin[f"{e}/l1_only"] for e in emb_tags)
        idw_bin = sum(p_bin[f"{e}/identity"] + p_bin[f"{e}/wd"] for e in emb_tags) + p_bin["att/wd"]
        pos_bin = (sum(p_bin[f"pos/{p}"] for p in PATHS_EMB) + p_bin["pos/wd"]) if "pos" in emb_tags else 0.0
        att_bin = p_bin["att/l0_direct"] + p_bin["att/via_l1"] + p_bin["att/wd"]
        for k in keys:
            per25[k].append(round(p_bin[k], 6))
        per25["actual"].append(round(act_bin, 6))
        per25["first_order_total"].append(round(tot_bin, 6))
        per25["direct_all"].append(round(dir_bin, 6))
        per25["via_l1_through_l0"].append(round(via_bin, 6))
        per25["l1_direct_emb"].append(round(l1e_bin, 6))
        per25["id_and_wd"].append(round(idw_bin, 6))
        per25["pos_total"].append(round(pos_bin, 6))
        per25["att_total"].append(round(att_bin, 6))

    p400 = next((p for p in probes if p["step"] == 400), None)
    p600 = next((p for p in probes if p["step"] == 600), None)
    return {
        "cohort": job["cell_id"],
        "seed": int(job["seed"]),
        "n_head": int(job["n_head"]),
        "steps": steps,
        "max_split_err": max_split_err,
        "windows": windows,
        "per25_bins": per25_steps,
        "per25": per25,
        "probe_400": p400,
        "probe_600": p600,
        "probes_every25": probes,
    }


# ---------------------------------------------------------------------------- 2A Extended 4,000-Step Counterfactual Direct-Pull Replay
def run_2a_late_counterfactual_one(args: tuple[str, int, int, int, int]) -> dict[str, Any]:
    """Run M1-base, detach, or detach-early to step 4,000; every `every` steps measure counterfactual direct & via-L1 grad on band_l0."""
    variant, seed, n_head, steps, every = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    sp = W7Cell(f"2A-cf-{variant}", "2A-cf", steps=steps)
    job = make_job(sp, seed, n_head, steps_override=steps)
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    model.train()

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    index = {n: i for i, (n, _) in enumerate(named)}
    tracked_names = ["tok.weight", "pos.weight", "blocks.0.ln1.weight", "blocks.0.ln1.bias",
                     "blocks.0.attn.qkv.weight", "blocks.0.attn.qkv.bias"]
    tracked = [params[index[n]] for n in tracked_names]
    opt = LeanOptimizer(params, tc)
    gen = torch_generator(seed, "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")

    pr = task._probe
    xp, yp, rep = pr["x"], pr["y"], pr["rep"].numpy()
    Tp = xp.shape[1]
    cmask_p = model.causal_mask[:Tp, :Tp]
    bi, ti, om = _band_mask(task, rep, Tp)
    b0, b1 = model.blocks[0], model.blocks[1]
    pos_idx = torch.arange(Tp)

    rows: list[dict[str, Any]] = []
    for step in range(steps + 1):
        if step % every == 0 or step == steps:
            model.eval()
            h0p = model.tok(xp) + model.pos(pos_idx)
            band0 = _band_of(b0, h0p, cmask_p, bi, ti, om)
            u = [g.detach() for g in torch.autograd.grad(band0, tracked)]
            # Counterfactual full-graph probe gradient (what direct path WOULD pull even if currently detached!)
            h0c = model.tok(xp) + model.pos(pos_idx)
            h1c = b0(h0c, cmask_p)
            dc = h1c - h0c
            h2c = b1(h1c, cmask_p)
            lossc = task.loss(model.head(model.ln_f(h2c)), yp)
            g_h2c, g_h1c = torch.autograd.grad(lossc, [h2c, h1c], retain_graph=True)
            g_l1c = g_h1c - g_h2c
            g_dir_cf = torch.autograd.grad(dc, tracked, grad_outputs=g_h2c, retain_graph=True, allow_unused=True, materialize_grads=True)
            g_via_cf = torch.autograd.grad(dc, tracked, grad_outputs=g_l1c, allow_unused=True, materialize_grads=True)
            proj_dir_cf = float(sum(((-g) * uk).sum() for g, uk in zip(g_dir_cf, u)))
            proj_via_cf = float(sum(((-g) * uk).sum() for g, uk in zip(g_via_cf, u)))
            st = p2.measure_stats(model, task)
            rows.append({
                "step": step,
                "loss_rep": st["loss_rep"],
                "r1": st["r1"],
                "band_l0": st["band_l0"],
                "band_l1": st["band_l1"],
                "source_l1": st["source_l1"],
                "cf_g_proj_direct": proj_dir_cf,
                "cf_g_proj_via_l1": proj_via_cf,
            })
            model.train()
        if step == steps:
            break

        x, y = task.sample_batch(tc.batch_size, gen)
        Tb = x.shape[-1]
        mask = model.causal_mask[:Tb, :Tb]
        h0 = model.tok(x) + model.pos(torch.arange(Tb))
        h1 = b0(h0, mask)
        h2 = b1(h1, mask)
        if variant == "detach" or (variant == "detach_early" and step < 1000):
            d = h1 - h0
            logits = model.head(model.ln_f(h2 - d + d.detach()))
        else:
            logits = model.head(model.ln_f(h2))
        loss = task.loss(logits, y)
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        step_lr = lr_at(step, tc) if use_schedule else tc.lr
        opt.step(grads, step_lr)

    return {"variant": variant, "seed": seed, "n_head": n_head, "rows": rows}


# ---------------------------------------------------------------------------- Integrity Checks (Seed 300 ONLY)
def verify_ic_wave7() -> dict[str, Any]:
    """Run IC-W7.1..5 strictly on exploratory seed=300 (never touches confirmation seeds)."""
    import torch

    def max_w_diff(m1, m2) -> float:
        return max(float((a - b).abs().max()) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))

    # Reference step-0 M1-base
    m_b0, t_m1, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=0))
    x2 = t_m1._probe["x"][:8]
    with torch.no_grad():
        ref_logits = m_b0(x2)

    # IC-W7.1: W7-1 stop_l1_in forward == 0.0 (actively in stop_l1_in mode!) AND single-step blocks.0.* grads == g_direct (< 1e-6)
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    j_ref = make_job(CELL_MAP["W7-1-base-stopL1"], 300, 2, steps_override=1)
    task_ic = make_task("induction", j_ref["cfg"], 300)
    m_ic = task_ic.build_model()
    m_ic.eval()
    with torch.no_grad():
        ref_ic_logits = m_ic(x2)
    install_w7_forward(m_ic, lambda: "stop_l1_in", lambda: 1.0)
    with torch.no_grad():
        d_w71_f0 = float((m_ic(x2) - ref_ic_logits).abs().max())
        d_w71_vs_w4 = float((m_ic(x2) - ref_logits).abs().max())
    assert d_w71_f0 == 0.0 and d_w71_vs_w4 == 0.0, f"IC-W7.1 fwd0 failed: {d_w71_f0}, {d_w71_vs_w4}"

    m_ic.train()
    gen_ic = torch_generator(300, "data")
    xb, yb = task_ic.sample_batch(32, gen_ic)
    l0_params = [p for n, p in m_ic.named_parameters() if n.startswith("blocks.0.")]
    T = xb.shape[-1]
    cmask = m_ic.causal_mask[:T, :T]
    h0 = m_ic.tok(xb) + m_ic.pos(torch.arange(T))
    h1 = m_ic.blocks[0](h0, cmask)
    d = h1 - h0
    h2 = m_ic.blocks[1](h1, cmask)
    loss_std = task_ic.loss(m_ic.head(m_ic.ln_f(h2)), yb)
    g_h2 = torch.autograd.grad(loss_std, h2, retain_graph=True)[0]
    g_dir_ref = list(torch.autograd.grad(d, l0_params, grad_outputs=g_h2))

    # Stop-L1-in single-step grad directly via installed stop_l1_in forward!
    logits_sl1, states_sl1 = m_ic(xb, return_hidden=True)
    assert float((states_sl1[-1].detach() - h2.detach()).abs().max()) == 0.0, "stop_l1_in h2 mismatch"
    loss_sl1 = task_ic.loss(logits_sl1, yb)
    g_sl1 = list(torch.autograd.grad(loss_sl1, l0_params))
    d_w71_grad = max(float((a - b).abs().max()) for a, b in zip(g_sl1, g_dir_ref))
    assert d_w71_grad < 1e-6, f"IC-W7.1 grad mismatch: {d_w71_grad}"

    # IC-W7.2: W7-3 switch prefix exactness (test at step 20, diverge at 30)
    m_blk20, _, _, _ = w5.train_w5(w5.make_job(w5.CELL_MAP["W5-direct-blocked"], 300, 2, steps_override=20), dense_early=False)
    m_bs20, _, _, _ = train_w7(make_job(CELL_MAP["W7-3-M1-blk-std"], 300, 2, steps_override=20, switch_override=20), dense=False)
    d_blk_pre = max_w_diff(m_blk20, m_bs20)
    assert d_blk_pre == 0.0, f"IC-W7.2 blk prefix failed: {d_blk_pre}"
    m_blk30, _, _, _ = w5.train_w5(w5.make_job(w5.CELL_MAP["W5-direct-blocked"], 300, 2, steps_override=30), dense_early=False)
    m_bs30, _, _, _ = train_w7(make_job(CELL_MAP["W7-3-M1-blk-std"], 300, 2, steps_override=30, switch_override=20), dense=False)
    d_blk_div = max_w_diff(m_blk30, m_bs30)
    assert d_blk_div > 1e-4, f"IC-W7.2 blk div failed: {d_blk_div}"

    # IC-W7.3: RoPE 1e-3 & 4L blocked smoke
    m_rp, _, _, st_rp = train_w7(make_job(CELL_MAP["W7-5-rope-1e3"], 300, 2, steps_override=10), dense=False)
    assert float(m_rp.pos.weight.abs().max()) == 0.0 and not m_rp.pos.weight.requires_grad
    m_4l, _, _, st_4l = train_w7(make_job(CELL_MAP["W7-6-4L-blocked"], 300, 2, steps_override=10), dense=False)
    assert len(m_4l.blocks) == 4 and math.isfinite(st_4l[10]["loss_rep"])

    # IC-W7.4: W7-7 1e-7 perturbation check
    m_p0, _, _, _ = train_w7(make_job(CELL_MAP["W7-7-stab-base"], 300, 2, steps_override=0), dense=False)
    d_pert = max_w_diff(m_b0, m_p0)
    assert 1e-8 < d_pert < 2e-6, f"IC-W7.4 perturbation out of range: {d_pert}"

    # IC-W7.5: Closed band accounting exactness across M1-base, lr01-k400, W7-1-lr01-stopL1, RoPE, A1-6, M1-both05
    ca_errs: dict[str, float] = {}
    for tag, sp in [
        ("base", W7Cell("ic-base", "ic")),
        ("lr01_k4", CELL_MAP["W7-2-lr01-k400"]),
        ("stopL1", CELL_MAP["W7-1-lr01-stopL1"]),
        ("rope", CELL_MAP["W7-5-rope-1e3"]),
        ("a16", W7Cell("ic-a16", "ic", attn_only=True, optimizer="adam", weight_decay=0.0, warmup_steps=0)),
        ("both05", W7Cell("ic-both05", "ic", l0_out_scale=0.5)),
    ]:
        ca = run_closed_accounting_one((make_job(sp, 300, 2, steps_override=25), 25, 25))
        assert ca["max_split_err"] < 1e-5, f"IC-W7.5 {tag} split err: {ca['max_split_err']}"
        ca_errs[tag] = ca["max_split_err"]

    return {
        "IC_W7_1_stopL1_fwd0": d_w71_f0,
        "IC_W7_1_stopL1_grad_vs_gdirect": d_w71_grad,
        "IC_W7_2_blk_std_prefix_at20": d_blk_pre,
        "IC_W7_2_blk_std_div_at30": round(d_blk_div, 6),
        "IC_W7_3_rope_pos_zero": True,
        "IC_W7_3_4L_blocked_loss10": round(st_4l[10]["loss_rep"], 4),
        "IC_W7_4_perturb_max_diff": d_pert,
        "IC_W7_5_closed_acct_split_errs": ca_errs,
    }


def run_one(args: tuple[dict[str, Any], str, bool]) -> str:
    job, cache_dir, force = args
    import torch

    cpath = Path(cache_dir) / f"{job['name']}.npz"
    if cpath.exists() and not force:
        return f"cached {job['name']}"

    t0 = time.monotonic()
    model, _, at, stats = train_w7(job, dense=True)
    wall_s = time.monotonic() - t0
    arrays: dict[str, Any] = {f"param/{k}": v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    for k in W7_STAT_KEYS:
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


_CUSTOM_SAMPLE_CACHE: dict[tuple[int, int], dict] = {}


def _get_sample_pair(rep_min: int, rep_max: int) -> dict:
    key = (int(rep_min), int(rep_max))
    if key not in _CUSTOM_SAMPLE_CACHE:
        _CUSTOM_SAMPLE_CACHE[key] = p2.fp.sample(key[0], key[1])
    return _CUSTOM_SAMPLE_CACHE[key]


def _classify_w7_worker(p_str: str) -> dict[str, Any]:
    """Frozen classifier handling custom (rep_min, rep_max), RoPE, 4L, and late blocked vs standard forward."""
    import torch
    from tycho.tasks.induction import Induction

    torch.set_num_threads(1)
    npz_path = Path(p_str)
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        state = {k[6:]: torch.as_tensor(f[k]) for k in f.files if k.startswith("param/")}
        steps = f["lc_step"].astype(np.int64)
        stats = {k: f[f"stat_{k}"].astype(np.float64) for k in W7_STAT_KEYS if f"stat_{k}" in f.files}

    cfg = meta["cfg"]
    seed = int(meta["seed"])
    rep_min = int(cfg["rep_min"])
    rep_max = int(cfg["rep_max"])
    nh = int(cfg["n_head"])
    n_layer = int(cfg["n_layer"])
    use_rope = bool(meta.get("use_rope", False))
    mode_late = str(meta.get("mode_late", "standard"))

    task = Induction(cfg, seed)
    model = task.build_model()
    model.load_state_dict(state)
    if use_rope:
        p2.patch_model_for_rope(model)
    if mode_late == "blocked":
        install_w7_forward(model, lambda: "blocked", lambda: 1.0)
    model.eval()

    smp = _get_sample_pair(rep_min, rep_max)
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

    return {
        "name": meta["name"],
        "cell_id": meta["cell_id"],
        "group": meta["group"],
        "seed": seed,
        "n_head": nh,
        "n_layer": n_layer,
        "use_rope": use_rope,
        "rep_min": rep_min,
        "rep_max": rep_max,
        "loss_rep": loss_rep,
        "deep_decoy_over_clean": decoy,
        "is_bt": is_bt,
        "cat": cat,
        "relay_delta": relay_delta,
        "relay_head": best_head["head"],
        "best_src_att": float(best_src_att),
        "band_l0_end": float(stats["band_l0"][-1]),
        "band_l1_end": float(stats["band_l1"][-1]),
        "source_l1_end": source_l1_end,
        "wall_s": float(meta.get("wall_s", 0.0)),
    }


def _extract_w7_metrics(npz_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with np.load(npz_path, allow_pickle=True) as d:
        steps = d["lc_step"].astype(np.int64)
        idx_map = {int(s): i for i, s in enumerate(steps)}

        def _val(key: str, s: int) -> float | None:
            if s in idx_map and key in d.files:
                return float(d[key][idx_map[s]])
            return None

        b0_600 = _val("stat_band_l0", 600)
        b1_600 = _val("stat_band_l1", 600)
        b0_1000 = _val("stat_band_l0", 1000)
        summary = {
            "r1_step300": _val("stat_r1", 300),
            "r1_step600": _val("stat_r1", 600),
            "r1_step1000": _val("stat_r1", 1000),
            "band_l0_step400": _val("stat_band_l0", 400),
            "band_l0_step600": b0_600,
            "band_l0_step1000": b0_1000,
            "band_l1_step600": b1_600,
            "l0_band_dom_step600": (bool(b0_600 > b1_600) if (b0_600 is not None and b1_600 is not None) else None),
            "l1_self_attn_step600": _val("stat_l1_self_attn", 600),
            "direct_l0_nll_step400": _val("stat_direct_l0_nll_delta", 400),
            "l1_write_nll_step400": _val("stat_l1_write_nll_delta", 400),
            "direct_l0_nll_step600": _val("stat_direct_l0_nll_delta", 600),
            "l1_write_nll_step600": _val("stat_l1_write_nll_delta", 600),
        }
        csteps = [int(s) for s in steps if (s <= 1500 and s % 25 == 0) or (s > 1500 and s % 250 == 0)]
        curve = {
            "steps": csteps,
            **{
                k: [_val(f"stat_{k}", s) for s in csteps]
                for k in ("loss_rep", "r1", "band_l0", "band_l1", "source_l1",
                          "direct_l0_nll_delta", "l1_write_nll_delta")
            },
        }
        return summary, curve


def _build_closed_accounting_cohorts() -> list[tuple[str, W7Cell]]:
    """All 25 closed first-order band-accounting cohorts (steps=800)."""
    return [
        # Core baselines & fresh 48 seeds
        ("CA-M1-base", W7Cell("CA-M1-base", "CA-Core")),
        ("CA-1A-base48", W7Cell("CA-1A-base48", "CA-Core", seed_block="fresh_48")),
        # 1D cross-settings
        ("CA-A16", W7Cell("CA-A16", "CA-1D", seed_block="p1_24", attn_only=True, optimizer="adam", weight_decay=0.0, warmup_steps=0)),
        ("CA-M2a", W7Cell("CA-M2a", "CA-1D", optimizer="adam", lr=5e-4, weight_decay=0.0, warmup_steps=0)),
        ("CA-M2b", W7Cell("CA-M2b", "CA-1D", d_model=128, lr=5e-4)),
        # 2B throttled arms + LC2-lr025 + M1-both05 (for §6 step-400 direct gain check!)
        ("CA-LC2-lr01", W7Cell("CA-LC2-lr01", "CA-2B", target_scope="l0_out", lr_mult=0.10)),
        ("CA-LC2-lr025", W7Cell("CA-LC2-lr025", "CA-2B", target_scope="l0_out", lr_mult=0.25)),
        ("CA-M1-both05", W7Cell("CA-M1-both05", "CA-2B", l0_out_scale=0.5)),
        ("CA-W4-win0300", W7Cell("CA-W4-win0300", "CA-2B", target_scope="l0_out", lr_mult=0.10, win_start=0, win_end=300)),
        ("CA-W4-win300600", W7Cell("CA-W4-win300600", "CA-2B", target_scope="l0_out", lr_mult=0.10, win_start=300, win_end=600)),
        # All 6 1B scale-k arms
        ("CA-1B-base-k025", W7Cell("CA-1B-base-k025", "CA-1B", mode_early="scale_k", direct_k=0.25)),
        ("CA-1B-base-k050", W7Cell("CA-1B-base-k050", "CA-1B", mode_early="scale_k", direct_k=0.50)),
        ("CA-1B-base-k200", W7Cell("CA-1B-base-k200", "CA-1B", mode_early="scale_k", direct_k=2.00)),
        ("CA-1B-lr01-k400", W7Cell("CA-1B-lr01-k400", "CA-1B", target_scope="l0_out", lr_mult=0.10, mode_early="scale_k", direct_k=4.00)),
        ("CA-1B-lr01-k1000", W7Cell("CA-1B-lr01-k1000", "CA-1B", target_scope="l0_out", lr_mult=0.10, mode_early="scale_k", direct_k=10.0)),
        ("CA-1B-win0300-k400", W7Cell("CA-1B-win0300-k400", "CA-1B", target_scope="l0_out", lr_mult=0.10, win_start=0, win_end=300, mode_early="scale_k", direct_k=4.00)),
        # W7-1 arms
        ("CA-W7-1-lr01-stopL1", CELL_MAP["W7-1-lr01-stopL1"]),
        ("CA-W7-1-base-stopL1", CELL_MAP["W7-1-base-stopL1"]),
        # W7-4 (2D) rep_min/rep_max bases
        ("CA-2D-r8-32", CELL_MAP["W7-4-r8-32-base"]),
        ("CA-2D-r16-32", CELL_MAP["W7-4-r16-32-base"]),
        ("CA-2D-r24-32", CELL_MAP["W7-4-r24-32-base"]),
        ("CA-2D-r12-24", CELL_MAP["W7-4-r12-24-base"]),
        ("CA-2D-r12-18", CELL_MAP["W7-4-r12-18-base"]),
        # W7-5 (3A) RoPE 1e-3 & 2e-3 (RoPE-aware _band_of!)
        ("CA-3A-rope-1e3", CELL_MAP["W7-5-rope-1e3"]),
        ("CA-3A-rope-2e3", W7Cell("CA-3A-rope-2e3", "CA-3A", use_rope=True, lr=2e-3)),
    ]


def _summarize_closed_accounting(ca_by_cohort: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cname, runs in ca_by_cohort.items():
        wsum: dict[str, Any] = {}
        for wkey in ("200-350", "350-500", "200-500", "500-800"):
            ws = [r["windows"][wkey] for r in runs if wkey in r["windows"]]
            if not ws:
                continue
            cls = [w["closure"] for w in ws if math.isfinite(w["closure"])]
            shs = [w["direct_share_of_fo"] for w in ws if math.isfinite(w["direct_share_of_fo"])]
            wsum[wkey] = {
                "n": len(ws),
                "med_actual": float(np.median([w["actual"] for w in ws])),
                "med_fo_total": float(np.median([w["first_order_total"] for w in ws])),
                "med_closure": float(np.median(cls)) if cls else None,
                "iqr_closure": [float(np.percentile(cls, 25)), float(np.percentile(cls, 75))] if cls else None,
                "med_direct_all": float(np.median([w["direct_all"] for w in ws])),
                "med_via_l1_through_l0": float(np.median([w["via_l1_through_l0"] for w in ws])),
                "med_l1_direct_emb": float(np.median([w["l1_direct_emb"] for w in ws])),
                "med_pos_total": float(np.median([w["pos_total"] for w in ws])),
                "med_att_total": float(np.median([w["att_total"] for w in ws])),
                "direct_pos": sum(w["direct_all"] > 0 for w in ws),
                "direct_neg": sum(w["direct_all"] < 0 for w in ws),
                "via_l1_pos": sum(w["via_l1_through_l0"] > 0 for w in ws),
                "via_l1_neg": sum(w["via_l1_through_l0"] < 0 for w in ws),
                "med_direct_share_of_fo": float(np.median(shs)) if shs else None,
                "iqr_direct_share_of_fo": [float(np.percentile(shs, 25)), float(np.percentile(shs, 75))] if shs else None,
            }
        p400s = [r["probe_400"] for r in runs if r.get("probe_400")]
        p600s = [r["probe_600"] for r in runs if r.get("probe_600")]
        per25_bins = runs[0].get("per25_bins", []) if runs else []
        per25_med: dict[str, list[float]] = {}
        if per25_bins and "per25" in runs[0]:
            for pk in runs[0]["per25"]:
                arr = np.asarray([r["per25"][pk] for r in runs], dtype=np.float64)
                per25_med[pk] = [round(float(v), 6) for v in np.median(arr, axis=0)]
        p25_compact_keys = ("actual", "first_order_total", "direct_all", "via_l1_through_l0",
                            "l1_direct_emb", "id_and_wd", "pos_total", "att_total")
        out[cname] = {
            "n_seeds": len(runs),
            "max_split_err": max(r["max_split_err"] for r in runs),
            "windows": wsum,
            "per25_bins": per25_bins,
            "per25_med": per25_med,
            "step400_med_nll_gain_l0_direct": float(np.median([p["nll_gain_l0_direct"] for p in p400s])) if p400s else None,
            "step400_med_nll_gain_l1": float(np.median([p["nll_gain_l1"] for p in p400s])) if p400s else None,
            "step600_med_band_l0": float(np.median([p["band_l0"] for p in p600s])) if p600s else None,
            "step600_med_band_l1": float(np.median([p["band_l1"] for p in p600s])) if p600s else None,
            "per_seed": [
                {
                    "seed": r["seed"],
                    "n_head": r["n_head"],
                    "w200_500_actual": r["windows"]["200-500"]["actual"],
                    "w200_500_fo": r["windows"]["200-500"]["first_order_total"],
                    "w200_500_dir": r["windows"]["200-500"]["direct_all"],
                    "w200_500_via_l1": r["windows"]["200-500"]["via_l1_through_l0"],
                    "w500_800_dir": r["windows"]["500-800"]["direct_all"],
                    "w500_800_via_l1": r["windows"]["500-800"]["via_l1_through_l0"],
                    "s400_l0_gain": r["probe_400"]["nll_gain_l0_direct"] if r.get("probe_400") else None,
                    "s400_l1_gain": r["probe_400"]["nll_gain_l1"] if r.get("probe_400") else None,
                    "s600_band_l0": r["probe_600"]["band_l0"] if r.get("probe_600") else None,
                    **({"per25": {pk: r["per25"][pk] for pk in p25_compact_keys if pk in r["per25"]}} if "per25" in r else {}),
                }
                for r in runs
            ],
        }
    return out


def _check_w7_prefixes(cache_dir: Path) -> dict[str, Any]:
    w5_dir = REPO / "work" / "relay_lit_controls_wave5"
    w6_dir = REPO / "work" / "relay_lit_controls_wave6"
    specs = [
        ("W7-3-M1-det-blk_vs_W5-direct-detach_at975", "W7-3-M1-det-blk", w5_dir, "W5-direct-detach", 975),
        ("W7-3-M1-blk-std_vs_W5-direct-blocked_at975", "W7-3-M1-blk-std", w5_dir, "W5-direct-blocked", 975),
        ("W7-3-M1-blk-det_vs_W5-direct-blocked_at975", "W7-3-M1-blk-det", w5_dir, "W5-direct-blocked", 975),
        ("W7-3-M2b-blk-std_vs_W6-1D-M2b-blocked_at975", "W7-3-M2b-blk-std", w6_dir, "W6-1D-M2b-blocked", 975),
        ("W7-3-M1-det-blk_vs_W5-direct-detach_at1000", "W7-3-M1-det-blk", w5_dir, "W5-direct-detach", 1000),
        ("W7-3-M1-blk-std_vs_W5-direct-blocked_at1000", "W7-3-M1-blk-std", w5_dir, "W5-direct-blocked", 1000),
        ("W7-3-M1-blk-det_vs_W5-direct-blocked_at1000", "W7-3-M1-blk-det", w5_dir, "W5-direct-blocked", 1000),
        ("W7-3-M2b-blk-std_vs_W6-1D-M2b-blocked_at1000", "W7-3-M2b-blk-std", w6_dir, "W6-1D-M2b-blocked", 1000),
        ("W7-8-M2b-de-24k_vs_W6-1D-M2b-detach-early_at12000", "W7-8-M2b-de-24k", w6_dir, "W6-1D-M2b-detach-early", 12_000),
    ]
    checks: dict[str, Any] = {}
    for label, cid_new, ref_dir, ref_cid, step_t in specs:
        max_l, max_r, n = 0.0, 0.0, 0
        for h, s in _seed_pairs_for("p2_24"):
            pa = cache_dir / f"{cid_new}_h{h}_s{s}.npz"
            pb = ref_dir / f"{ref_cid}_h{h}_s{s}.npz"
            if not pa.exists() or not pb.exists():
                continue
            with np.load(pa, allow_pickle=True) as da, np.load(pb, allow_pickle=True) as db:
                ia = int(np.where(da["lc_step"].astype(np.int64) == step_t)[0][0])
                ib = int(np.where(db["lc_step"].astype(np.int64) == step_t)[0][0])
                max_l = max(max_l, float(abs(da["stat_loss_rep"][ia] - db["stat_loss_rep"][ib])))
                max_r = max(max_r, float(abs(da["stat_r1"][ia] - db["stat_r1"][ib])))
                n += 1
        checks[label] = {"checked": n, "step": step_t, "max_loss_diff": max_l, "max_r1_diff": max_r}
    return checks


def _mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    return w6._mcnemar_exact(a, b)


def analyze_and_save(cache_dir: Path, ic: dict[str, Any], ca_by_cohort: dict[str, list[dict[str, Any]]],
                     cf_runs: list[dict[str, Any]], wall_total: float,
                     out_json: Path, out_r1_table: Path, out_ca_json: Path,
                     out_curves_json: Path, out_cf_json: Path, workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for cid in DISPLAY_ORDER:
        sp = CELL_MAP[cid]
        for h, s in _seed_pairs_for(sp.seed_block):
            p = cache_dir / f"{cid}_h{h}_s{s}.npz"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}")
            paths.append(str(p))

    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(_classify_w7_worker, paths))

    runs: list[dict[str, Any]] = []
    curves_by_cell: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for p_str, rec in zip(paths, records):
        extra, curve = _extract_w7_metrics(Path(p_str))
        rec_full = {**rec, **extra, "steps": CELL_MAP[rec["cell_id"]].steps}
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

    prefix_checks = _check_w7_prefixes(cache_dir)
    ca_summary = _summarize_closed_accounting(ca_by_cohort)

    # Summarize 2A 4k counterfactual
    cf_summary: dict[str, Any] = {}
    for var in ("base", "detach", "detach_early"):
        vrs = [r for r in cf_runs if r["variant"] == var]
        steps_cf = [row["step"] for row in vrs[0]["rows"]]
        smeds = []
        for idx_s, st in enumerate(steps_cf):
            smeds.append({
                "step": st,
                "med_band_l0": float(np.median([r["rows"][idx_s]["band_l0"] for r in vrs])),
                "med_band_l1": float(np.median([r["rows"][idx_s]["band_l1"] for r in vrs])),
                "med_loss_rep": float(np.median([r["rows"][idx_s]["loss_rep"] for r in vrs])),
                "med_cf_g_proj_direct": float(np.median([r["rows"][idx_s]["cf_g_proj_direct"] for r in vrs])),
                "med_cf_g_proj_via_l1": float(np.median([r["rows"][idx_s]["cf_g_proj_via_l1"] for r in vrs])),
                "cf_dir_neg": sum(r["rows"][idx_s]["cf_g_proj_direct"] < 0 for r in vrs),
                "cf_via_pos": sum(r["rows"][idx_s]["cf_g_proj_via_l1"] > 0 for r in vrs),
            })
        cf_summary[var] = {"n_seeds": len(vrs), "step_medians": smeds}

    # Load references for paired contrasts & 3C category-retention stability
    p2_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_phase2_results.json").read_text())
    w1_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_results.json").read_text())
    w4_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave4_results.json").read_text())
    w5_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave5_results.json").read_text())
    w6_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave6_results.json").read_text())

    def _ref_bt(d: dict[str, Any], cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in d["runs"] if r["cell_id"] == cid}

    def _ref_cat(d: dict[str, Any], cid: str) -> dict[tuple[int, int], str]:
        return {(int(r["n_head"]), int(r["seed"])): str(r["cat"]) for r in d["runs"] if r["cell_id"] == cid}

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
                "relay_delta": int(r["relay_delta"]), "loss_rep": float(r["loss_rep"]),
                "deep_decoy_over_clean": float(r["deep_decoy_over_clean"]),
                "r1_step600": r["r1_step600"], "band_l0_step600": r["band_l0_step600"],
                "band_l0_step1000": r["band_l0_step1000"],
                "band_l1_step600": r["band_l1_step600"], "l0_band_dom_step600": r["l0_band_dom_step600"],
                "l1_self_attn_step600": r["l1_self_attn_step600"],
                "direct_l0_nll_step400": r["direct_l0_nll_step400"],
                "l1_write_nll_step400": r["l1_write_nll_step400"],
            })
        b0_600s = [r["band_l0_step600"] for r in cr if r.get("band_l0_step600") is not None]
        cells_summary[cid] = {
            "group": CELL_MAP[cid].group,
            "n": len(cr),
            "bt_all": sum(bt_flags),
            "bt_h2": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 2),
            "bt_h4": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 4),
            "cats": {k: cats.get(k, 0) for k in ("T_beh", "R", "U", "S", "M")},
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy_ratio": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_r1_step600": float(np.median([r["r1_step600"] for r in cr if r.get("r1_step600") is not None])),
            "med_band_l0_step600": float(np.median(b0_600s)) if b0_600s else None,
            "n_band_l0_600_ge_070": sum(x >= 0.70 for x in b0_600s),
            "med_band_l0_step1000": float(np.median([r["band_l0_step1000"] for r in cr if r.get("band_l0_step1000") is not None])) if any(r.get("band_l0_step1000") is not None for r in cr) else None,
            "n_band_l0_1000_lt_600": sum(1 for r in cr if r.get("band_l0_step600") is not None and r.get("band_l0_step1000") is not None and r["band_l0_step1000"] < r["band_l0_step600"]),
            "med_band_l1_step600": float(np.median([r["band_l1_step600"] for r in cr if r.get("band_l1_step600") is not None])),
            "l0_band_dom_step600": sum(1 for r in cr if r.get("l0_band_dom_step600")),
            "thresh12_range": [min(t12), max(t12)],
            "note": CELL_MAP[cid].note,
        }

    def _bt_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell[cid]}

    def _r_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in by_cell[cid]}

    def _cat_map(cid: str) -> dict[tuple[int, int], str]:
        return {(int(r["n_head"]), int(r["seed"])): str(r["cat"]) for r in by_cell[cid]}

    k24 = sorted(_bt_map("W7-1-base-stopL1").keys())
    k48 = sorted(_bt_map("W7-2-lr01-k400").keys())

    # 3C stability retention table
    stab_refs = [
        ("W7-7-stab-base", _ref_cat(p2_res, "M1-base")),
        ("W7-7-stab-lr01", _ref_cat(w1_res, "LC2-l0out-lr01")),
        ("W7-7-stab-detach-early", _ref_cat(w5_res, "W5-direct-detach-early")),
        ("W7-7-stab-win0300", _ref_cat(w4_res, "W4-win-0-300")),
        ("W7-7-stab-l1-lr2", _ref_cat(w5_res, "W5-l1-lr2")),
    ]
    stability_3c: dict[str, Any] = {}
    for cid, ref_c in stab_refs:
        cm = _cat_map(cid)
        n = len(k24)
        same_cat = sum(cm[k] == ref_c[k] for k in k24)
        same_bt = sum((cm[k] == "T_beh") == (ref_c[k] == "T_beh") for k in k24)
        p_obs = same_cat / n
        c_orig = Counter(ref_c[k] for k in k24)
        c_pert = Counter(cm[k] for k in k24)
        cats_all = set(c_orig) | set(c_pert)
        p_chance_orig = sum((c_orig[c] / n) ** 2 for c in cats_all)
        p_chance_marg = sum((c_orig[c] / n) * (c_pert[c] / n) for c in cats_all)
        kappa = ((p_obs - p_chance_marg) / (1.0 - p_chance_marg)) if (1.0 - p_chance_marg) > 1e-12 else None
        stability_3c[cid] = {
            "n": n,
            "same_5way_cat": same_cat,
            "same_5way_pct": round(100.0 * p_obs, 1),
            "p_chance_orig": round(p_chance_orig, 4),
            "p_chance_marg": round(p_chance_marg, 4),
            "cohen_kappa": round(kappa, 4) if kappa is not None else None,
            "same_bt": same_bt,
            "orig_bt": sum(ref_c[k] == "T_beh" for k in k24),
            "pert_bt": sum(cm[k] == "T_beh" for k in k24),
        }

    ref_m1_bt = _ref_bt(p2_res, "M1-base")
    ref_lr01_bt = _ref_bt(w1_res, "LC2-l0out-lr01")
    ref_d1_bt = _ref_bt(p2_res, "D1-abs-24k")
    ref_d1_r = {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in p2_res["runs"] if r["cell_id"] == "D1-abs-24k"}
    ref_1a_base_bt = _ref_bt(w6_res, "W6-1A-base")
    ref_1a_lr01_bt = _ref_bt(w6_res, "W6-1A-l0out-lr01")
    ref_m2b_de_bt = _ref_bt(w6_res, "W6-1D-M2b-detach-early")
    ref_m2b_base_bt = _ref_bt(p2_res, "M2b-d128-base")

    contrasts = {
        "W7_1_lr01_stopL1_vs_lr01_bt": _mcnemar_exact([ref_lr01_bt[k] for k in k24], [_bt_map("W7-1-lr01-stopL1")[k] for k in k24]),
        "W7_2_lr01_k400_vs_1A_lr01_bt": _mcnemar_exact([ref_1a_lr01_bt[k] for k in k48], [_bt_map("W7-2-lr01-k400")[k] for k in k48]),
        "W7_2_base_k025_vs_1A_base_bt": _mcnemar_exact([ref_1a_base_bt[k] for k in k48], [_bt_map("W7-2-base-k025")[k] for k in k48]),
        "W7_3_M1_det_blk_vs_detach_bt": _mcnemar_exact([_ref_bt(w5_res, "W5-direct-detach")[k] for k in k24], [_bt_map("W7-3-M1-det-blk")[k] for k in k24]),
        "W7_3_M1_blk_std_vs_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in k24], [_bt_map("W7-3-M1-blk-std")[k] for k in k24]),
        "W7_3_M1_blk_det_vs_blk_std_bt": _mcnemar_exact([_bt_map("W7-3-M1-blk-std")[k] for k in k24], [_bt_map("W7-3-M1-blk-det")[k] for k in k24]),
        "W7_3_M2b_blk_std_vs_base_bt": _mcnemar_exact([ref_m2b_base_bt[k] for k in k24], [_bt_map("W7-3-M2b-blk-std")[k] for k in k24]),
        "W7_5_rope_1e3_vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in k24], [_bt_map("W7-5-rope-1e3")[k] for k in k24]),
        "W7_6_4L_blocked_vs_D1_abs_bt": _mcnemar_exact([ref_d1_bt[k] for k in k24], [_bt_map("W7-6-4L-blocked")[k] for k in k24]),
        "W7_6_4L_blocked_vs_D1_abs_relay": _mcnemar_exact([ref_d1_r[k] for k in k24], [_r_map("W7-6-4L-blocked")[k] for k in k24]),
        "W7_8_M2b_de_24k_vs_12k_bt": _mcnemar_exact([ref_m2b_de_bt[k] for k in k24], [_bt_map("W7-8-M2b-de-24k")[k] for k in k24]),
    }
    for tag in ("r8-32", "r16-32", "r24-32", "r12-24", "r12-18"):
        contrasts[f"W7_4_{tag}_blocked_vs_base_bt"] = _mcnemar_exact(
            [_bt_map(f"W7-4-{tag}-base")[k] for k in k24],
            [_bt_map(f"W7-4-{tag}-blocked")[k] for k in k24],
        )
        contrasts[f"W7_4_{tag}_blocked_vs_base_relay"] = _mcnemar_exact(
            [_r_map(f"W7-4-{tag}-base")[k] for k in k24],
            [_r_map(f"W7-4-{tag}-blocked")[k] for k in k24],
        )

    payload = {
        "meta": {
            "spec": "docs/results/relay_lit_controls_wave7_spec.md",
            "host": platform.node(),
            "n_full_runs": len(runs),
            "n_closed_acct_cohorts": len(ca_summary),
            "wall_total_s": round(wall_total, 2),
        },
        "integrity_checks": ic,
        "prefix_checks": prefix_checks,
        "cells": cells_summary,
        "stability_3c": stability_3c,
        "contrasts": contrasts,
        "closed_accounting_overview": {
            cname: {
                "n_seeds": g["n_seeds"],
                "max_split_err": g["max_split_err"],
                "w200_350": g["windows"].get("200-350"),
                "w350_500": g["windows"].get("350-500"),
                "w200_500": g["windows"].get("200-500"),
                "w500_800": g["windows"].get("500-800"),
                "s400_l0_gain": g["step400_med_nll_gain_l0_direct"],
                "s400_l1_gain": g["step400_med_nll_gain_l1"],
            }
            for cname, g in ca_summary.items()
        },
        "runs": runs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_r1_table.write_text(json.dumps(r1_table_rows, indent=2), encoding="utf-8")
    out_ca_json.write_text(json.dumps(ca_summary, indent=2), encoding="utf-8")
    out_curves_json.write_text(json.dumps(curves_summary, indent=1), encoding="utf-8")
    out_cf_json.write_text(json.dumps(cf_summary, indent=1), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=84)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "work" / "relay_lit_controls_wave7")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_results.json")
    ap.add_argument("--out-r1-table", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_r1_600_table.json")
    ap.add_argument("--out-ca-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_closed_accounting.json")
    ap.add_argument("--out-curves-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_early_curves_summary.json")
    ap.add_argument("--out-cf-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_late_counterfactual_2a.json")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--rerun-ca-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ic = verify_ic_wave7()
    print("IC-W7.1..5 PASSED:", json.dumps(ic, indent=2), flush=True)
    if args.check_only:
        return

    # Schedule longest-first: 4L 24k -> M2b 24k -> M2b 12k -> d=64 12k
    sched_cells = sorted(
        WAVE7_CELLS,
        key=lambda c: (-(c.n_layer * c.steps * (c.d_model // 64) ** 2), c.cell_id),
    )
    all_jobs: list[dict[str, Any]] = []
    for sp in sched_cells:
        for h, s in _seed_pairs_for(sp.seed_block):
            all_jobs.append(make_job(sp, s, h))

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    ca_cache = args.cache_dir / "closed_accounting_25cohorts.json"
    cf_cache = args.cache_dir / "late_counterfactual_2a_4k.json"

    if not args.analyze_only and not args.rerun_ca_only:
        print(f"Launching {len(all_jobs)} Wave-7 full runs on {args.jobs} workers -> {args.cache_dir}", flush=True)
        work = [(j, str(args.cache_dir), args.force) for j in all_jobs]
        with Pool(processes=args.jobs) as pool:
            for idx, msg in enumerate(pool.imap_unordered(run_one, work), 1):
                if idx % 24 == 0 or idx == len(all_jobs):
                    print(f"  [{idx:3d}/{len(all_jobs)}] ({time.perf_counter() - t0:.1f}s) {msg}", flush=True)

    if not args.analyze_only:
        # 25 closed-accounting cohorts (steps=800, every 25 steps readout probes & per25 subtotals)
        ca_tasks: list[tuple[dict[str, Any], int, int]] = []
        for cname, sp in _build_closed_accounting_cohorts():
            for h, s in _seed_pairs_for(sp.seed_block):
                j = make_job(sp, s, h, steps_override=800, name_override=f"{cname}_h{h}_s{s}")
                j["cell_id"] = cname
                ca_tasks.append((j, 800, 25))
        print(f"Running {len(ca_tasks)} closed first-order band-accounting replays (25 cohorts, 800 steps, with per25)...", flush=True)
        with Pool(processes=min(args.jobs, len(ca_tasks))) as pool:
            ca_flat = list(pool.map(run_closed_accounting_one, ca_tasks))
        ca_by_cohort: dict[str, list[dict[str, Any]]] = {}
        for rec in ca_flat:
            ca_by_cohort.setdefault(rec["cohort"], []).append(rec)
        for k in ca_by_cohort:
            ca_by_cohort[k].sort(key=lambda r: (r["n_head"], r["seed"]))
        ca_cache.write_text(json.dumps(ca_by_cohort), encoding="utf-8")
        print(f"  All 25 closed-accounting cohorts done ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        ca_by_cohort = json.loads(ca_cache.read_text(encoding="utf-8"))

    if not args.analyze_only and not args.rerun_ca_only:
        # 2A extended 4,000-step counterfactual replay (3 variants x 24 seeds = 72 runs)
        cf_tasks = [(var, s, h, 4000, 50) for var in ("base", "detach", "detach_early") for h, s in _seed_pairs_for("p2_24")]
        print(f"Running {len(cf_tasks)} extended 4,000-step 2A counterfactual replays...", flush=True)
        with Pool(processes=min(args.jobs, len(cf_tasks))) as pool:
            cf_runs = list(pool.map(run_2a_late_counterfactual_one, cf_tasks))
        cf_runs.sort(key=lambda r: (r["variant"], r["n_head"], r["seed"]))
        cf_cache.write_text(json.dumps(cf_runs), encoding="utf-8")
        print(f"  2A counterfactual done ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        cf_runs = json.loads(cf_cache.read_text(encoding="utf-8"))

    payload = analyze_and_save(
        args.cache_dir, ic, ca_by_cohort, cf_runs, time.perf_counter() - t0,
        args.out_json, args.out_r1_table, args.out_ca_json, args.out_curves_json, args.out_cf_json,
        workers=min(32, args.jobs),
    )

    print("\n=== Wave 7 Summary (26 Cells, 672 Runs) ===", flush=True)
    for cid in DISPLAY_ORDER:
        c = payload["cells"][cid]
        print(
            f"{cid:24s} [{c['group']}]: {c['bt_all']:2d}/{c['n']} (2h={c['bt_h2']:2d}, 4h={c['bt_h4']:2d}) "
            f"cats={c['cats']} med_loss={c['med_loss_rep']:.3f} bL0@600={c['med_band_l0_step600']:.3f} "
            f"(>=0.7:{c['n_band_l0_600_ge_070']:2d}) r1@600={c['med_r1_step600']:.3f} t12={c['thresh12_range']}",
            flush=True,
        )
    print("\n=== 3C Stability Retention ===", flush=True)
    for cid, s in payload["stability_3c"].items():
        kv = f"{s['cohen_kappa']:.3f}" if s["cohen_kappa"] is not None else "n/a"
        print(f"  {cid:24s}: 5-way={s['same_5way_cat']}/{s['n']} ({s['same_5way_pct']}%, chance={s['p_chance_orig']:.3f}, kappa={kv}), BT orig={s['orig_bt']} -> pert={s['pert_bt']}", flush=True)
    print("\n=== Closed Band Accounting Overview (200-500) ===", flush=True)
    for cname, g in payload["closed_accounting_overview"].items():
        w = g["w200_500"]
        if not w:
            continue
        cl_v = w["med_closure"] if w["med_closure"] is not None else float("nan")
        sh_v = w["med_direct_share_of_fo"] if w["med_direct_share_of_fo"] is not None else float("nan")
        l0g = g["s400_l0_gain"] if g["s400_l0_gain"] is not None else float("nan")
        l1g = g["s400_l1_gain"] if g["s400_l1_gain"] is not None else float("nan")
        print(
            f"  {cname:22s}: act={w['med_actual']:+.3f} fo={w['med_fo_total']:+.3f} cl={cl_v:.2f} "
            f"dir={w['med_direct_all']:+.3f} ({sh_v:.2f}) viaL1={w['med_via_l1_through_l0']:+.3f} "
            f"| s400 l0_gain={l0g:+.4f} l1_gain={l1g:+.4f}",
            flush=True,
        )
    print("Prefix checks:", json.dumps(payload["prefix_checks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
