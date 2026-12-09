"""Wave 6 of Relay Mechanistic Controls (Batch 1 + 2B + 2C: 552 full 12k runs + 13 grad-decomp cohorts + 2C replay).

Self-registration spec: ``docs/results/relay_lit_controls_wave6_spec.md``
Advisor plan: ``notes/relay_mechanism_followup_plan_2026-12-09.md`` (abf7604, revised 0281a1f)

Groups:
  - 1A (4 cells x 48 fresh seeds 1072..1119 = 192 runs + 48-seed grad-decomp):
      W6-1A-base, W6-1A-blocked, W6-1A-detach-early, W6-1A-l0out-lr01
  - 1B (6 cells x 24 seeds 1048..1071 = 144 runs + 6x24 post-k grad-decomp):
      W6-1B-base-k025, W6-1B-base-k050, W6-1B-base-k200,
      W6-1B-lr01-k400, W6-1B-lr01-k1000, W6-1B-win0300-k400
  - 1C (3 cells x 24 seeds 1048..1071 = 72 runs):
      W6-1C-sub-qk (ln1 + Q,K rows), W6-1C-sub-valout (V rows + attn.proj + ln2 + mlp),
      W6-1C-sub-all-l0 (exact union = all blocks.0.*)
  - 1D (6 cells x 24 seeds = 144 runs + 3x24 grad-decomp):
      A1-6 (1000..1023, attn-only plain Adam 1e-3), M2a (1048..1071, plain Adam 5e-4),
      M2b (1048..1071, AdamW 5e-4 d=128) — blocked & detach-early (0..999)
  - 2B (3x24 = 72 short 1,500-step grad-decomp diagnostics):
      LC2-l0out-lr01, W4-win-0-300, W4-win-300-600
  - 2C (24 short 1,500-step M1-base replays):
      Fixed-L (12, 16, 22, 30) & no-repeat Layer-0 offset profiles (0..40) every 50 steps.

Longest-first scheduling on 84 cores (M2b d=128 first -> d=64 MLP -> A1-6 attn-only).
Cache directory: ``work/relay_lit_controls_wave6/`` (strictly isolated, atomic .tmp.npz writes).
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
rc = lc.rc
p2 = lc.p2
an = lc.an

SEEDS_P2_H2 = lc.SEEDS_H2               # 1048..1059 (12)
SEEDS_P2_H4 = lc.SEEDS_H4               # 1060..1071 (12)
SEEDS_1A_H2 = tuple(range(1072, 1096))  # 1072..1095 (24 fresh untouched)
SEEDS_1A_H4 = tuple(range(1096, 1120))  # 1096..1119 (24 fresh untouched)
SEEDS_P1_H2 = tuple(range(1000, 1012))  # 1000..1011 (12 Phase-1 A1-6)
SEEDS_P1_H4 = tuple(range(1012, 1024))  # 1012..1023 (12 Phase-1 A1-6)

ALL_STAT_KEYS = w5.ALL_STAT_KEYS


@dataclass(frozen=True)
class W6Cell:
    cell_id: str
    group: str
    seed_block: str = "p2_24"          # "p2_24" | "fresh_48" | "p1_24"
    steps: int = 12_000
    d_model: int = 64
    attn_only: bool = False
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.1
    warmup_steps: int = 200
    target_scope: str = "none"         # "none" | "l0_out"
    lr_mult: float = 1.0
    win_start: int | None = None
    win_end: int | None = None
    direct_mode: str = "standard"      # "standard" | "blocked" | "detach_early" | "scale_k_early" | "sub_grad_early"
    direct_k: float = 1.0              # for scale_k_early on step in [0, direct_end)
    direct_end: int | None = None      # active for step < direct_end
    sub_group: str | None = None       # for sub_grad_early: "qk" | "valout" | "all_l0"
    note: str = ""


# Display order (logical by group)
WAVE6_CELLS: list[W6Cell] = [
    # 1A: 48 fresh seeds (1072..1119)
    W6Cell("W6-1A-base", "1A", seed_block="fresh_48", note="M1-base on 48 fresh seeds 1072..1119"),
    W6Cell("W6-1A-blocked", "1A", seed_block="fresh_48", direct_mode="blocked",
           note="Direct-path blocked on 48 fresh seeds"),
    W6Cell("W6-1A-detach-early", "1A", seed_block="fresh_48", direct_mode="detach_early", direct_end=1000,
           note="Direct-path detach [0,1000) on 48 fresh seeds"),
    W6Cell("W6-1A-l0out-lr01", "1A", seed_block="fresh_48", target_scope="l0_out", lr_mult=0.10,
           note="LC2-l0out-lr01 on 48 fresh seeds"),

    # 1B: Forward-invariant direct-path gradient dose-response k on [0, 1000)
    W6Cell("W6-1B-base-k025", "1B", direct_mode="scale_k_early", direct_k=0.25, direct_end=1000,
           note="M1-base + direct grad x0.25 on [0,1000)"),
    W6Cell("W6-1B-base-k050", "1B", direct_mode="scale_k_early", direct_k=0.50, direct_end=1000,
           note="M1-base + direct grad x0.50 on [0,1000)"),
    W6Cell("W6-1B-base-k200", "1B", direct_mode="scale_k_early", direct_k=2.00, direct_end=1000,
           note="M1-base + direct grad x2.00 on [0,1000)"),
    W6Cell("W6-1B-lr01-k400", "1B", target_scope="l0_out", lr_mult=0.10,
           direct_mode="scale_k_early", direct_k=4.00, direct_end=1000,
           note="LC2-l0out-lr01 + direct grad x4.00 on [0,1000)"),
    W6Cell("W6-1B-lr01-k1000", "1B", target_scope="l0_out", lr_mult=0.10,
           direct_mode="scale_k_early", direct_k=10.0, direct_end=1000,
           note="LC2-l0out-lr01 + direct grad x10.0 on [0,1000)"),
    W6Cell("W6-1B-win0300-k400", "1B", target_scope="l0_out", lr_mult=0.10, win_start=0, win_end=300,
           direct_mode="scale_k_early", direct_k=4.00, direct_end=1000,
           note="W4-win-0-300 + direct grad x4.00 on [0,1000)"),

    # 1C: Row-split parameter-group direct-gradient subtraction on [0, 1000)
    W6Cell("W6-1C-sub-qk", "1C", direct_mode="sub_grad_early", direct_end=1000, sub_group="qk",
           note="Subtract direct grad from blocks.0.ln1 + qkv Q,K rows [0:2d] on [0,1000)"),
    W6Cell("W6-1C-sub-valout", "1C", direct_mode="sub_grad_early", direct_end=1000, sub_group="valout",
           note="Subtract direct grad from qkv V rows [2d:3d] + attn.proj + ln2 + mlp on [0,1000)"),
    W6Cell("W6-1C-sub-all-l0", "1C", direct_mode="sub_grad_early", direct_end=1000, sub_group="all_l0",
           note="Subtract direct grad from ALL blocks.0.* = (i) U (ii) on [0,1000)"),

    # 1D: Cross-setting generality (A1-6, M2a, M2b)
    W6Cell("W6-1D-A16-blocked", "1D", seed_block="p1_24", attn_only=True, optimizer="adam", lr=1e-3,
           weight_decay=0.0, warmup_steps=0, direct_mode="blocked",
           note="A1-6 attn-only plain Adam 1e-3, direct-path blocked"),
    W6Cell("W6-1D-A16-detach-early", "1D", seed_block="p1_24", attn_only=True, optimizer="adam", lr=1e-3,
           weight_decay=0.0, warmup_steps=0, direct_mode="detach_early", direct_end=1000,
           note="A1-6 attn-only plain Adam 1e-3, direct-path detach [0,1000)"),
    W6Cell("W6-1D-M2a-blocked", "1D", seed_block="p2_24", optimizer="adam", lr=5e-4,
           weight_decay=0.0, warmup_steps=0, direct_mode="blocked",
           note="M2a plain Adam 5e-4 MLP, direct-path blocked"),
    W6Cell("W6-1D-M2a-detach-early", "1D", seed_block="p2_24", optimizer="adam", lr=5e-4,
           weight_decay=0.0, warmup_steps=0, direct_mode="detach_early", direct_end=1000,
           note="M2a plain Adam 5e-4 MLP, direct-path detach [0,1000)"),
    W6Cell("W6-1D-M2b-blocked", "1D", seed_block="p2_24", d_model=128, optimizer="adamw", lr=5e-4,
           weight_decay=0.1, warmup_steps=200, direct_mode="blocked",
           note="M2b AdamW 5e-4 d=128 MLP, direct-path blocked"),
    W6Cell("W6-1D-M2b-detach-early", "1D", seed_block="p2_24", d_model=128, optimizer="adamw", lr=5e-4,
           weight_decay=0.1, warmup_steps=200, direct_mode="detach_early", direct_end=1000,
           note="M2b AdamW 5e-4 d=128 MLP, direct-path detach [0,1000)"),
]

DISPLAY_ORDER = [c.cell_id for c in WAVE6_CELLS]
CELL_MAP = {c.cell_id: c for c in WAVE6_CELLS}


def _seed_pairs_for(seed_block: str) -> list[tuple[int, int]]:
    if seed_block == "p2_24":
        return [(2, s) for s in SEEDS_P2_H2] + [(4, s) for s in SEEDS_P2_H4]
    if seed_block == "fresh_48":
        return [(2, s) for s in SEEDS_1A_H2] + [(4, s) for s in SEEDS_1A_H4]
    if seed_block == "p1_24":
        return [(2, s) for s in SEEDS_P1_H2] + [(4, s) for s in SEEDS_P1_H4]
    raise ValueError(f"Unknown seed_block: {seed_block!r}")


def _w6_measure_steps(steps: int) -> list[int]:
    """Every 25 steps up to 1,500, every 250 steps thereafter, union rc.measure_steps(steps)."""
    base = set(rc.measure_steps(steps))
    early = set(range(0, min(steps, 1500) + 1, 25))
    late = set(range(1750, steps + 1, 250)) if steps >= 1750 else set()
    return sorted(base | early | late)


def install_w6_forward(model, mode_fn, k_fn) -> None:
    """Instance-level forward supporting standard, blocked, detach, and bit-exact scale_k."""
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
        elif m == "scale_k":
            k = float(k_fn())
            d = h1 - h0
            # Bit-exact forward identity: d - d.detach() == 0.0 in float32; backward direct path scaled by k!
            logits = self.head(self.ln_f(h + (k - 1.0) * (d - d.detach())))
        else:
            logits = self.head(self.ln_f(h))
        return (logits, states) if return_hidden else logits

    model.forward = types.MethodType(forward, model)


def measure_stats_w6(model, task, *, eval_blocked: bool = False) -> dict[str, float]:
    """All standard p2.measure_stats plus L1 self-attention, MLP1 leakage (0 if attn_only), and direct NLL effect."""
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

        def _rep_nll(h_state) -> float:
            logp = model.head(model.ln_f(h_state)).log_softmax(dim=-1)
            nll = -logp.gather(-1, y[..., None])[..., 0].double()
            return float(nll[rep_t].mean())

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

        nll_full = _rep_nll(h2)
        nll_nod = _rep_nll(h2 - d)
        direct_l0_nll_delta = nll_nod - nll_full

        if mlp1_full is not None:
            h_eval = (h2 - d) if eval_blocked else h2
            nll_eval = nll_nod if eval_blocked else nll_full
            nll_eval_nomlp1_d = _rep_nll(h_eval - mlp1_full + mlp1_nod)
            leak_l1_nll_delta = nll_eval_nomlp1_d - nll_eval
        else:
            leak_l1_nll_delta = 0.0

    out["l1_self_attn"] = l1_self_attn
    out["leak_mlp1_rms"] = leak_mlp1_rms
    out["leak_l1_nll_delta"] = leak_l1_nll_delta
    out["direct_l0_nll_delta"] = direct_l0_nll_delta
    return out


def make_job(sp: W6Cell, seed: int, n_head: int, *, steps_override: int | None = None,
             name_override: str | None = None, direct_end_override: int | None = None) -> dict[str, Any]:
    steps = int(steps_override if steps_override is not None else sp.steps)
    return {
        "name": name_override or f"{sp.cell_id}_h{n_head}_s{seed}",
        "cell_id": sp.cell_id,
        "group": sp.group,
        "seed_block": sp.seed_block,
        "use_rope": False,
        "seed": seed,
        "n_head": n_head,
        "cfg": {
            "vocab": 64,
            "seq_len": 64,
            "rep_min": 12,
            "rep_max": 32,
            "layout": "single",
            "d_model": sp.d_model,
            "attn_only": sp.attn_only,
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
        "direct_mode": sp.direct_mode,
        "direct_k": sp.direct_k,
        "direct_end": direct_end_override if direct_end_override is not None else sp.direct_end,
        "sub_group": sp.sub_group,
    }


def _apply_sub_group_subtraction(named_params: list[tuple[str, Any]], all_grads: list,
                                 l0_idxs: list[int], g_direct: list, sub_group: str, d_model: int) -> None:
    """In-place subtract g_direct from target parameter group (row-sliced for fused 3d x d qkv)."""
    for idx, gd in zip(l0_idxs, g_direct):
        pname = named_params[idx][0]
        if sub_group == "all_l0":
            all_grads[idx] = all_grads[idx] - gd
        elif sub_group == "qk":
            if pname.startswith("blocks.0.ln1."):
                all_grads[idx] = all_grads[idx] - gd
            elif pname in ("blocks.0.attn.qkv.weight", "blocks.0.attn.qkv.bias"):
                g_new = all_grads[idx].clone()
                g_new[: 2 * d_model] -= gd[: 2 * d_model]
                all_grads[idx] = g_new
        elif sub_group == "valout":
            if pname in ("blocks.0.attn.qkv.weight", "blocks.0.attn.qkv.bias"):
                g_new = all_grads[idx].clone()
                g_new[2 * d_model :] -= gd[2 * d_model :]
                all_grads[idx] = g_new
            elif (pname.startswith("blocks.0.attn.proj.")
                  or pname.startswith("blocks.0.ln2.")
                  or pname.startswith("blocks.0.mlp.")):
                all_grads[idx] = all_grads[idx] - gd
        else:
            raise ValueError(f"Unknown sub_group: {sub_group!r}")


def train_w6(job: dict[str, Any], *, dense: bool = True):
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    steps = int(job["train"]["steps"])
    at = _w6_measure_steps(steps) if dense else rc.measure_steps(steps)
    at_set = set(at)

    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    d_model = int(job["cfg"]["d_model"])

    direct_mode = str(job.get("direct_mode", "standard"))
    direct_end = job.get("direct_end")
    direct_k = float(job.get("direct_k", 1.0))
    sub_group = job.get("sub_group")

    active_mode = ["standard"]
    active_k = [1.0]
    if direct_mode in ("blocked", "detach_early", "scale_k_early"):
        install_w6_forward(model, lambda: active_mode[0], lambda: active_k[0])

    model.train()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]
    l0_idxs = [i for i, (n, _) in enumerate(named_params) if n.startswith("blocks.0.")]
    l0_params = [params[i] for i in l0_idxs]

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
    eval_mode = "blocked" if direct_mode == "blocked" else "standard"

    for step in range(steps + 1):
        if step in at_set:
            active_mode[0] = eval_mode
            active_k[0] = 1.0
            model.eval()
            stats[step] = measure_stats_w6(model, task, eval_blocked=(direct_mode == "blocked"))
            model.train()
        if step == steps:
            break

        x, y = task.sample_batch(tc.batch_size, gen)
        step_lr = lr_at(step, tc) if use_schedule else tc.lr

        if direct_mode == "sub_grad_early" and step < int(direct_end):
            T = x.shape[-1]
            cmask = model.causal_mask[:T, :T]
            h0 = model.tok(x) + model.pos(torch.arange(T, device=x.device))
            h1 = model.blocks[0](h0, cmask)
            d = h1 - h0
            h2 = model.blocks[1](h1, cmask)
            logits = model.head(model.ln_f(h2))
            loss = task.loss(logits, y)
            all_grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
            g_h2 = torch.autograd.grad(loss, h2, retain_graph=True)[0]
            g_direct = list(torch.autograd.grad(d, l0_params, grad_outputs=g_h2, allow_unused=True, materialize_grads=True))
            _apply_sub_group_subtraction(named_params, all_grads, l0_idxs, g_direct, str(sub_group), d_model)
        else:
            if direct_mode == "blocked":
                active_mode[0] = "blocked"
            elif direct_mode == "detach_early":
                active_mode[0] = "detach" if step < int(direct_end) else "standard"
            elif direct_mode == "scale_k_early":
                if step < int(direct_end):
                    active_mode[0] = "scale_k"
                    active_k[0] = direct_k
                else:
                    active_mode[0] = "standard"
                    active_k[0] = 1.0
            else:
                active_mode[0] = "standard"
            loss = task.loss(model(x), y)
            all_grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))

        if opt_tgt is None:
            opt_rest.step(all_grads, step_lr)
        else:
            in_win = (win_start is None and win_end is None) or (int(win_start) <= step < int(win_end))
            mult = lr_mult if in_win else 1.0
            opt_rest.step([all_grads[i] for i in rest_idxs], step_lr)
            opt_tgt.step([all_grads[i] for i in tgt_idxs], step_lr * mult)

    active_mode[0] = eval_mode
    active_k[0] = 1.0
    model.eval()
    return model, task, at, stats


# ---------------------------------------------------------------------------- General Gradient Decomposition (1A, 1D, 2B, 1B post-k)
def run_grad_decomp_w6(args: tuple[dict[str, Any], int, int]) -> dict[str, Any]:
    """Exact chain-rule gradient + Adam first-moment decomposition for any W6Cell (supports LR windows & 1B post-k!)."""
    job, steps, every = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import ADAM_EPS, LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    job = dict(job)
    job["train"] = {**job["train"], "steps": steps}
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

    scope = str(job.get("target_scope", "none"))
    lr_mult = float(job.get("lr_mult", 1.0))
    win_start = job.get("win_start")
    win_end = job.get("win_end")
    direct_mode = str(job.get("direct_mode", "standard"))
    direct_k = float(job.get("direct_k", 1.0))
    direct_end = job.get("direct_end")

    # Map every global param index -> (opt_ref, local_idx_in_opt) so Adam exp_avg_sq lookup is exact for multi-opt!
    if scope == "none" or lr_mult == 1.0:
        opt_rest = LeanOptimizer(params, tc)
        opt_tgt = None
        tgt_idxs: list[int] = []
        rest_idxs = list(range(len(params)))
        p_to_opt = {i: (opt_rest, i) for i in range(len(params))}
    else:
        tgt_idxs = [i for i, (n, _) in enumerate(named_params) if w4._matches_scope(n, scope)]
        rest_idxs = [i for i, (n, _) in enumerate(named_params) if not w4._matches_scope(n, scope)]
        opt_rest = LeanOptimizer([params[i] for i in rest_idxs], tc)
        opt_tgt = LeanOptimizer([params[i] for i in tgt_idxs], tc)
        p_to_opt = {}
        for loc, gi in enumerate(rest_idxs):
            p_to_opt[gi] = (opt_rest, loc)
        for loc, gi in enumerate(tgt_idxs):
            p_to_opt[gi] = (opt_tgt, loc)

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

        k_eff = direct_k if (direct_mode == "scale_k_early" and step < int(direct_end)) else 1.0
        if k_eff != 1.0:
            z = h2 + (k_eff - 1.0) * (d - d.detach())
        else:
            z = h2
        logits = model.head(model.ln_f(z))
        loss = task.loss(logits, y)

        all_grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
        g_z = torch.autograd.grad(loss, z, retain_graph=True)[0]
        # Effective direct-path gradient (already scaled by k_eff!)
        g_dir_raw = list(torch.autograd.grad(d, l0_params, grad_outputs=g_z, retain_graph=(step % every == 0),
                                             allow_unused=True, materialize_grads=True))
        g_direct = [k_eff * gd for gd in g_dir_raw]
        g_via_l1 = [all_grads[i] - gd for i, gd in zip(l0_idxs, g_direct)]

        if step % every == 0:
            g_via_check = list(torch.autograd.grad(h2 - h1, l0_params, grad_outputs=g_z,
                                                   allow_unused=True, materialize_grads=True))
            err = max(float((gd + gv - all_grads[i]).abs().max())
                      for i, gd, gv in zip(l0_idxs, g_direct, g_via_check))
            max_g_split_err = max(max_g_split_err, err)

        step_lr = lr_at(step, tc) if use_schedule else tc.lr
        if opt_tgt is None:
            opt_rest.step(all_grads, step_lr)
        else:
            in_win = (win_start is None and win_end is None) or (int(win_start) <= step < int(win_end))
            mult = lr_mult if in_win else 1.0
            opt_rest.step([all_grads[i] for i in rest_idxs], step_lr)
            opt_tgt.step([all_grads[i] for i in tgt_idxs], step_lr * mult)
        t = opt_rest.t

        with torch.no_grad():
            for k in range(len(l0_params)):
                m_direct[k].lerp_(g_direct[k], 1.0 - beta1)
                m_via_l1[k].lerp_(g_via_l1[k], 1.0 - beta1)

        next_step = step + 1
        if next_step % every == 0 or next_step == steps:
            with torch.no_grad():
                m_err = max(
                    float((m_direct[k] + m_via_l1[k] - p_to_opt[l0_idxs[k]][0].exp_avg[p_to_opt[l0_idxs[k]][1]]).abs().max())
                    for k in range(len(l0_params))
                )
                max_m_split_err = max(max_m_split_err, m_err)

            model.eval()
            st = p2.measure_stats(model, task)
            band_check, u_band = w5._band_l0_grad_on_probe(model, task, band_params)
            model.train()

            bc2 = (1.0 - beta2 ** t) ** 0.5
            m_proj_dir = 0.0
            m_proj_l1 = 0.0
            step_proj_dir = 0.0
            step_proj_l1 = 0.0

            with torch.no_grad():
                for u, loc_k, glob_i in zip(u_band, band_local_idxs, band_global_idxs):
                    md = m_direct[loc_k]
                    ml = m_via_l1[loc_k]
                    o_ref, o_loc = p_to_opt[glob_i]
                    denom = o_ref.exp_avg_sq[o_loc].sqrt() / bc2 + ADAM_EPS
                    m_proj_dir += float(((-md) * u).sum())
                    m_proj_l1 += float(((-ml) * u).sum())
                    step_proj_dir += float(((-md / denom) * u).sum())
                    step_proj_l1 += float(((-ml / denom) * u).sum())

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
            })

    return {
        "cohort": job["cell_id"],
        "seed": int(job["seed"]),
        "n_head": int(job["n_head"]),
        "steps": steps,
        "max_g_split_err": max_g_split_err,
        "max_m_split_err": max_m_split_err,
        "rows": rows,
    }


# ---------------------------------------------------------------------------- 2C: Early Position-Shortcut Offset Profile Replay
def _build_2c_probes():
    import torch
    from tycho.tasks.induction import repeat_sequences

    probes: dict[str, dict[str, Any]] = {}
    for L in (12, 16, 22, 30):
        g = torch.Generator().manual_seed(4242 + L)
        seq, rep, src = repeat_sequences(256, 64, 64, L, L, 1.0, g)
        probes[f"L{L}"] = {"x": seq[:, :-1], "y": seq[:, 1:], "rep": rep, "src": src}
    # Zero-repeat completely uniform random sequences (matched seq_len=64 -> x len 63, vocab=64)
    g0 = torch.Generator().manual_seed(4242)
    seq0 = torch.randint(0, 64, (256, 64), generator=g0)
    rep0 = torch.zeros((256, 63), dtype=torch.bool)
    probes["no_repeat"] = {"x": seq0[:, :-1], "y": seq0[:, 1:], "rep": rep0, "src": None}
    return probes


def _measure_2c_profiles(model, probes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    with torch.no_grad():
        for tag, pr in probes.items():
            x, y, rep_t = pr["x"], pr["y"], pr["rep"]
            T = x.shape[1]
            cmask = model.causal_mask[:T, :T]
            h0 = model.tok(x) + model.pos(torch.arange(T))
            b0, b1 = model.blocks[0], model.blocks[1]
            h1 = b0(h0, cmask)
            d = h1 - h0
            h2 = b1(h1, cmask)
            nll = lambda h: -model.head(model.ln_f(h)).log_softmax(-1).gather(-1, y[..., None])[..., 0].numpy()
            full, no0 = nll(h2), nll(h2 - d)
            a0 = model.attention_maps(x)[0].numpy()  # (B, H, T, T)

            # 1) Matched position window t in [32, 62] (every offset 0..32 causally valid on ALL 5 probes!)
            t_grid = np.arange(32, min(63, T))
            prof_matched = np.zeros(41, dtype=np.float64)
            for off in range(41):
                ok = t_grid >= off
                ts = t_grid[ok]
                # Mean over batch, heads, valid t
                prof_matched[off] = float(a0[:, :, ts, ts - off].mean())

            entry: dict[str, Any] = {
                "prof_t32_62": [round(float(v), 5) for v in prof_matched],
                "loss_t32_62": float(full[:, t_grid].mean()),
                "direct_l0_t32_62": float((no0 - full)[:, t_grid].mean()),
            }
            # 2) Predictable repeat positions (for L in {12, 16, 22, 30})
            rep_np = rep_t.numpy()
            if rep_np.any():
                bi, ti = np.nonzero(rep_np)
                prof_rep = np.zeros(41, dtype=np.float64)
                for off in range(41):
                    ok = ti >= off
                    if ok.any():
                        prof_rep[off] = float(a0[bi[ok], :, ti[ok], ti[ok] - off].mean())
                entry["prof_rep"] = [round(float(v), 5) for v in prof_rep]
                entry["loss_rep"] = float(full[bi, ti].mean())
                entry["direct_l0_rep"] = float((no0 - full)[bi, ti].mean())
            out[tag] = entry
    return out


def run_2c_one(args: tuple[int, int, int, int]) -> dict[str, Any]:
    """Replay unmodified M1-base to `steps` (1,500), recording 5-probe offset profiles every `every` (50) steps."""
    seed, n_head, steps, every = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    job = make_job(W6Cell("W6-2C-pos-profile", "2C", steps=steps), seed, n_head, steps_override=steps)
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = LeanOptimizer(params, tc)
    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    probes = _build_2c_probes()

    rows: list[dict[str, Any]] = []
    for step in range(steps + 1):
        if step % every == 0 or step == steps:
            model.eval()
            st = p2.measure_stats(model, task)
            profs = _measure_2c_profiles(model, probes)
            rows.append({
                "step": step,
                "loss_rep": st["loss_rep"],
                "r1": st["r1"],
                "band_l0": st["band_l0"],
                "band_l1": st["band_l1"],
                "probes": profs,
            })
            model.train()
        if step == steps:
            break
        x, y = task.sample_batch(tc.batch_size, gen)
        loss = task.loss(model(x), y)
        step_lr = lr_at(step, tc) if use_schedule else tc.lr
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        opt.step(grads, step_lr)

    return {"seed": seed, "n_head": n_head, "steps": steps, "rows": rows}


# ---------------------------------------------------------------------------- Integrity Checks (Seed 300 ONLY)
def verify_ic_wave6() -> dict[str, Any]:
    """Run IC-W6.1..5 strictly on exploratory seed=300 (never touches confirmation seeds)."""
    import torch

    def max_w_diff(m1, m2) -> float:
        return max(float((a - b).abs().max()) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))

    # Reference step-0 and step-10 M1-base
    m_b0, t_m1, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=0, name_override="icw6_b0"))
    m_b10, _, _, _ = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=10, name_override="icw6_b10"))
    x2 = t_m1._probe["x"][:8]
    with torch.no_grad():
        ref_logits = m_b0(x2)

    # IC-W6.1: 1B bit-exact step-0 logits (0.0!) and exact single-step direct-path gradient scaling k
    fwd0_1b: dict[str, float] = {}
    for cid in ("W6-1B-base-k025", "W6-1B-base-k050", "W6-1B-base-k200", "W6-1B-lr01-k400", "W6-1B-lr01-k1000", "W6-1B-win0300-k400"):
        mc, _, _, _ = train_w6(make_job(CELL_MAP[cid], 300, 2, steps_override=0, name_override=f"icw6_f0_{cid}"), dense=False)
        with torch.no_grad():
            d0 = float((mc(x2) - ref_logits).abs().max())
        assert d0 == 0.0, f"IC-W6.1 step-0 diff {cid}: {d0}"
        fwd0_1b[cid] = d0

    # Verify single-step gradient identity g(k) == k * g_direct + g_via_l1 for k=4.0 and k=0.25
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    j_ref = make_job(CELL_MAP["W6-1A-base"], 300, 2, steps_override=1)
    task_ic = make_task("induction", j_ref["cfg"], 300)
    m_ic = task_ic.build_model()
    gen_ic = torch_generator(300, "data")
    xb, yb = task_ic.sample_batch(32, gen_ic)
    l0_params = [p for n, p in m_ic.named_parameters() if n.startswith("blocks.0.")]
    T = xb.shape[-1]
    cmask = m_ic.causal_mask[:T, :T]
    h0 = m_ic.tok(xb) + m_ic.pos(torch.arange(T))
    h1 = m_ic.blocks[0](h0, cmask)
    d = h1 - h0
    h2 = m_ic.blocks[1](h1, cmask)
    loss0 = task_ic.loss(m_ic.head(m_ic.ln_f(h2)), yb)
    g_tot = list(torch.autograd.grad(loss0, l0_params, retain_graph=True))
    g_h2 = torch.autograd.grad(loss0, h2, retain_graph=True)[0]
    g_dir = list(torch.autograd.grad(d, l0_params, grad_outputs=g_h2, retain_graph=True))
    g_via = [gt - gd for gt, gd in zip(g_tot, g_dir)]

    k_grad_errs: dict[str, float] = {}
    for kv in (0.25, 4.0, 10.0):
        zk = h2 + (kv - 1.0) * (d - d.detach())
        lk = task_ic.loss(m_ic.head(m_ic.ln_f(zk)), yb)
        gk = list(torch.autograd.grad(lk, l0_params, retain_graph=True))
        err = max(float((g_act - (kv * gd + gv)).abs().max()) for g_act, gd, gv in zip(gk, g_dir, g_via))
        assert err < 1e-5, f"IC-W6.1 k={kv} grad error {err}"
        k_grad_errs[f"k={kv}"] = err

    # IC-W6.2: 1C row-slice exact partition check
    named_ic = [(n, p) for n, p in m_ic.named_parameters() if p.requires_grad]
    params_ic = [p for _, p in named_ic]
    l0_idxs_ic = [i for i, (n, _) in enumerate(named_ic) if n.startswith("blocks.0.")]
    g_all_tot = list(torch.autograd.grad(loss0, params_ic, retain_graph=True))
    g_qk = list(g_all_tot)
    g_vo = list(g_all_tot)
    g_al = list(g_all_tot)
    _apply_sub_group_subtraction(named_ic, g_qk, l0_idxs_ic, g_dir, "qk", 64)
    _apply_sub_group_subtraction(named_ic, g_vo, l0_idxs_ic, g_dir, "valout", 64)
    _apply_sub_group_subtraction(named_ic, g_al, l0_idxs_ic, g_dir, "all_l0", 64)
    # Removed parts must sum exactly to removed all_l0 part (0.0!)
    part_err = max(
        float((((gt - g1) + (gt - g2)) - (gt - ga)).abs().max())
        for gt, g1, g2, ga in zip(g_all_tot, g_qk, g_vo, g_al)
    )
    assert part_err == 0.0, f"IC-W6.2 partition err: {part_err}"
    # Verify Q,K untouched in valout and V untouched in qk
    qkv_w_idx = [i for i, (n, _) in enumerate(named_ic) if n == "blocks.0.attn.qkv.weight"][0]
    assert tuple(params_ic[qkv_w_idx].shape) == (192, 64)
    assert float((g_qk[qkv_w_idx][128:] - g_all_tot[qkv_w_idx][128:]).abs().max()) == 0.0
    assert float((g_vo[qkv_w_idx][:128] - g_all_tot[qkv_w_idx][:128]).abs().max()) == 0.0
    assert float((g_qk[qkv_w_idx][:128] - g_all_tot[qkv_w_idx][:128]).abs().max()) > 1e-5
    assert float((g_vo[qkv_w_idx][128:] - g_all_tot[qkv_w_idx][128:]).abs().max()) > 1e-5

    # IC-W6.3: 1D baseline parity (A1-6, M2a, M2b) + attn_only blocked/detach-early smoke
    m_w6_base10, _, _, _ = train_w6(make_job(CELL_MAP["W6-1A-base"], 300, 2, steps_override=10), dense=False)
    d_base10 = max_w_diff(m_b10, m_w6_base10)
    assert d_base10 == 0.0, f"IC-W6.3 M1-base diff: {d_base10}"

    m_m2a_ref, _, _, _ = p2.train_p2(p2.make_job(p2.CELL_MAP["M2a-lr5e4-base"], 300, 2, steps_override=10))
    j_m2a_std = make_job(CELL_MAP["W6-1D-M2a-blocked"], 300, 2, steps_override=10)
    j_m2a_std["direct_mode"] = "standard"
    m_m2a_w6, _, _, _ = train_w6(j_m2a_std, dense=False)
    d_m2a10 = max_w_diff(m_m2a_ref, m_m2a_w6)
    assert d_m2a10 == 0.0, f"IC-W6.3 M2a diff: {d_m2a10}"

    m_m2b_ref, _, _, _ = p2.train_p2(p2.make_job(p2.CELL_MAP["M2b-d128-base"], 300, 2, steps_override=10))
    j_m2b_std = make_job(CELL_MAP["W6-1D-M2b-blocked"], 300, 2, steps_override=10)
    j_m2b_std["direct_mode"] = "standard"
    m_m2b_w6, _, _, _ = train_w6(j_m2b_std, dense=False)
    d_m2b10 = max_w_diff(m_m2b_ref, m_m2b_w6)
    assert d_m2b10 == 0.0, f"IC-W6.3 M2b diff: {d_m2b10}"

    # A1-6 attn_only blocked & detach-early run cleanly for 10 steps
    m_a16_blk, _, _, st_a16 = train_w6(make_job(CELL_MAP["W6-1D-A16-blocked"], 300, 2, steps_override=10), dense=False)
    assert st_a16[10]["leak_mlp1_rms"] == 0.0 and math.isfinite(st_a16[10]["loss_rep"])

    # IC-W6.4: Post-k grad-decomp matches train_w6(1B) to 0.0 at step 25!
    j_k4 = make_job(CELL_MAP["W6-1B-lr01-k400"], 300, 2, steps_override=25)
    _, _, _, st_k4 = train_w6(j_k4, dense=True)
    gd_k4 = run_grad_decomp_w6((j_k4, 25, 25))
    d_gd_k4_loss = abs(gd_k4["rows"][-1]["loss_rep"] - st_k4[25]["loss_rep"])
    d_gd_k4_r1 = abs(gd_k4["rows"][-1]["r1"] - st_k4[25]["r1"])
    assert d_gd_k4_loss < 1e-6 and d_gd_k4_r1 < 1e-6, f"IC-W6.4 post-k mismatch: {d_gd_k4_loss}, {d_gd_k4_r1}"
    assert gd_k4["max_g_split_err"] < 1e-5 and gd_k4["max_m_split_err"] < 1e-5

    # IC-W6.5: 2C replay matches M1-base at step 50 to 0.0
    _, _, _, st_b50 = w4.train_w4(w4.make_job(w4.CELL_MAP["W4-base-48k"], 300, 2, steps_override=50))
    r2c = run_2c_one((300, 2, 50, 50))
    d_2c_loss = abs(r2c["rows"][-1]["loss_rep"] - st_b50[50]["loss_rep"])
    d_2c_r1 = abs(r2c["rows"][-1]["r1"] - st_b50[50]["r1"])
    assert d_2c_loss == 0.0 and d_2c_r1 == 0.0, f"IC-W6.5 2C mismatch: {d_2c_loss}, {d_2c_r1}"
    assert "no_repeat" in r2c["rows"][-1]["probes"] and "prof_rep" not in r2c["rows"][-1]["probes"]["no_repeat"]

    return {
        "IC_W6_1_fwd0_1b": fwd0_1b,
        "IC_W6_1_k_grad_errs": k_grad_errs,
        "IC_W6_2_1c_partition_err": part_err,
        "IC_W6_3_m1_base_10step": d_base10,
        "IC_W6_3_m2a_10step": d_m2a10,
        "IC_W6_3_m2b_10step": d_m2b10,
        "IC_W6_4_postk_gd_loss_diff": d_gd_k4_loss,
        "IC_W6_4_postk_gd_r1_diff": d_gd_k4_r1,
        "IC_W6_4_postk_max_g_err": gd_k4["max_g_split_err"],
        "IC_W6_4_postk_max_m_err": gd_k4["max_m_split_err"],
        "IC_W6_5_2c_loss50_diff": d_2c_loss,
        "IC_W6_5_2c_r1_50_diff": d_2c_r1,
    }


def run_one(args: tuple[dict[str, Any], str, bool]) -> str:
    job, cache_dir, force = args
    import torch

    cpath = Path(cache_dir) / f"{job['name']}.npz"
    if cpath.exists() and not force:
        return f"cached {job['name']}"

    t0 = time.monotonic()
    model, _, at, stats = train_w6(job, dense=True)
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


def _classify_w6_worker(p_str: str) -> dict[str, Any]:
    """Frozen classifier identical to w5._classify_w5_worker (handles attn_only and blocked forward cleanly)."""
    return w5._classify_w5_worker(p_str)


def _extract_w6_metrics(npz_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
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

        # Step at which band_l0 first crosses 0.80 (useful for 1B k=2 speed check!)
        b0_arr = d["stat_band_l0"]
        cross_idx = np.where(b0_arr >= 0.80)[0]
        step_band_l0_080 = int(steps[cross_idx[0]]) if len(cross_idx) > 0 else None

        b0_600 = _val("stat_band_l0", 600)
        b1_600 = _val("stat_band_l1", 600)
        summary = {
            "r1_step300": _val("stat_r1", 300),
            "r1_step600": _val("stat_r1", 600),
            "r1_step900": _val("stat_r1", 900),
            "r1_step1000": _val("stat_r1", 1000),
            "r1_step1500": _val("stat_r1", 1500),
            "band_l0_step600": b0_600,
            "band_l1_step600": b1_600,
            "l0_band_dom_step600": (bool(b0_600 > b1_600) if (b0_600 is not None and b1_600 is not None) else None),
            "step_band_l0_ge_080": step_band_l0_080,
            "m0_ratio_step600": m0_ratio_600,
            "l1_self_attn_step600": _val("stat_l1_self_attn", 600),
            "leak_mlp1_rms_step600": _val("stat_leak_mlp1_rms", 600),
            "leak_l1_nll_delta_step600": _val("stat_leak_l1_nll_delta", 600),
            "direct_l0_nll_delta_step600": _val("stat_direct_l0_nll_delta", 600),
        }

        curve_steps = [int(s) for s in steps if (s <= 1500 and s % 25 == 0) or (s > 1500 and s % 250 == 0)]
        curve = {
            "steps": curve_steps,
            **{
                k: [_val(f"stat_{k}", s) for s in curve_steps]
                for k in ("loss_rep", "r1", "band_l0", "band_l1", "source_l1")
            },
        }
        return summary, curve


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


def _summarize_gd_cohort(gd_runs: list[dict[str, Any]], *, early_lo: int = 200, early_hi: int = 500) -> dict[str, Any]:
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
            "med_r1": float(np.median([r["r1"] for r in rs])),
            "med_band_l0": float(np.median([r["band_l0"] for r in rs])),
            "med_band_l1": float(np.median([r["band_l1"] for r in rs])),
            "med_m_proj_direct": float(np.median([r["m_proj_direct"] for r in rs])),
            "med_m_proj_via_l1": float(np.median([r["m_proj_via_l1"] for r in rs])),
            "med_step_proj_direct": float(np.median([r["step_proj_direct"] for r in rs])),
            "med_step_proj_via_l1": float(np.median([r["step_proj_via_l1"] for r in rs])),
            "med_direct_share_m": float(np.median(dm)) if dm else None,
            "med_direct_share_step": float(np.median(ds)) if ds else None,
        })

    def _window_stats(lo: int, hi: int) -> dict[str, Any]:
        sum_md, sum_ml, sum_sd, sum_sl = [], [], [], []
        share_m_int, share_s_int = [], []
        share_m_step, share_s_step = [], []
        for rec in gd_runs:
            w = [r for r in rec["rows"] if lo <= r["step"] <= hi]
            sd = sum(r["m_proj_direct"] for r in w)
            sl = sum(r["m_proj_via_l1"] for r in w)
            std = sum(r["step_proj_direct"] for r in w)
            stl = sum(r["step_proj_via_l1"] for r in w)
            sum_md.append(sd); sum_ml.append(sl)
            sum_sd.append(std); sum_sl.append(stl)
            if abs(sd + sl) > 1e-12:
                share_m_int.append(sd / (sd + sl))
            if abs(std + stl) > 1e-12:
                share_s_int.append(std / (std + stl))
            dm = [r["direct_share_m"] for r in w if r["direct_share_m"] is not None]
            ds = [r["direct_share_step"] for r in w if r["direct_share_step"] is not None]
            if dm:
                share_m_step.append(float(np.median(dm)))
            if ds:
                share_s_step.append(float(np.median(ds)))
        return {
            "window": [lo, hi],
            "n_seeds": len(gd_runs),
            "med_sum_m_direct": float(np.median(sum_md)),
            "iqr_sum_m_direct": [float(np.percentile(sum_md, 25)), float(np.percentile(sum_md, 75))],
            "med_sum_m_via_l1": float(np.median(sum_ml)),
            "iqr_sum_m_via_l1": [float(np.percentile(sum_ml, 25)), float(np.percentile(sum_ml, 75))],
            "med_sum_step_direct": float(np.median(sum_sd)),
            "iqr_sum_step_direct": [float(np.percentile(sum_sd, 25)), float(np.percentile(sum_sd, 75))],
            "med_sum_step_via_l1": float(np.median(sum_sl)),
            "iqr_sum_step_via_l1": [float(np.percentile(sum_sl, 25)), float(np.percentile(sum_sl, 75))],
            "direct_pos_m": sum(x > 0 for x in sum_md),
            "direct_neg_m": sum(x < 0 for x in sum_md),
            "via_l1_pos_m": sum(x > 0 for x in sum_ml),
            "via_l1_neg_m": sum(x < 0 for x in sum_ml),
            "direct_pos_step": sum(x > 0 for x in sum_sd),
            "direct_neg_step": sum(x < 0 for x in sum_sd),
            "via_l1_pos_step": sum(x > 0 for x in sum_sl),
            "via_l1_neg_step": sum(x < 0 for x in sum_sl),
            "med_integrated_share_m": float(np.median(share_m_int)) if share_m_int else None,
            "iqr_integrated_share_m": [float(np.percentile(share_m_int, 25)), float(np.percentile(share_m_int, 75))] if share_m_int else None,
            "med_integrated_share_step": float(np.median(share_s_int)) if share_s_int else None,
            "iqr_integrated_share_step": [float(np.percentile(share_s_int, 25)), float(np.percentile(share_s_int, 75))] if share_s_int else None,
            "med_per_step_share_m": float(np.median(share_m_step)) if share_m_step else None,
            "med_per_step_share_step": float(np.median(share_s_step)) if share_s_step else None,
            "seeds_ge_060_step": sum(v >= 0.60 for v in share_s_int),
            "seeds_ge_080_step": sum(v >= 0.80 for v in share_s_int),
        }

    # Compact per-seed window table (so every seed can be audited without bloating git!)
    per_seed = []
    for rec in gd_runs:
        w_e = [r for r in rec["rows"] if early_lo <= r["step"] <= early_hi]
        w_l = [r for r in rec["rows"] if 800 <= r["step"] <= 1500]
        r600 = next((r for r in rec["rows"] if r["step"] == 600), None)
        r1500 = next((r for r in rec["rows"] if r["step"] == 1500), None)
        per_seed.append({
            "seed": rec["seed"],
            "n_head": rec["n_head"],
            "early_sum_m_dir": sum(r["m_proj_direct"] for r in w_e),
            "early_sum_m_l1": sum(r["m_proj_via_l1"] for r in w_e),
            "early_sum_step_dir": sum(r["step_proj_direct"] for r in w_e),
            "early_sum_step_l1": sum(r["step_proj_via_l1"] for r in w_e),
            "late_sum_m_dir": sum(r["m_proj_direct"] for r in w_l),
            "late_sum_m_l1": sum(r["m_proj_via_l1"] for r in w_l),
            "late_sum_step_dir": sum(r["step_proj_direct"] for r in w_l),
            "late_sum_step_l1": sum(r["step_proj_via_l1"] for r in w_l),
            "loss_600": r600["loss_rep"] if r600 else None,
            "r1_600": r600["r1"] if r600 else None,
            "loss_1500": r1500["loss_rep"] if r1500 else None,
            "r1_1500": r1500["r1"] if r1500 else None,
        })

    out: dict[str, Any] = {
        "n_seeds": len(gd_runs),
        "max_g_split_err": max(r["max_g_split_err"] for r in gd_runs),
        "max_m_split_err": max(r["max_m_split_err"] for r in gd_runs),
        "window_early": _window_stats(early_lo, early_hi),
        "window_late_800_1500": _window_stats(800, 1500),
        "step_medians": step_medians,
        "per_seed": per_seed,
    }
    if early_lo != 100:
        out["window_100_500"] = _window_stats(100, 500)
    return out


def _build_gd_cohort_specs() -> list[tuple[str, W6Cell, int, Path, str]]:
    """Return list of (cohort_name, W6Cell_for_gd, early_lo, ref_npz_dir, ref_cell_id)."""
    p1_dir = REPO / "work" / "relay_confirm"
    p2_dir = REPO / "work" / "relay_confirm_phase2"
    w1_dir = REPO / "work" / "relay_lit_controls"
    w4_dir = REPO / "work" / "relay_lit_controls_wave4"
    w6_dir = REPO / "work" / "relay_lit_controls_wave6"

    return [
        # 1A fresh 48 seeds
        ("W6-1A-gd", CELL_MAP["W6-1A-base"], 200, w6_dir, "W6-1A-base"),
        # 1D cross-setting baselines
        ("W6-1D-A16-gd", W6Cell("W6-1D-A16-gd", "1D", seed_block="p1_24", attn_only=True, optimizer="adam",
                                lr=1e-3, weight_decay=0.0, warmup_steps=0), 200, p1_dir, "A1-6"),
        ("W6-1D-M2a-gd", W6Cell("W6-1D-M2a-gd", "1D", seed_block="p2_24", optimizer="adam",
                                lr=5e-4, weight_decay=0.0, warmup_steps=0), 200, p2_dir, "M2a-lr5e4-base"),
        ("W6-1D-M2b-gd", W6Cell("W6-1D-M2b-gd", "1D", seed_block="p2_24", d_model=128, optimizer="adamw",
                                lr=5e-4, weight_decay=0.1, warmup_steps=200), 200, p2_dir, "M2b-d128-base"),
        # 2B throttled arms
        ("W6-2B-lr01-gd", W6Cell("W6-2B-lr01-gd", "2B", target_scope="l0_out", lr_mult=0.10), 200, w1_dir, "LC2-l0out-lr01"),
        ("W6-2B-win0300-gd", W6Cell("W6-2B-win0300-gd", "2B", target_scope="l0_out", lr_mult=0.10, win_start=0, win_end=300),
         200, w4_dir, "W4-win-0-300"),
        ("W6-2B-win300600-gd", W6Cell("W6-2B-win300600-gd", "2B", target_scope="l0_out", lr_mult=0.10, win_start=300, win_end=600),
         200, w4_dir, "W4-win-300-600"),
        # 1B post-k cohorts (all 6!)
        ("W6-1B-base-k025-gd", CELL_MAP["W6-1B-base-k025"], 200, w6_dir, "W6-1B-base-k025"),
        ("W6-1B-base-k050-gd", CELL_MAP["W6-1B-base-k050"], 200, w6_dir, "W6-1B-base-k050"),
        ("W6-1B-base-k200-gd", CELL_MAP["W6-1B-base-k200"], 200, w6_dir, "W6-1B-base-k200"),
        ("W6-1B-lr01-k400-gd", CELL_MAP["W6-1B-lr01-k400"], 200, w6_dir, "W6-1B-lr01-k400"),
        ("W6-1B-lr01-k1000-gd", CELL_MAP["W6-1B-lr01-k1000"], 200, w6_dir, "W6-1B-lr01-k1000"),
        ("W6-1B-win0300-k400-gd", CELL_MAP["W6-1B-win0300-k400"], 200, w6_dir, "W6-1B-win0300-k400"),
    ]


def _check_gd_and_2c_prefixes(gd_by_cohort: dict[str, list[dict[str, Any]]],
                              r2c_runs: list[dict[str, Any]]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for cohort_name, sp, _, ref_dir, ref_cid in _build_gd_cohort_specs():
        runs = gd_by_cohort.get(cohort_name, [])
        for step_t in (600, 1500):
            max_loss_diff = 0.0
            max_r1_diff = 0.0
            checked = 0
            for rec in runs:
                h, s = int(rec["n_head"]), int(rec["seed"])
                pb = ref_dir / f"{ref_cid}_h{h}_s{s}.npz"
                row = next((r for r in rec["rows"] if r["step"] == step_t), None)
                if not pb.exists() or row is None:
                    continue
                with np.load(pb, allow_pickle=True) as db:
                    idx = np.where(db["lc_step"].astype(np.int64) == step_t)[0]
                    if len(idx) == 0:
                        continue
                    ib = int(idx[0])
                    max_loss_diff = max(max_loss_diff, float(abs(row["loss_rep"] - db["stat_loss_rep"][ib])))
                    max_r1_diff = max(max_r1_diff, float(abs(row["r1"] - db["stat_r1"][ib])))
                    checked += 1
            checks[f"{cohort_name}_vs_{ref_cid}_at{step_t}"] = {
                "checked": checked,
                "step": step_t,
                "max_loss_diff": max_loss_diff,
                "max_r1_diff": max_r1_diff,
            }

    # 2C vs cached M1-base
    p2_dir = REPO / "work" / "relay_confirm_phase2"
    for step_t in (600, 1500):
        max_loss_diff, max_r1_diff, checked = 0.0, 0.0, 0
        for rec in r2c_runs:
            h, s = int(rec["n_head"]), int(rec["seed"])
            pb = p2_dir / f"M1-base_h{h}_s{s}.npz"
            row = next((r for r in rec["rows"] if r["step"] == step_t), None)
            if not pb.exists() or row is None:
                continue
            with np.load(pb, allow_pickle=True) as db:
                idx = np.where(db["lc_step"].astype(np.int64) == step_t)[0]
                if len(idx) == 0:
                    continue
                ib = int(idx[0])
                max_loss_diff = max(max_loss_diff, float(abs(row["loss_rep"] - db["stat_loss_rep"][ib])))
                max_r1_diff = max(max_r1_diff, float(abs(row["r1"] - db["stat_r1"][ib])))
                checked += 1
        checks[f"2C_vs_M1-base_at{step_t}"] = {
            "checked": checked,
            "step": step_t,
            "max_loss_diff": max_loss_diff,
            "max_r1_diff": max_r1_diff,
        }
    return checks


def _summarize_2c(r2c_runs: list[dict[str, Any]]) -> dict[str, Any]:
    tags = ("L12", "L16", "L22", "L30", "no_repeat")
    steps = sorted({int(r["step"]) for rec in r2c_runs for r in rec["rows"]})
    step_medians: list[dict[str, Any]] = []
    for st in steps:
        entry: dict[str, Any] = {"step": st}
        for tag in tags:
            arr_t = np.asarray([
                next(r["probes"][tag]["prof_t32_62"] for r in rec["rows"] if r["step"] == st)
                for rec in r2c_runs
            ])  # (24, 41)
            med_t = np.median(arr_t, axis=0)
            entry[tag] = {
                "med_prof_t32_62": [round(float(v), 5) for v in med_t],
                "peak_offset_t32_62": int(np.argmax(med_t[1:]) + 1),  # exclude offset 0
                "peak_val_t32_62": round(float(np.max(med_t[1:])), 5),
                "off11_t32_62": round(float(med_t[11]), 5),
                "med_loss_t32_62": float(np.median([
                    next(r["probes"][tag]["loss_t32_62"] for r in rec["rows"] if r["step"] == st)
                    for rec in r2c_runs
                ])),
                "med_direct_l0_t32_62": float(np.median([
                    next(r["probes"][tag]["direct_l0_t32_62"] for r in rec["rows"] if r["step"] == st)
                    for rec in r2c_runs
                ])),
            }
            if tag != "no_repeat":
                arr_r = np.asarray([
                    next(r["probes"][tag]["prof_rep"] for r in rec["rows"] if r["step"] == st)
                    for rec in r2c_runs
                ])
                med_r = np.median(arr_r, axis=0)
                entry[tag]["med_prof_rep"] = [round(float(v), 5) for v in med_r]
                entry[tag]["peak_offset_rep"] = int(np.argmax(med_r[1:]) + 1)
                entry[tag]["off11_rep"] = round(float(med_r[11]), 5)
                entry[tag]["med_loss_rep"] = float(np.median([
                    next(r["probes"][tag]["loss_rep"] for r in rec["rows"] if r["step"] == st)
                    for rec in r2c_runs
                ]))
                entry[tag]["med_direct_l0_rep"] = float(np.median([
                    next(r["probes"][tag]["direct_l0_rep"] for r in rec["rows"] if r["step"] == st)
                    for rec in r2c_runs
                ]))
        # Cross-probe max L_inf diff on matched t32_62 offsets 1..32 across all 5 probes
        mat = np.asarray([entry[t]["med_prof_t32_62"][1:33] for t in tags])
        max_abs_diff = float(np.max(np.max(mat, axis=0) - np.min(mat, axis=0)))
        rel_diff = float(max_abs_diff / max(float(np.max(mat)), 1e-12))
        entry["cross_probe_max_abs_diff_off1_32"] = round(max_abs_diff, 5)
        entry["cross_probe_rel_diff_off1_32"] = round(rel_diff, 5)
        step_medians.append(entry)

    return {
        "n_seeds": len(r2c_runs),
        "probes": list(tags),
        "step_medians": step_medians,
    }


def analyze_and_save(cache_dir: Path, ic: dict[str, Any], gd_by_cohort: dict[str, list[dict[str, Any]]],
                     r2c_runs: list[dict[str, Any]], wall_total: float,
                     out_json: Path, out_r1_table: Path, out_gd_json: Path,
                     out_curves_json: Path, out_2c_json: Path, workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for cid in DISPLAY_ORDER:
        sp = CELL_MAP[cid]
        for h, s in _seed_pairs_for(sp.seed_block):
            p = cache_dir / f"{cid}_h{h}_s{s}.npz"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}")
            paths.append(str(p))

    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(_classify_w6_worker, paths))

    runs: list[dict[str, Any]] = []
    curves_by_cell: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for p_str, rec in zip(paths, records):
        extra, curve = _extract_w6_metrics(Path(p_str))
        rec_full = {**rec, **extra, "steps": CELL_MAP[rec["cell_id"]].steps}
        runs.append(rec_full)
        curves_by_cell[rec["cell_id"]].append(curve)

    # Cell-level median/IQR trajectory curves (compact & informative)
    curves_summary: dict[str, Any] = {}
    for cid in DISPLAY_ORDER:
        cs = curves_by_cell[cid]
        csteps = cs[0]["steps"]
        cobj: dict[str, Any] = {"steps": csteps, "n": len(cs)}
        for k in ("loss_rep", "r1", "band_l0", "band_l1", "source_l1"):
            arr = np.asarray([[c[k][i] for i in range(len(csteps))] for c in cs], dtype=np.float64)
            cobj[f"{k}_med"] = [round(float(v), 5) for v in np.nanmedian(arr, axis=0)]
            cobj[f"{k}_q25"] = [round(float(v), 5) for v in np.nanpercentile(arr, 25, axis=0)]
            cobj[f"{k}_q75"] = [round(float(v), 5) for v in np.nanpercentile(arr, 75, axis=0)]
        curves_summary[cid] = cobj

    prefix_checks = _check_gd_and_2c_prefixes(gd_by_cohort, r2c_runs)
    gd_summaries: dict[str, Any] = {}
    for cohort_name, _, early_lo, _, _ in _build_gd_cohort_specs():
        gd_summaries[cohort_name] = _summarize_gd_cohort(gd_by_cohort[cohort_name], early_lo=early_lo, early_hi=500)
    summary_2c = _summarize_2c(r2c_runs)

    # Load reference results for paired contrasts
    p1_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_results.json").read_text())
    p2_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_phase2_results.json").read_text())
    w1_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_results.json").read_text())
    w4_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave4_results.json").read_text())
    w5_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave5_results.json").read_text())

    def _ref_bt(res_dict: dict[str, Any], cid: str, seed_lo: int | None = None, seed_hi: int | None = None) -> dict[tuple[int, int], bool]:
        out = {}
        for r in res_dict["runs"]:
            if r["cell_id"] != cid:
                continue
            s = int(r["seed"])
            if seed_lo is not None and not (seed_lo <= s <= seed_hi):
                continue
            is_bt = bool(r["is_bt"]) if "is_bt" in r else bool(r["loss_rep"] < 0.30 and r["deep_decoy_over_clean"] >= 0.90)
            out[(int(r["n_head"]), s)] = is_bt
        return out

    def _ref_r(res_dict: dict[str, Any], cid: str, seed_lo: int | None = None, seed_hi: int | None = None) -> dict[tuple[int, int], bool]:
        out = {}
        for r in res_dict["runs"]:
            if r["cell_id"] != cid:
                continue
            s = int(r["seed"])
            if seed_lo is not None and not (seed_lo <= s <= seed_hi):
                continue
            out[(int(r["n_head"]), s)] = (r["cat"] == "R")
        return out

    ref_m1_bt = _ref_bt(p2_res, "M1-base")
    ref_m1_r = _ref_r(p2_res, "M1-base")
    ref_m2a_bt = _ref_bt(p2_res, "M2a-lr5e4-base")
    ref_m2a_r = _ref_r(p2_res, "M2a-lr5e4-base")
    ref_m2b_bt = _ref_bt(p2_res, "M2b-d128-base")
    ref_m2b_r = _ref_r(p2_res, "M2b-d128-base")
    ref_a16_bt = _ref_bt(p1_res, "A1-6", 1000, 1023)
    ref_a16_r = _ref_r(p1_res, "A1-6", 1000, 1023)
    ref_lr01_bt = _ref_bt(w1_res, "LC2-l0out-lr01")
    ref_w4_0300_bt = _ref_bt(w4_res, "W4-win-0-300")
    ref_w5_de_bt = _ref_bt(w5_res, "W5-direct-detach-early")

    by_cell: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for r in runs:
        by_cell[r["cell_id"]].append(r)

    cells_summary: dict[str, Any] = {}
    r1_table_rows: list[dict[str, Any]] = []

    for cid in DISPLAY_ORDER:
        cr = sorted(by_cell[cid], key=lambda x: (x["n_head"], x["seed"]))
        bt_flags = [bool(r["is_bt"]) for r in cr]
        cats = Counter(r["cat"] for r in cr)
        r1_600s = [r["r1_step600"] for r in cr if r.get("r1_step600") is not None]
        cross_steps = [r["step_band_l0_ge_080"] for r in cr if r.get("step_band_l0_ge_080") is not None]

        # 12-threshold sensitivity scan
        t12 = []
        for lt in (0.25, 0.30, 0.35, 0.50):
            for dt in (0.85, 0.90, 0.95):
                t12.append(sum(r["loss_rep"] < lt and r["deep_decoy_over_clean"] >= dt for r in cr))

        for r, is_bt in zip(cr, bt_flags):
            r1_table_rows.append({
                "name": r["name"],
                "cell_id": cid,
                "group": CELL_MAP[cid].group,
                "n_head": int(r["n_head"]),
                "seed": int(r["seed"]),
                "is_bt": is_bt,
                "cat": r["cat"],
                "relay_delta": int(r["relay_delta"]),
                "loss_rep": float(r["loss_rep"]),
                "deep_decoy_over_clean": float(r["deep_decoy_over_clean"]),
                "r1_step300": r["r1_step300"],
                "r1_step600": r["r1_step600"],
                "r1_step1000": r["r1_step1000"],
                "band_l0_step600": r["band_l0_step600"],
                "band_l1_step600": r["band_l1_step600"],
                "l0_band_dom_step600": r["l0_band_dom_step600"],
                "step_band_l0_ge_080": r["step_band_l0_ge_080"],
                "l1_self_attn_step600": r["l1_self_attn_step600"],
                "leak_mlp1_rms_step600": r["leak_mlp1_rms_step600"],
                "leak_l1_nll_delta_step600": r["leak_l1_nll_delta_step600"],
                "direct_l0_nll_delta_step600": r["direct_l0_nll_delta_step600"],
            })

        n_bt = sum(bt_flags)
        bt_r1_ge = sum(1 for r in cr if r["is_bt"] and r.get("r1_step600") is not None and r["r1_step600"] >= 1.20)
        l0_dom = sum(1 for r in cr if r.get("l0_band_dom_step600"))
        band_acc = sum(1 for r in cr if r.get("l0_band_dom_step600") is not None and (not r["l0_band_dom_step600"]) == r["is_bt"])

        cells_summary[cid] = {
            "group": CELL_MAP[cid].group,
            "n": len(cr),
            "bt_all": n_bt,
            "bt_h2": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 2),
            "bt_h4": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 4),
            "cats": {k: cats.get(k, 0) for k in ("T_beh", "R", "U", "S", "M")},
            "l0_band_dom_step600": l0_dom,
            "bt_with_r1_600_ge_120": bt_r1_ge,
            "band_l1_gt_l0_rule_correct": band_acc,
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy_ratio": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_r1_step600": float(np.median(r1_600s)) if r1_600s else None,
            "med_band_l0_step600": float(np.median([r["band_l0_step600"] for r in cr])),
            "med_band_l1_step600": float(np.median([r["band_l1_step600"] for r in cr])),
            "med_step_band_l0_ge_080": float(np.median(cross_steps)) if cross_steps else None,
            "n_band_l0_ge_080": len(cross_steps),
            "thresh12_range": [min(t12), max(t12)],
            "note": CELL_MAP[cid].note,
        }

    def _bt_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell[cid]}

    def _r_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in by_cell[cid]}

    k48 = sorted(_bt_map("W6-1A-base").keys())
    k24 = sorted(_bt_map("W6-1B-base-k025").keys())
    k_a16 = sorted(_bt_map("W6-1D-A16-blocked").keys())

    contrasts = {
        # 1A (48 fresh seeds)
        "1A_blocked_vs_base_bt": _mcnemar_exact([_bt_map("W6-1A-base")[k] for k in k48], [_bt_map("W6-1A-blocked")[k] for k in k48]),
        "1A_blocked_vs_base_relay": _mcnemar_exact([_r_map("W6-1A-base")[k] for k in k48], [_r_map("W6-1A-blocked")[k] for k in k48]),
        "1A_detach_early_vs_base_bt": _mcnemar_exact([_bt_map("W6-1A-base")[k] for k in k48], [_bt_map("W6-1A-detach-early")[k] for k in k48]),
        "1A_l0out_lr01_vs_base_bt": _mcnemar_exact([_bt_map("W6-1A-base")[k] for k in k48], [_bt_map("W6-1A-l0out-lr01")[k] for k in k48]),
        # 1B (24 seeds)
        "1B_base_k025_vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in k24], [_bt_map("W6-1B-base-k025")[k] for k in k24]),
        "1B_base_k050_vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in k24], [_bt_map("W6-1B-base-k050")[k] for k in k24]),
        "1B_lr01_k400_vs_lr01_bt": _mcnemar_exact([ref_lr01_bt[k] for k in k24], [_bt_map("W6-1B-lr01-k400")[k] for k in k24]),
        "1B_lr01_k1000_vs_lr01_bt": _mcnemar_exact([ref_lr01_bt[k] for k in k24], [_bt_map("W6-1B-lr01-k1000")[k] for k in k24]),
        "1B_win0300_k400_vs_win0300_bt": _mcnemar_exact([ref_w4_0300_bt[k] for k in k24], [_bt_map("W6-1B-win0300-k400")[k] for k in k24]),
        # 1C (24 seeds)
        "1C_sub_qk_vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in k24], [_bt_map("W6-1C-sub-qk")[k] for k in k24]),
        "1C_sub_qk_vs_sub_valout_bt": _mcnemar_exact([_bt_map("W6-1C-sub-valout")[k] for k in k24], [_bt_map("W6-1C-sub-qk")[k] for k in k24]),
        "1C_sub_all_l0_vs_m1_base_bt": _mcnemar_exact([ref_m1_bt[k] for k in k24], [_bt_map("W6-1C-sub-all-l0")[k] for k in k24]),
        "1C_sub_all_l0_vs_detach_early_bt": _mcnemar_exact([ref_w5_de_bt[k] for k in k24], [_bt_map("W6-1C-sub-all-l0")[k] for k in k24]),
        # 1D (24 seeds each)
        "1D_A16_blocked_vs_base_bt": _mcnemar_exact([ref_a16_bt[k] for k in k_a16], [_bt_map("W6-1D-A16-blocked")[k] for k in k_a16]),
        "1D_A16_blocked_vs_base_relay": _mcnemar_exact([ref_a16_r[k] for k in k_a16], [_r_map("W6-1D-A16-blocked")[k] for k in k_a16]),
        "1D_A16_detach_early_vs_base_bt": _mcnemar_exact([ref_a16_bt[k] for k in k_a16], [_bt_map("W6-1D-A16-detach-early")[k] for k in k_a16]),
        "1D_M2a_blocked_vs_base_bt": _mcnemar_exact([ref_m2a_bt[k] for k in k24], [_bt_map("W6-1D-M2a-blocked")[k] for k in k24]),
        "1D_M2a_blocked_vs_base_relay": _mcnemar_exact([ref_m2a_r[k] for k in k24], [_r_map("W6-1D-M2a-blocked")[k] for k in k24]),
        "1D_M2a_detach_early_vs_base_bt": _mcnemar_exact([ref_m2a_bt[k] for k in k24], [_bt_map("W6-1D-M2a-detach-early")[k] for k in k24]),
        "1D_M2b_blocked_vs_base_bt": _mcnemar_exact([ref_m2b_bt[k] for k in k24], [_bt_map("W6-1D-M2b-blocked")[k] for k in k24]),
        "1D_M2b_blocked_vs_base_relay": _mcnemar_exact([ref_m2b_r[k] for k in k24], [_r_map("W6-1D-M2b-blocked")[k] for k in k24]),
        "1D_M2b_detach_early_vs_base_bt": _mcnemar_exact([ref_m2b_bt[k] for k in k24], [_bt_map("W6-1D-M2b-detach-early")[k] for k in k24]),
    }

    payload = {
        "meta": {
            "spec": "docs/results/relay_lit_controls_wave6_spec.md",
            "host": platform.node(),
            "n_full_runs": len(runs),
            "n_gd_cohorts": len(gd_summaries),
            "n_2c_seeds": len(r2c_runs),
            "wall_total_s": round(wall_total, 2),
        },
        "integrity_checks": ic,
        "prefix_checks": prefix_checks,
        "cells": cells_summary,
        "contrasts": contrasts,
        "grad_decomp_window_overview": {
            cname: {
                "early": g["window_early"],
                "late": g["window_late_800_1500"],
                "max_g_split_err": g["max_g_split_err"],
                "max_m_split_err": g["max_m_split_err"],
            }
            for cname, g in gd_summaries.items()
        },
        "runs": runs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_r1_table.write_text(json.dumps(r1_table_rows, indent=2), encoding="utf-8")
    out_gd_json.write_text(json.dumps(gd_summaries, indent=2), encoding="utf-8")
    out_curves_json.write_text(json.dumps(curves_summary, indent=1), encoding="utf-8")
    out_2c_json.write_text(json.dumps(summary_2c, indent=1), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=84)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "work" / "relay_lit_controls_wave6")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave6_results.json")
    ap.add_argument("--out-r1-table", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave6_r1_600_table.json")
    ap.add_argument("--out-gd-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave6_grad_decomp.json")
    ap.add_argument("--out-curves-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave6_early_curves_summary.json")
    ap.add_argument("--out-2c-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave6_pos_profile_2c.json")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ic = verify_ic_wave6()
    print("IC-W6.1..5 PASSED:", json.dumps(ic, indent=2), flush=True)
    if args.check_only:
        return

    # Schedule longest-first: M2b (d=128) -> d=64 MLP (1A, 1B, 1C, M2a) -> A1-6 (attn_only, fastest)
    sched_cells = (
        [c for c in WAVE6_CELLS if c.d_model == 128]
        + [c for c in WAVE6_CELLS if c.d_model == 64 and not c.attn_only]
        + [c for c in WAVE6_CELLS if c.attn_only]
    )
    all_jobs: list[dict[str, Any]] = []
    for sp in sched_cells:
        for h, s in _seed_pairs_for(sp.seed_block):
            all_jobs.append(make_job(sp, s, h))

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    gd_cache = args.cache_dir / "grad_decomp_all_cohorts.json"
    c2_cache = args.cache_dir / "pos_profile_2c_24seeds.json"

    if not args.analyze_only:
        print(f"Launching {len(all_jobs)} Wave-6 full 12k runs on {args.jobs} workers -> {args.cache_dir}", flush=True)
        work = [(j, str(args.cache_dir), args.force) for j in all_jobs]
        with Pool(processes=args.jobs) as pool:
            for idx, msg in enumerate(pool.imap_unordered(run_one, work), 1):
                if idx % 24 == 0 or idx == len(all_jobs):
                    print(f"  [{idx:3d}/{len(all_jobs)}] ({time.perf_counter() - t0:.1f}s) {msg}", flush=True)

        # All 13 short 1,500-step gradient decomposition cohorts (336 short runs, ~1-2 min on 84 cores!)
        gd_tasks: list[tuple[dict[str, Any], int, int]] = []
        for cohort_name, sp, _, _, _ in _build_gd_cohort_specs():
            for h, s in _seed_pairs_for(sp.seed_block):
                j = make_job(sp, s, h, steps_override=1500, name_override=f"{cohort_name}_h{h}_s{s}")
                j["cell_id"] = cohort_name
                gd_tasks.append((j, 1500, 25))
        print(f"Running {len(gd_tasks)} short 1,500-step grad-decomp diagnostics (13 cohorts)...", flush=True)
        with Pool(processes=min(args.jobs, len(gd_tasks))) as pool:
            gd_flat = list(pool.map(run_grad_decomp_w6, gd_tasks))
        gd_by_cohort: dict[str, list[dict[str, Any]]] = {}
        for rec in gd_flat:
            gd_by_cohort.setdefault(rec["cohort"], []).append(rec)
        for k in gd_by_cohort:
            gd_by_cohort[k].sort(key=lambda r: (r["n_head"], r["seed"]))
        gd_cache.write_text(json.dumps(gd_by_cohort), encoding="utf-8")
        print(f"  All 13 grad-decomp cohorts done ({time.perf_counter() - t0:.1f}s)", flush=True)

        # 2C: 24-seed fixed-L & no-repeat offset profile replay (1,500 steps, every 50 steps)
        print("Running 24-seed 2C position-shortcut offset profile replay (1,500 steps)...", flush=True)
        t2c = [(s, h, 1500, 50) for h, s in _seed_pairs_for("p2_24")]
        with Pool(processes=min(24, args.jobs)) as pool:
            r2c_runs = list(pool.map(run_2c_one, t2c))
        r2c_runs.sort(key=lambda r: (r["n_head"], r["seed"]))
        c2_cache.write_text(json.dumps(r2c_runs), encoding="utf-8")
        print(f"  2C replay done ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        gd_by_cohort = json.loads(gd_cache.read_text(encoding="utf-8"))
        r2c_runs = json.loads(c2_cache.read_text(encoding="utf-8"))

    payload = analyze_and_save(
        args.cache_dir, ic, gd_by_cohort, r2c_runs, time.perf_counter() - t0,
        args.out_json, args.out_r1_table, args.out_gd_json, args.out_curves_json, args.out_2c_json,
        workers=min(32, args.jobs),
    )

    print("\n=== Wave 6 Summary (19 Cells, 552 Runs) ===", flush=True)
    for cid in DISPLAY_ORDER:
        c = payload["cells"][cid]
        print(
            f"{cid:24s} [{c['group']}]: {c['bt_all']:2d}/{c['n']} (2h={c['bt_h2']:2d}, 4h={c['bt_h4']:2d}) "
            f"cats={c['cats']} med_loss={c['med_loss_rep']:.3f} r1@600={c['med_r1_step600']:.3f} "
            f"L0dom={c['l0_band_dom_step600']:2d}/{c['n']} t12={c['thresh12_range']}",
            flush=True,
        )
    print("\n=== Grad-Decomp Overview (Early 200-500 / Late 800-1500) ===", flush=True)
    for cname, g in payload["grad_decomp_window_overview"].items():
        e, l = g["early"], g["late"]
        print(
            f"  {cname:24s}: early step_dir={e['med_sum_step_direct']:+.3f} (pos {e['direct_pos_step']}/{e['n_seeds']}) "
            f"via_l1={e['med_sum_step_via_l1']:+.3f} share={e['med_integrated_share_step']} | "
            f"late dir={l['med_sum_step_direct']:+.3f} (neg {l['direct_neg_step']}/{l['n_seeds']}) "
            f"via_l1={l['med_sum_step_via_l1']:+.3f} (pos {l['via_l1_pos_step']}/{l['n_seeds']})",
            flush=True,
        )
    bad_p = {k: v for k, v in payload["prefix_checks"].items() if v["max_loss_diff"] > 0.0 or v["max_r1_diff"] > 0.0}
    print(f"Prefix checks: {len(payload['prefix_checks'])} total, nonzero={len(bad_p)}", flush=True)


if __name__ == "__main__":
    main()
