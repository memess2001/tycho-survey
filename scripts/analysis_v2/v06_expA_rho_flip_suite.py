"""Experiment A (Step 1): Same-Task `rho` Sign-Flip Confirmation Suite.

Pre-registered spec: `docs/results/v06_expA_rho_flip_spec.md`
Advisor Claude check & predictions: `notes/v06_step3_and_expA_check_2026-12-15.md` (`390c36e`)

Components (confirmation seeds 1048..1071: 2h 1048..1059 + 4h 1060..1071):
  1. Confirmation early-`rho` accounting (48 x 500-step closed first-order replays):
       - V06-ExpA-o1-base  (o=1,  q=0.25)
       - V06-ExpA-o20-base (o=20, q=0.25)
     with mandatory q=0 bit-exact parity check against `v06_measure_rho.py` / `relay_band_accounting.json`.
  2. Primary 2 x 3 full 12k confirmation suite (6 x 24 = 144 runs):
       - V06-ExpA-o1-base,  V06-ExpA-o1-blocked (0..12k),  V06-ExpA-o1-blk-early ([0, 1000))
       - V06-ExpA-o20-base, V06-ExpA-o20-blocked (0..12k), V06-ExpA-o20-blk-early ([0, 1000))
  3. Density-matched null controls (2 x 24 = 48 runs, outside 6-test Holm family):
       - V06-ExpA-p75-base (p_repeat=0.75), V06-ExpA-p75-blocked (p_repeat=0.75, blocked 0..12k)

Cache (isolated): work/v06_expA_rho_flip_suite/
Outputs:
  - docs/results/v2_analysis/v06_expA_rho_confirm.json
  - docs/results/v2_analysis/v06_expA_results.json
  - docs/results/v2_analysis/v06_expA_early_curves_summary.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
import types
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    p = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pilot = _load("v06_expA_rho_flip_pilot")
mr = _load("v06_measure_rho")
w7 = _load("relay_lit_controls_wave7")
p2 = w7.p2
an = w7.an
rc = w7.rc

CACHE_DIR = REPO / "work" / "v06_expA_rho_flip_suite"
OUT_RHO = REPO / "docs" / "results" / "v2_analysis" / "v06_expA_rho_confirm.json"
OUT_RESULTS = REPO / "docs" / "results" / "v2_analysis" / "v06_expA_results.json"
OUT_EARLY = REPO / "docs" / "results" / "v2_analysis" / "v06_expA_early_curves_summary.json"
BA_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_band_accounting.json"

SEEDS_H2 = list(range(1048, 1060))
SEEDS_H4 = list(range(1060, 1072))
SEEDS_ALL = SEEDS_H2 + SEEDS_H4
N_HEAD = {**{s: 2 for s in SEEDS_H2}, **{s: 4 for s in SEEDS_H4}}

Q_LOCKED = 0.25
RULE_START_T = pilot.RULE_START_T
PI_SEED = pilot.PI_SEED

EXPA_STAT_KEYS = tuple(w7.W7_STAT_KEYS) + ("prev1_l0", "loss_rule")

THRESH_LOSSES = (0.25, 0.30, 0.40, 0.50)
THRESH_DECOYS = (0.85, 0.90, 0.95)


@dataclass(frozen=True)
class ExpACell:
    cell_id: str
    role: str              # "primary" or "density_ctrl"
    mode: str              # "rule" or "p75"
    offset_o: int | None   # 1, 20, or None (for p75)
    q: float = Q_LOCKED
    block_mode: str = "standard"   # "standard", "blocked", "blk_early"
    switch_step: int = 1000
    steps: int = 12_000
    note: str = ""


EXPA_CELLS: list[ExpACell] = [
    ExpACell("V06-ExpA-o1-base", "primary", "rule", 1, Q_LOCKED, "standard",
             note="o=1, q=0.25, intact direct path (rho > 0)"),
    ExpACell("V06-ExpA-o1-blocked", "primary", "rule", 1, Q_LOCKED, "blocked",
             note="o=1, q=0.25, Layer-0 direct path blocked 0..12k"),
    ExpACell("V06-ExpA-o1-blk-early", "primary", "rule", 1, Q_LOCKED, "blk_early", 1000,
             note="o=1, q=0.25, Layer-0 direct path blocked [0, 1000) only"),
    ExpACell("V06-ExpA-o20-base", "primary", "rule", 20, Q_LOCKED, "standard",
             note="o=20, q=0.25, intact direct path (rho <= 0)"),
    ExpACell("V06-ExpA-o20-blocked", "primary", "rule", 20, Q_LOCKED, "blocked",
             note="o=20, q=0.25, Layer-0 direct path blocked 0..12k"),
    ExpACell("V06-ExpA-o20-blk-early", "primary", "rule", 20, Q_LOCKED, "blk_early", 1000,
             note="o=20, q=0.25, Layer-0 direct path blocked [0, 1000) only"),
    ExpACell("V06-ExpA-p75-base", "density_ctrl", "p75", None, Q_LOCKED, "standard",
             note="Density control: p_repeat=0.75 (25% uniform non-repeat sequences), standard"),
    ExpACell("V06-ExpA-p75-blocked", "density_ctrl", "p75", None, Q_LOCKED, "blocked",
             note="Density control: p_repeat=0.75, Layer-0 direct path blocked 0..12k"),
]
CELL_MAP = {c.cell_id: c for c in EXPA_CELLS}


def make_job(sp: ExpACell, seed: int, n_head: int, steps_override: int | None = None) -> dict[str, Any]:
    steps = sp.steps if steps_override is None else steps_override
    p_rep_cfg = (1.0 - sp.q) if sp.mode == "p75" else 1.0
    return {
        "name": f"{sp.cell_id}_h{n_head}_s{seed}",
        "cell_id": sp.cell_id,
        "role": sp.role,
        "mode": sp.mode,
        "offset_o": sp.offset_o,
        "q": float(sp.q),
        "block_mode": sp.block_mode,
        "switch_step": int(sp.switch_step),
        "seed": int(seed),
        "n_head": int(n_head),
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
            "n_head": int(n_head),
            "n_layer": 2,
            "p_repeat": float(p_rep_cfg),
            "data_seed": int(seed),
        },
        "train": {
            "steps": int(steps),
            "batch_size": 32,
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 0.1,
            "warmup_steps": 200,
            "lr_schedule": "constant",
        },
    }


def make_rule_probe(offset_o: int, n_seq: int = 128):
    """Fixed deterministic rule-sequence probe set for evaluating loss_rule on t in [20, 62]."""
    import torch

    pi = pilot.make_single_cycle_perm(64, PI_SEED)
    g = torch.Generator().manual_seed(9_000_000 + int(offset_o))
    xr = torch.randint(0, 64, (n_seq, 64), generator=g)
    for t in range(RULE_START_T, 63):
        xr[:, t + 1] = pi[xr[:, t - offset_o]]
    return xr[:, :-1].contiguous(), xr[:, 1:].contiguous()


def install_expA_forward(model) -> None:
    """Install runtime-switchable direct-path blocking (`model._block_direct`)."""
    import torch

    model._block_direct = False

    def forward(self, idx, return_hidden: bool = False):
        T = idx.shape[-1]
        h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = self.causal_mask[:T, :T]
        states = [h]
        h0 = h
        for i, block in enumerate(self.blocks):
            h = block(h, mask)
            states.append(h)
            if i == 0:
                h1 = h
        h_out = (h - (h1 - h0)) if self._block_direct else h
        logits = self.head(self.ln_f(h_out))
        return (logits, states) if return_hidden else logits

    model.forward = types.MethodType(forward, model)


def measure_stats_expA(model, task, rule_probe: tuple | None, *, eval_blocked: bool) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    pr = task._probe
    x, y, rep_t = pr["x"], pr["y"], pr["rep"]
    rep, src = rep_t.numpy(), pr["src"].numpy()
    bi, ti = np.nonzero(rep)

    out: dict[str, float] = {}
    with torch.no_grad():
        T = x.shape[1]
        cmask = model.causal_mask[:T, :T]
        h0 = model.tok(x) + model.pos(torch.arange(T, device=x.device))
        b0, b1 = model.blocks[0], model.blocks[1]

        b0.attn.record = []
        try:
            y0 = b0.attn(b0.ln1(h0), cmask)
            att0 = b0.attn.record[0].numpy()
        finally:
            b0.attn.record = None

        h_mid0 = h0 + y0
        m0 = b0.mlp(b0.ln2(h_mid0))
        rms_m0 = float(torch.sqrt((m0[rep_t] ** 2).mean()))
        h1 = h_mid0 + m0
        d = h1 - h0

        b1.attn.record = []
        try:
            a1 = b1.attn(b1.ln1(h1), cmask)
            att1 = b1.attn.record[0].numpy()
        finally:
            b1.attn.record = None

        mlp1_full = b1.mlp(b1.ln2(h1 + a1))
        mlp1_nod = b1.mlp(b1.ln2(h0 + a1))
        h2 = h1 + a1 + mlp1_full
        num = float(torch.sqrt(((mlp1_full[rep_t] - mlp1_nod[rep_t]) ** 2).mean()))
        den = float(torch.sqrt((mlp1_full[rep_t] ** 2).mean()))
        leak_mlp1_rms = num / max(den, 1e-12)
        d1 = h2 - h1

        for att, tag in ((att0, "l0"), (att1, "l1")):
            band = np.zeros((len(bi), att.shape[1]))
            for dd in range(task.rep_min - 1, task.rep_max):
                ok = ti >= dd
                band[ok] += att[bi[ok], :, ti[ok], ti[ok] - dd]
            out[f"band_{tag}"] = float(band.mean())
            out[f"source_{tag}"] = float(att[bi, :, ti, src[bi, ti]].mean())

        out["prev1_l0"] = float(att0[bi, :, ti, ti - 1].mean())
        out["max_src_upper_head"] = float(att1[bi, :, ti, src[bi, ti]].mean(axis=0).max())
        out["l1_self_attn"] = float(att1[bi, :, ti, ti].mean())

        rms_emb = float(torch.sqrt((h0[rep_t] ** 2).mean()))
        rms_y0 = float(torch.sqrt((y0[rep_t] ** 2).mean()))
        out["rms_emb"] = rms_emb
        out["rms_y0"] = rms_y0
        out["rms_m0"] = rms_m0
        out["r1"] = rms_y0 / rms_emb if rms_emb > 0 else float("nan")

        def _rep_nll(h_state) -> float:
            logp = model.head(model.ln_f(h_state)).log_softmax(dim=-1)
            nll = -logp.gather(-1, y[..., None])[..., 0].double()
            return float(nll[rep_t].mean())

        nll_full = _rep_nll(h2)
        nll_nod = _rep_nll(h2 - d)
        h_eval = (h2 - d) if eval_blocked else h2
        nll_eval = nll_nod if eval_blocked else nll_full
        out["loss_rep"] = nll_eval
        out["direct_l0_nll_delta"] = nll_nod - nll_full
        out["l1_write_nll_delta"] = _rep_nll(h_eval - d1) - nll_eval
        out["leak_mlp1_rms"] = leak_mlp1_rms
        out["leak_l1_nll_delta"] = _rep_nll(h_eval - mlp1_full + mlp1_nod) - nll_eval

        if rule_probe is not None:
            xr_p, yr_p = rule_probe
            prev_blk = model._block_direct
            model._block_direct = eval_blocked
            logits_r = model(xr_p)[:, RULE_START_T:, :]
            model._block_direct = prev_blk
            out["loss_rule"] = float(F.cross_entropy(logits_r.reshape(-1, 64), yr_p[:, RULE_START_T:].reshape(-1)))
        else:
            out["loss_rule"] = float("nan")
    return out


def run_rho_confirm_one(args: tuple[int, float, int, int]) -> dict[str, Any]:
    """Closed first-order `rho` accounting for confirmation seeds (exact M1 config)."""
    offset_o, q, seed, steps = args
    import torch
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import ADAM_EPS, LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    nh = N_HEAD[seed]
    cfg = {
        "vocab": 64, "seq_len": 64, "d_model": 64, "n_head": nh, "n_layer": 2,
        "mlp_ratio": 4, "attn_only": False, "rep_min": 12, "rep_max": 32,
        "p_repeat": 1.0, "layout": "single", "probe_size": 128, "data_seed": int(seed),
    }
    tc = TrainConfig.from_dict({
        "steps": 12_000, "batch_size": 32, "optimizer": "adamw", "lr": 1e-3,
        "weight_decay": 0.1, "warmup_steps": 200, "lr_schedule": "constant",
    })
    task = make_task("induction", cfg, seed)
    model = task.build_model()
    model.train()

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    index = {n: i for i, (n, _) in enumerate(named)}
    opt = LeanOptimizer(params, tc)

    emb_names = ["tok.weight", "pos.weight"]
    emb_tags = ("tok", "pos")
    att_names = ["blocks.0.ln1.weight", "blocks.0.ln1.bias", "blocks.0.attn.qkv.weight", "blocks.0.attn.qkv.bias"]
    emb = [params[index[n]] for n in emb_names]
    att = [params[index[n]] for n in att_names]
    tracked = emb + att
    tracked_idx = [index[n] for n in emb_names + att_names]

    PATHS_EMB = ("identity", "l0_direct", "l1_only", "l0_then_l1")
    PATHS_ATT = ("l0_direct", "via_l1")
    m_emb = {p: [torch.zeros_like(t) for t in emb] for p in PATHS_EMB}
    m_att = {p: [torch.zeros_like(t) for t in att] for p in PATHS_ATT}
    beta1, beta2 = float(tc.beta1), float(tc.beta2)

    pr = task._probe
    xp, _, rep = pr["x"], pr["y"], pr["rep"].numpy()
    Tp = xp.shape[1]
    cmask = model.causal_mask[:Tp, :Tp]
    bi, ti, om_band, om_prev1 = mr._masks(task, rep, Tp)
    b0, b1 = model.blocks[0], model.blocks[1]
    pos_idx = torch.arange(Tp)

    def targets_and_grads():
        h0 = model.tok(xp) + model.pos(pos_idx)
        att0 = mr._attn_matrix(b0, h0, cmask)
        att_rep = att0[bi, :, ti, :]
        band = (att_rep * om_band[:, None, :]).sum(dim=-1).mean()
        prev1 = (att_rep * om_prev1[:, None, :]).sum(dim=-1).mean()
        u_band = [g.detach() for g in torch.autograd.grad(band, tracked, retain_graph=True)]
        u_prev = [g.detach() for g in torch.autograd.grad(prev1, tracked)]
        return float(band.detach()), float(prev1.detach()), u_band, u_prev

    pi = pilot.make_single_cycle_perm(64, PI_SEED)
    gen = torch_generator(seed, "data")
    rule_gen = torch_generator(seed, f"expA_rule_o{offset_o}_q{int(round(q * 1000))}")

    keys = ([f"{e}/{p}" for e in emb_tags for p in PATHS_EMB] + [f"att/{p}" for p in PATHS_ATT]
            + [f"{e}/wd" for e in emb_tags] + ["att/wd"])
    per_step_band = {k: np.zeros(steps, dtype=np.float64) for k in keys}
    per_step_prev = {k: np.zeros(steps, dtype=np.float64) for k in keys}
    band_series = np.zeros(steps + 1, dtype=np.float64)
    prev_series = np.zeros(steps + 1, dtype=np.float64)
    max_split_err = 0.0

    band_now, prev_now, u_band, u_prev = targets_and_grads()
    band_series[0] = band_now
    prev_series[0] = prev_now

    for step in range(steps):
        x, y = pilot.sample_batch_expA(task, tc.batch_size, gen, rule_gen, pi, offset_o, q)
        Tb = x.shape[-1]
        mask = model.causal_mask[:Tb, :Tb]
        h0 = model.tok(x) + model.pos(torch.arange(Tb))
        h1 = b0(h0, mask)
        d = h1 - h0
        h2 = b1(h1, mask)
        loss = task.loss(model.head(model.ln_f(h2)), y)

        grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
        g_h2 = torch.autograd.grad(loss, h2, retain_graph=True)[0]
        g_h1 = torch.autograd.grad(loss, h1, retain_graph=True)[0]
        g_l1 = g_h1 - g_h2

        ga_dir = torch.autograd.grad(d, att, grad_outputs=g_h2, retain_graph=True)
        ge_id = torch.autograd.grad(h0, emb, grad_outputs=g_h2, retain_graph=True)
        ge_dir = torch.autograd.grad(d, emb, grad_outputs=g_h2, retain_graph=True)
        ge_l1 = torch.autograd.grad(h0, emb, grad_outputs=g_l1, retain_graph=True)
        tot_att = [grads[index[n]] for n in att_names]
        tot_emb = [grads[index[n]] for n in emb_names]
        ga = {"l0_direct": ga_dir, "via_l1": [t - a for t, a in zip(tot_att, ga_dir)]}
        ge = {
            "identity": ge_id,
            "l0_direct": ge_dir,
            "l1_only": ge_l1,
            "l0_then_l1": [t - a - b - c for t, a, b, c in zip(tot_emb, ge_id, ge_dir, ge_l1)],
        }
        if step % 100 == 0:
            chk_a = torch.autograd.grad(d, att, grad_outputs=g_l1, retain_graph=True)
            chk_e2 = torch.autograd.grad(d, emb, grad_outputs=g_l1, retain_graph=True)
            err = max(
                max(float((c - v).abs().max()) for c, v in zip(chk_a, ga["via_l1"])),
                max(float((c2 - v).abs().max()) for c2, v in zip(chk_e2, ge["l0_then_l1"])),
            )
            max_split_err = max(max_split_err, err)

        lr = lr_at(step, tc)
        before = [p.detach().clone() for p in tracked]
        opt.step(grads, lr)

        with torch.no_grad():
            for p in PATHS_EMB:
                for mk, gk in zip(m_emb[p], ge[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            for p in PATHS_ATT:
                for mk, gk in zip(m_att[p], ga[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            t_now = opt.t
            scale = -(lr / (1.0 - beta1 ** t_now))
            bc2 = (1.0 - beta2 ** t_now) ** 0.5
            denoms = [opt.exp_avg_sq[gi].sqrt() / bc2 + ADAM_EPS for gi in tracked_idx]
            n_emb = len(emb)
            wd = lr * float(tc.weight_decay)

            for per_step_tgt, u_tgt in ((per_step_band, u_band), (per_step_prev, u_prev)):
                for p in PATHS_EMB:
                    for e, mk, dn, uk in zip(emb_tags, m_emb[p], denoms[:n_emb], u_tgt[:n_emb]):
                        per_step_tgt[f"{e}/{p}"][step] = float((scale * mk / dn * uk).sum())
                for p in PATHS_ATT:
                    per_step_tgt[f"att/{p}"][step] = sum(
                        float((scale * mk / dn * uk).sum())
                        for mk, dn, uk in zip(m_att[p], denoms[n_emb:], u_tgt[n_emb:])
                    )
                for e, b, uk in zip(emb_tags, before[:n_emb], u_tgt[:n_emb]):
                    per_step_tgt[f"{e}/wd"][step] = float((-wd * b * uk).sum())
                per_step_tgt["att/wd"][step] = sum(
                    float((-wd * b * uk).sum()) for b, uk in zip(before[n_emb:], u_tgt[n_emb:])
                )

        band_now, prev_now, u_band, u_prev = targets_and_grads()
        band_series[step + 1] = band_now
        prev_series[step + 1] = prev_now

    def win_dir(per_step_tgt, lo, hi):
        return float(per_step_tgt["att/l0_direct"][lo:hi].sum() + per_step_tgt["tok/l0_direct"][lo:hi].sum() + per_step_tgt["pos/l0_direct"][lo:hi].sum())

    def win_fo(per_step_tgt, lo, hi):
        return float(sum(per_step_tgt[k][lo:hi].sum() for k in keys))

    wins = {}
    for lo, hi in ((0, 300), (200, 350), (200, 500), (0, 500)):
        if hi > steps:
            continue
        db = win_dir(per_step_band, lo, hi)
        dp = win_dir(per_step_prev, lo, hi)
        denom = abs(dp) + abs(db)
        act_b = float(band_series[hi] - band_series[lo])
        fo_b = win_fo(per_step_band, lo, hi)
        act_p = float(prev_series[hi] - prev_series[lo])
        fo_p = win_fo(per_step_prev, lo, hi)
        wins[f"{lo}-{hi}"] = {
            "D_band": db,
            "D_prev": dp,
            "rho": (dp / denom) if denom > 0 else float("nan"),
            "band_actual": act_b,
            "band_fo": fo_b,
            "band_closure": (fo_b / act_b) if abs(act_b) > 1e-6 else float("nan"),
            "prev1_actual": act_p,
            "prev1_fo": fo_p,
            "prev1_closure": (fo_p / act_p) if abs(act_p) > 1e-6 else float("nan"),
        }

    return {
        "offset_o": offset_o,
        "q": q,
        "seed": seed,
        "n_head": nh,
        "max_split_err": max_split_err,
        "band_l0_end": float(band_series[-1]),
        "prev1_l0_end": float(prev_series[-1]),
        "windows": wins,
    }


def train_expA(job: dict[str, Any], dense: bool = True):
    import torch
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    install_expA_forward(model)
    model.train()

    params = [p for _, p in model.named_parameters() if p.requires_grad]
    opt = LeanOptimizer(params, tc)

    steps = tc.steps
    if dense:
        msteps = sorted(
            set(range(0, min(1500, steps) + 1, 25))
            | set(range(1500, steps + 1, 250))
            | set(rc.measure_steps(steps))
            | {0, steps}
        )
    else:
        msteps = sorted({0, steps})
    mset = set(msteps)

    mode = str(job["mode"])
    offset_o = job["offset_o"]
    q = float(job["q"])
    block_mode = str(job["block_mode"])
    switch_step = int(job["switch_step"])

    pi = pilot.make_single_cycle_perm(64, PI_SEED) if mode == "rule" else None
    rule_probe = make_rule_probe(int(offset_o)) if mode == "rule" else None

    gen = torch_generator(job["seed"], "data")
    rule_gen = torch_generator(job["seed"], f"expA_rule_o{offset_o}_q{int(round(q * 1000))}") if mode == "rule" else None
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")

    def _is_blocked(step_idx: int) -> bool:
        if block_mode == "blocked":
            return True
        if block_mode == "blk_early":
            return step_idx < switch_step
        return False

    stats_by_step: dict[int, dict[str, float]] = {}
    if 0 in mset:
        stats_by_step[0] = measure_stats_expA(model, task, rule_probe, eval_blocked=_is_blocked(0))

    for step in range(steps):
        if mode == "rule":
            x, y = pilot.sample_batch_expA(task, tc.batch_size, gen, rule_gen, pi, int(offset_o), q)
        else:
            x, y = task.sample_batch(tc.batch_size, gen)
        model._block_direct = _is_blocked(step)
        loss = task.loss(model(x), y)
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        lr_now = lr_at(step, tc) if use_schedule else tc.lr
        opt.step(grads, lr_now)
        step1 = step + 1
        if step1 in mset:
            # At step >= switch_step for blk_early, evaluate unblocked (final operating regime)
            eval_blk = (block_mode == "blocked") or (block_mode == "blk_early" and step1 < switch_step)
            stats_by_step[step1] = measure_stats_expA(model, task, rule_probe, eval_blocked=eval_blk)

    model._block_direct = (block_mode == "blocked")
    return model, task, msteps, stats_by_step


def _run_expA_worker(job: dict[str, Any]) -> tuple[str, float, float, float]:
    out_path = CACHE_DIR / f"{job['name']}.npz"
    if out_path.exists():
        with np.load(out_path, allow_pickle=False) as f:
            return job["name"], float(f["stat_loss_rep"][-1]), float(f["stat_band_l0"][-1]), 0.0

    t0 = time.perf_counter()
    model, _, msteps, stats_by_step = train_expA(job, dense=True)
    wall = time.perf_counter() - t0

    meta = dict(job)
    meta["wall_s"] = round(wall, 3)
    save: dict[str, Any] = {
        "meta_json": np.array(json.dumps(meta)),
        "lc_step": np.array(msteps, dtype=np.int64),
    }
    for k in EXPA_STAT_KEYS:
        save[f"stat_{k}"] = np.array([stats_by_step[s][k] for s in msteps], dtype=np.float32)
    for k, v in model.state_dict().items():
        save[f"param/{k}"] = v.detach().cpu().numpy()

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save)
    tmp.replace(out_path)
    return job["name"], float(stats_by_step[msteps[-1]]["loss_rep"]), float(stats_by_step[msteps[-1]]["band_l0"]), wall


def _classify_expA_worker(p_str: str) -> dict[str, Any]:
    import torch
    from tycho.tasks.induction import Induction

    torch.set_num_threads(1)
    npz_path = Path(p_str)
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        state = {k[6:]: torch.as_tensor(f[k]) for k in f.files if k.startswith("param/")}
        steps = f["lc_step"].astype(np.int64)
        stats = {k: f[f"stat_{k}"].astype(np.float64) for k in EXPA_STAT_KEYS if f"stat_{k}" in f.files}

    cfg = meta["cfg"]
    seed = int(meta["seed"])
    nh = int(cfg["n_head"])
    rep_min, rep_max = int(cfg["rep_min"]), int(cfg["rep_max"])

    task = Induction(cfg, seed)
    model = task.build_model()
    install_expA_forward(model)
    model.load_state_dict(state)
    model._block_direct = (str(meta["block_mode"]) == "blocked")
    model.eval()

    smp = w7._get_sample_pair(rep_min, rep_max)
    probs = p2.fp.probabilities(model, smp["x"])
    sc = p2.fp.score(p2.fp.true_token(probs, smp), smp)

    pr = task._probe
    x_pr, rep_pr, src_pr = pr["x"], pr["rep"].numpy(), pr["src"].numpy()
    maps = [a.numpy() for a in model.attention_maps(x_pr)]
    bi, ti = np.nonzero(rep_pr)
    lag = ti - src_pr[bi, ti] + 1
    lags = sorted(set(lag.tolist()))

    T_att = maps[0].shape[2]
    ts = np.arange(1, T_att)
    d1_l0_max = max(float(maps[0][:, h, ts, ts - 1].mean()) for h in range(nh))

    best_head = None
    best_src_att = 0.0
    for lyr in range(1, int(cfg["n_layer"])):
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

    # Frozen project gate: loss < 0.30 & decoy >= 0.90
    is_bt = bool(math.isfinite(loss_rep) and math.isfinite(decoy) and loss_rep < p2.LOSS_T_THRESH and decoy >= p2.DECOY_T_THRESH)
    is_bt_sec = bool(math.isfinite(loss_rep) and math.isfinite(decoy) and loss_rep < 0.40 and decoy >= 0.85)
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

    u_subtype = ("U_solo" if loss_rep <= 3.9 else "U_unst") if cat == "U" else None
    m_subtype = ("M_high_decoy" if (math.isfinite(decoy) and decoy >= 0.85) else "M_low_decoy") if cat == "M" else None

    def at_step(key: str, s: int) -> float:
        idx = np.where(steps == s)[0]
        return float(stats[key][idx[0]]) if len(idx) and key in stats else float("nan")

    # Formation speed t_ind: first recorded step where probe loss_rep < 0.30 AND source_l1 > 0.50 (12001 if never)
    lr_arr = stats["loss_rep"]
    sl1_arr = stats["source_l1"]
    hit_030 = np.where((lr_arr < 0.30) & (sl1_arr > 0.50))[0]
    t_ind = int(steps[hit_030[0]]) if len(hit_030) else 12_001
    hit_040 = np.where((lr_arr < 0.40) & (sl1_arr > 0.50))[0]
    t_ind_040 = int(steps[hit_040[0]]) if len(hit_040) else 12_001

    return {
        "name": meta["name"],
        "cell_id": meta["cell_id"],
        "role": meta["role"],
        "seed": seed,
        "n_head": nh,
        "loss_rep": loss_rep,
        "deep_decoy_over_clean": decoy,
        "is_bt": is_bt,
        "is_bt_sec_040_085": is_bt_sec,
        "cat": cat,
        "u_subtype": u_subtype,
        "m_subtype": m_subtype,
        "relay_delta": relay_delta,
        "relay_head": best_head["head"],
        "best_src_att": float(best_src_att),
        "d1_l0_max": float(d1_l0_max),
        "t_ind": t_ind,
        "t_ind_040": t_ind_040,
        "loss_rep_step1500": at_step("loss_rep", 1500),
        "loss_rep_step2000": at_step("loss_rep", 2000),
        "loss_rep_step3000": at_step("loss_rep", 3000),
        "loss_rule_step600": at_step("loss_rule", 600),
        "loss_rule_step1500": at_step("loss_rule", 1500),
        "loss_rule_end": float(stats["loss_rule"][-1]),
        "band_l0_step600": at_step("band_l0", 600),
        "band_l1_step600": at_step("band_l1", 600),
        "prev1_l0_step600": at_step("prev1_l0", 600),
        "band_l0_end": float(stats["band_l0"][-1]),
        "band_l1_end": float(stats["band_l1"][-1]),
        "prev1_l0_end": float(stats["prev1_l0"][-1]),
        "source_l1_end": source_l1_end,
        "l0_band_dom_step600": bool(at_step("band_l0", 600) > at_step("band_l1", 600)),
        "wall_s": float(meta.get("wall_s", 0.0)),
    }


def verify_ic_expA(check_parity_500: bool = True) -> dict[str, Any]:
    import torch
    from tycho.tasks import make_task

    ic_base = pilot.verify_expA_ic()

    # Check early-blocking switching behavior on step 0 vs step 1000
    j_eb = make_job(CELL_MAP["V06-ExpA-o1-blk-early"], 1048, 2, steps_override=1)
    task = make_task("induction", j_eb["cfg"], 1048)
    m = task.build_model()
    install_expA_forward(m)
    x = task._probe["x"][:4]
    with torch.no_grad():
        m._block_direct = False
        l_std = m(x)
        m._block_direct = True
        l_blk = m(x)
        diff_blk = float((l_std - l_blk).abs().max())
    assert diff_blk > 1e-4, f"Blocking did not change logits: {diff_blk}"

    # Check q=0 confirmation seed 1048 parity against v06_measure_rho.py (same machine) and relay_band_accounting.json
    parity = {}
    if check_parity_500:
        r_exp = run_rho_confirm_one((1, 0.0, 1048, 500))
        r_mr = mr.run_one((mr._make_job(mr.COHORTS[0], 1048), 500, 25))
        diff_same_mach = abs(r_exp["windows"]["200-500"]["band_actual"] - r_mr["band_windows"]["200-500"]["actual"])
        diff_dir_same = abs(r_exp["windows"]["200-500"]["D_band"] - r_mr["band_windows"]["200-500"]["total_l0_direct"])
        assert diff_same_mach < 1e-7 and diff_dir_same < 1e-7, f"Same-machine parity failed: {diff_same_mach}, {diff_dir_same}"
        ba = json.load(open(BA_JSON))
        ba_s = ba["cells"]["M1-base"]["per_seed_windows"]["200-500"]["1048"]
        diff_ba = abs(r_exp["windows"]["200-500"]["band_actual"] - ba_s["actual"])
        parity = {
            "seed": 1048,
            "max_split_err": r_exp["max_split_err"],
            "same_machine_actual_diff": diff_same_mach,
            "same_machine_direct_diff": diff_dir_same,
            "vs_relay_band_accounting_actual_diff": diff_ba,
        }
        assert r_exp["max_split_err"] < 1e-6

    return {"pilot_ic": ic_base, "block_logit_diff": diff_blk, "q0_parity_500": parity, "all_pass": True}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def mcnemar_exact(a_map: dict[int, bool], b_map: dict[int, bool]) -> dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    n01 = sum((not a_map[k]) and b_map[k] for k in keys)
    n10 = sum(a_map[k] and (not b_map[k]) for k in keys)
    n = n01 + n10
    p = float(binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    a_cnt = sum(a_map[k] for k in keys)
    b_cnt = sum(b_map[k] for k in keys)
    return {"n": len(keys), "a": a_cnt, "b": b_cnt, "delta": b_cnt - a_cnt, "n01": n01, "n10": n10, "p_exact": p}


def wilcoxon_paired(a_map: dict[int, float], b_map: dict[int, float]) -> dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    xa = np.array([a_map[k] for k in keys], dtype=np.float64)
    xb = np.array([b_map[k] for k in keys], dtype=np.float64)
    diffs = xb - xa
    n_pos = int(np.sum(diffs > 0))
    n_neg = int(np.sum(diffs < 0))
    n_zero = int(np.sum(diffs == 0))
    if n_pos + n_neg == 0:
        stat, p = 0.0, 1.0
    else:
        w = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        stat, p = float(w.statistic), float(w.pvalue)
    return {
        "n": len(keys),
        "med_a": float(np.median(xa)),
        "med_b": float(np.median(xb)),
        "med_diff_b_minus_a": float(np.median(diffs)),
        "n_b_gt_a": n_pos,
        "n_b_lt_a": n_neg,
        "n_ties": n_zero,
        "stat": stat,
        "p_exact": p,
    }


def run_rho_confirmation(jobs: int, ic: dict[str, Any]) -> dict[str, Any]:
    work = [(o, Q_LOCKED, s, 500) for o in (1, 20) for s in SEEDS_ALL]
    print(f"Running {len(work)} confirmation rho accounting replays (o in {{1,20}}, q={Q_LOCKED}, steps=500)...", flush=True)
    if jobs <= 1:
        raw = [run_rho_confirm_one(w) for w in work]
    else:
        with Pool(min(jobs, 48)) as pool:
            raw = pool.map(run_rho_confirm_one, work)
    max_err = max(r["max_split_err"] for r in raw)
    assert max_err < 1e-5

    cohorts = {}
    for o in (1, 20):
        sub = sorted([r for r in raw if r["offset_o"] == o], key=lambda x: x["seed"])
        wins_sum = {}
        for wname in ("0-300", "200-350", "0-500"):
            rhos = [r["windows"][wname]["rho"] for r in sub]
            dbs = [r["windows"][wname]["D_band"] for r in sub]
            dps = [r["windows"][wname]["D_prev"] for r in sub]
            wins_sum[wname] = {
                "D_band_med": float(statistics.median(dbs)),
                "D_prev_med": float(statistics.median(dps)),
                "rho_med": float(statistics.median(rhos)),
                "rho_q25": float(np.quantile(rhos, 0.25)),
                "rho_q75": float(np.quantile(rhos, 0.75)),
                "rho_pos_count": sum(1 for x in rhos if x > 0),
                "rho_le0_count": sum(1 for x in rhos if x <= 0),
            }
        cohorts[f"V06-ExpA-o{o}-base"] = {
            "offset_o": o,
            "q": Q_LOCKED,
            "n_seeds": len(sub),
            "max_split_err": max(r["max_split_err"] for r in sub),
            "windows": wins_sum,
            "band_l0_500_med": float(statistics.median([r["band_l0_end"] for r in sub])),
            "prev1_l0_500_med": float(statistics.median([r["prev1_l0_end"] for r in sub])),
            "per_seed": sub,
        }
        w03 = wins_sum["0-300"]
        print(
            f"  Confirm rho o={o:2d}: [0,300) D_b={w03['D_band_med']:+.4f} D_p={w03['D_prev_med']:+.4f} "
            f"rho={w03['rho_med']:+.4f} IQR=[{w03['rho_q25']:+.4f},{w03['rho_q75']:+.4f}] "
            f"(pos={w03['rho_pos_count']}/24, le0={w03['rho_le0_count']}/24)",
            flush=True,
        )

    payload = {
        "meta": {"script": "scripts/analysis_v2/v06_expA_rho_flip_suite.py", "q": Q_LOCKED, "steps": 500, "max_split_err": max_err},
        "ic": ic,
        "cohorts": cohorts,
    }
    OUT_RHO.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def analyze_expA(ic: dict[str, Any], rho_payload: dict[str, Any] | None, jobs: int) -> None:
    npz_paths = sorted(str(CACHE_DIR / f"{make_job(c, s, N_HEAD[s])['name']}.npz") for c in EXPA_CELLS for s in SEEDS_ALL)
    missing = [p for p in npz_paths if not Path(p).exists()]
    assert not missing, f"Missing {len(missing)} checkpoints, e.g. {missing[:3]}"

    print(f"Classifying {len(npz_paths)} Exp-A confirmation runs...", flush=True)
    if jobs <= 1:
        runs = [_classify_expA_worker(p) for p in npz_paths]
    else:
        with Pool(min(jobs, 24)) as pool:
            runs = pool.map(_classify_expA_worker, npz_paths)

    # Dense early curve summaries
    early_summary: dict[str, Any] = {}
    for c in EXPA_CELLS:
        arrs: dict[str, list[np.ndarray]] = {}
        steps_ref = None
        for s in SEEDS_ALL:
            p = CACHE_DIR / f"{make_job(c, s, N_HEAD[s])['name']}.npz"
            with np.load(p, allow_pickle=False) as f:
                steps_ref = f["lc_step"].astype(int).tolist()
                for k in EXPA_STAT_KEYS:
                    if f"stat_{k}" in f.files:
                        arrs.setdefault(k, []).append(f[f"stat_{k}"].astype(np.float64))
        cur: dict[str, Any] = {"steps": steps_ref}
        for k, mats in arrs.items():
            mat = np.stack(mats, axis=0)
            cur[k] = {
                "median": [round(float(x), 5) if np.isfinite(x) else None for x in np.nanmedian(mat, axis=0)],
                "q25": [round(float(x), 5) if np.isfinite(x) else None for x in np.nanquantile(mat, 0.25, axis=0)],
                "q75": [round(float(x), 5) if np.isfinite(x) else None for x in np.nanquantile(mat, 0.75, axis=0)],
            }
        early_summary[c.cell_id] = cur
    OUT_EARLY.write_text(json.dumps(early_summary, indent=2) + "\n")

    by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_cell.setdefault(r["cell_id"], []).append(r)

    cells_summary: dict[str, Any] = {}
    for c in EXPA_CELLS:
        cid = c.cell_id
        cr = sorted(by_cell[cid], key=lambda x: x["seed"])
        cats = Counter(r["cat"] for r in cr)
        u_sub = Counter(r["u_subtype"] for r in cr if r["u_subtype"])
        m_sub = Counter(r["m_subtype"] for r in cr if r["m_subtype"])
        r_deltas = Counter(r["relay_delta"] for r in cr if r["cat"] == "R")

        t12 = [
            sum(math.isfinite(r["loss_rep"]) and math.isfinite(r["deep_decoy_over_clean"])
                and r["loss_rep"] < lt and r["deep_decoy_over_clean"] >= dt for r in cr)
            for lt in THRESH_LOSSES for dt in THRESH_DECOYS
        ]
        lr_rule_end = [r["loss_rule_end"] for r in cr if math.isfinite(r["loss_rule_end"])]
        cells_summary[cid] = {
            "role": c.role,
            "n": len(cr),
            "bt": sum(r["is_bt"] for r in cr),
            "bt_h2": sum(r["is_bt"] for r in cr if r["n_head"] == 2),
            "bt_h4": sum(r["is_bt"] for r in cr if r["n_head"] == 4),
            "bt_sec_040_085": sum(r["is_bt_sec_040_085"] for r in cr),
            "thresh12_range": [int(min(t12)), int(max(t12))],
            "counts": dict(cats),
            "u_subtypes": dict(u_sub),
            "m_subtypes": dict(m_sub),
            "relay_deltas": {str(k): v for k, v in sorted(r_deltas.items())},
            "l0_band_dom_step600": sum(r["l0_band_dom_step600"] for r in cr),
            "med_t_ind": float(np.median([r["t_ind"] for r in cr])),
            "q25_t_ind": float(np.quantile([r["t_ind"] for r in cr], 0.25)),
            "q75_t_ind": float(np.quantile([r["t_ind"] for r in cr], 0.75)),
            "med_t_ind_040": float(np.median([r["t_ind_040"] for r in cr])),
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_loss_rep_step2000": float(np.median([r["loss_rep_step2000"] for r in cr])),
            "med_loss_rep_step3000": float(np.median([r["loss_rep_step3000"] for r in cr])),
            "med_loss_rule_end": float(np.median(lr_rule_end)) if lr_rule_end else None,
            "rule_learned_lt_05": sum(1 for x in lr_rule_end if x < 0.5) if lr_rule_end else None,
            "med_prev1_l0_step600": float(np.median([r["prev1_l0_step600"] for r in cr])),
            "med_band_l0_step600": float(np.median([r["band_l0_step600"] for r in cr])),
        }

    def _bt_map(cid: str) -> dict[int, bool]:
        return {int(r["seed"]): bool(r["is_bt"]) for r in by_cell[cid]}

    def _tind_map(cid: str) -> dict[int, float]:
        return {int(r["seed"]): float(r["t_ind"]) for r in by_cell[cid]}

    # Planned 6-test Holm family (T1..T6)
    holm_family = {
        "T1_o1_blocked_vs_base_BT": mcnemar_exact(_bt_map("V06-ExpA-o1-base"), _bt_map("V06-ExpA-o1-blocked")),
        "T2_o1_blocked_vs_base_tind": wilcoxon_paired(_tind_map("V06-ExpA-o1-base"), _tind_map("V06-ExpA-o1-blocked")),
        "T3_o1_blk_early_vs_base_tind": wilcoxon_paired(_tind_map("V06-ExpA-o1-base"), _tind_map("V06-ExpA-o1-blk-early")),
        "T4_o20_blocked_vs_base_BT": mcnemar_exact(_bt_map("V06-ExpA-o20-base"), _bt_map("V06-ExpA-o20-blocked")),
        "T5_o20_blk_early_vs_base_BT": mcnemar_exact(_bt_map("V06-ExpA-o20-base"), _bt_map("V06-ExpA-o20-blk-early")),
        "T6_o1_base_vs_o20_base_BT": mcnemar_exact(_bt_map("V06-ExpA-o20-base"), _bt_map("V06-ExpA-o1-base")),
    }
    keys6 = list(holm_family.keys())
    for k, hp in zip(keys6, holm_adjust([holm_family[k]["p_exact"] for k in keys6])):
        holm_family[k]["p_holm"] = hp

    # Secondary / density-control contrasts (outside 6-test family)
    secondary_contrasts = {
        "p75_blocked_vs_p75_base_BT": mcnemar_exact(_bt_map("V06-ExpA-p75-base"), _bt_map("V06-ExpA-p75-blocked")),
        "o1_base_vs_p75_base_BT": mcnemar_exact(_bt_map("V06-ExpA-p75-base"), _bt_map("V06-ExpA-o1-base")),
        "o20_base_vs_p75_base_BT": mcnemar_exact(_bt_map("V06-ExpA-p75-base"), _bt_map("V06-ExpA-o20-base")),
        "o1_blk_early_vs_base_BT": mcnemar_exact(_bt_map("V06-ExpA-o1-base"), _bt_map("V06-ExpA-o1-blk-early")),
        "o20_blocked_vs_base_tind": wilcoxon_paired(_tind_map("V06-ExpA-o20-base"), _tind_map("V06-ExpA-o20-blocked")),
    }

    # Evaluate frozen Pass/Falsification gate
    t1, t2, t3 = holm_family["T1_o1_blocked_vs_base_BT"], holm_family["T2_o1_blocked_vs_base_tind"], holm_family["T3_o1_blk_early_vs_base_tind"]
    t4, t5 = holm_family["T4_o20_blocked_vs_base_BT"], holm_family["T5_o20_blk_early_vs_base_BT"]
    rho_ok = None
    if rho_payload is not None:
        r1 = rho_payload["cohorts"]["V06-ExpA-o1-base"]["windows"]["0-300"]
        r20 = rho_payload["cohorts"]["V06-ExpA-o20-base"]["windows"]["0-300"]
        rho_ok = bool(r1["rho_pos_count"] >= 22 and r1["rho_med"] >= 0.30 and r20["rho_le0_count"] >= 18 and r20["rho_med"] <= 0.0)

    o20_ok = bool(t4["delta"] > 0 and t4["p_holm"] < 0.01 and t5["delta"] > 0 and t5["p_holm"] < 0.01)
    o1_no_increase = bool(t1["delta"] <= 0)
    o1_1of3 = bool(
        (t1["delta"] < 0 and t1["p_holm"] < 0.05)
        or (t2["med_diff_b_minus_a"] > 0 and t2["p_holm"] < 0.05)
        or (t3["med_diff_b_minus_a"] > 0 and t3["p_holm"] < 0.05)
    )
    gate = {
        "rho_criteria_pass": rho_ok,
        "o20_rescue_pass": o20_ok,
        "o1_no_bt_increase": o1_no_increase,
        "o1_1of3_hurt_or_slow_pass": o1_1of3,
        "PASS_SIGN_FLIP": bool(rho_ok and o20_ok and o1_no_increase and o1_1of3),
    }

    payload = {
        "meta": {
            "script": "scripts/analysis_v2/v06_expA_rho_flip_suite.py",
            "spec": "docs/results/v06_expA_rho_flip_spec.md",
            "bt_primary_gate": {"loss_rep_lt": p2.LOSS_T_THRESH, "decoy_ge": p2.DECOY_T_THRESH},
            "n_cells": len(EXPA_CELLS),
            "n_runs": len(runs),
        },
        "integrity_checks": ic,
        "sign_flip_gate": gate,
        "cells": cells_summary,
        "holm6_contrasts": holm_family,
        "secondary_contrasts": secondary_contrasts,
        "runs": runs,
    }
    OUT_RESULTS.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== EXPERIMENT A CONFIRMATION SUMMARY (Frozen 0.30/0.90 Gate) ===")
    for cid, v in cells_summary.items():
        lr_s = f"{v['med_loss_rule_end']:.3f}({v['rule_learned_lt_05']}/24)" if v["med_loss_rule_end"] is not None else "   -   "
        print(
            f"  {cid:24s}: B_T={v['bt']:2d}/24 (t12={v['thresh12_range']}, sec={v['bt_sec_040_085']:2d}) | "
            f"t_ind={v['med_t_ind']:6.0f} | L0dom600={v['l0_band_dom_step600']:2d} | rule_loss={lr_s} | cats={v['counts']}",
            flush=True,
        )
    print("\n=== 6-TEST HOLM FAMILY ===")
    for k, v in holm_family.items():
        print(f"  {k:32s}: p_raw={v['p_exact']:.3e} p_holm={v['p_holm']:.3e} | detail={ {kk: vv for kk, vv in v.items() if kk not in ('p_exact','p_holm')} }")
    print(f"\n=== SIGN-FLIP GATE: {gate} ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic-only", action="store_true")
    ap.add_argument("--skip-parity-500", action="store_true")
    ap.add_argument("--rho-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=48)
    args = ap.parse_args()

    ic = verify_ic_expA(check_parity_500=not args.skip_parity_500)
    print("Exp-A Suite IC PASSED:", json.dumps(ic), flush=True)
    if args.ic_only:
        return 0

    rho_payload = json.load(open(OUT_RHO)) if (args.analyze_only and OUT_RHO.exists()) else run_rho_confirmation(args.jobs, ic)
    if args.rho_only:
        return 0

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not args.analyze_only:
        jobs_list = [make_job(c, s, N_HEAD[s]) for c in EXPA_CELLS for s in SEEDS_ALL]
        print(f"Running {len(jobs_list)} Exp-A 12k jobs (8 cells x 24 seeds) with jobs={args.jobs}...", flush=True)
        t0 = time.perf_counter()
        if args.jobs <= 1:
            done = [_run_expA_worker(j) for j in jobs_list]
        else:
            with Pool(args.jobs) as pool:
                done = pool.map(_run_expA_worker, jobs_list)
        print(f"Completed {len(done)} Exp-A runs in {time.perf_counter() - t0:.1f}s.", flush=True)

    analyze_expA(ic, rho_payload, jobs=args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
