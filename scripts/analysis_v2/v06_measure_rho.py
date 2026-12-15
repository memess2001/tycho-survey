"""Zero-training closed first-order measurement of early alignment `rho` and late `via_l1 -> prev1_l0` feedback.

Implements §4 of `docs/results/v06_race_model_and_rho_spec.md` (and `notes/v06_spec_check_2026-12-14.md` §2.4–§2.5):
  - Replays 5 cohorts x 24 confirmation seeds (1048..1071, 2-head 1048..1059 & 4-head 1060..1071) for 800 steps
    using the exact 12,000-step LR schedule (identical to `relay_band_accounting.py` / `relay_lit_controls_wave7.py`):
      1. M1-base            (standard)
      2. LC2-l0out-lr01     (l0_out LR x0.1)
      3. W6-1B-base-k025    (direct gradient scale k=0.25 on [0, 1000))
      4. W6-1B-lr01-k400    (l0_out LR x0.1 + direct gradient scale k=4.0 on [0, 1000))
      5. W6-1B-base-k050    (direct gradient scale k=0.50 on [0, 1000); supplies step-400 g400 for Baseline 2)
  - At every step t in 0..799, splits the loss gradient across tracked Layer-0 attention & embedding parameters
    (`tok.weight`, `pos.weight`, `blocks.0.ln1.*`, `blocks.0.attn.qkv.*`) exactly into:
      * emb paths: identity, l0_direct, l1_only, l0_then_l1 (+ wd)
      * att paths: l0_direct, via_l1 (+ wd)
    maintaining per-route Adam first moments sharing the true second moment, and projects each route's step onto BOTH:
      (1) grad(band_l0):  mean Layer-0 attention on offsets [rep_min-1, rep_max-1] = [11..31] at predictable positions
      (2) grad(prev1_l0): mean Layer-0 attention on offset d = 1 (ti - 1) at the exact same predictable positions
  - Verifies chain-rule split error < 1e-6 (every 100 steps) and first-order closure on BOTH `band_l0` and `prev1_l0`.
  - Computes:
      * rho = D_prev / (|D_prev| + |D_band|) over primary window [0, 300), plus [200, 350) and [0, 500);
      * V1_prev[350, 800) = via_l1 contribution (att/via_l1 + emb/l1_only + emb/l0_then_l1) to `prev1_l0` over [350, 800);
      * step-400 readout probes including `direct_l0_nll_delta` (g400) for Baseline 2 calibration & matching;
      * 25-step subtotals (`per25`) for both `band_l0` and `prev1_l0`.

Usage:
  python scripts/analysis_v2/v06_measure_rho.py --jobs 24 --out docs/results/v2_analysis/v06_rho_measurement.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, fname: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w4 = _load("relay_lit_controls_wave4", "relay_lit_controls_wave4.py")
w7 = _load("relay_lit_controls_wave7", "relay_lit_controls_wave7.py")

CONFIRM_SEEDS = list(range(1048, 1072))
N_HEAD = {**{s: 2 for s in range(1048, 1060)}, **{s: 4 for s in range(1060, 1072)}}

COHORTS: list[dict[str, Any]] = [
    {"cohort_id": "M1-base", "target_scope": "none", "lr_mult": 1.0, "mode_early": "standard", "direct_k": 1.0},
    {"cohort_id": "LC2-l0out-lr01", "target_scope": "l0_out", "lr_mult": 0.1, "mode_early": "standard", "direct_k": 1.0},
    {"cohort_id": "W6-1B-base-k025", "target_scope": "none", "lr_mult": 1.0, "mode_early": "scale_k", "direct_k": 0.25},
    {"cohort_id": "W6-1B-lr01-k400", "target_scope": "l0_out", "lr_mult": 0.1, "mode_early": "scale_k", "direct_k": 4.0},
    {"cohort_id": "W6-1B-base-k050", "target_scope": "none", "lr_mult": 1.0, "mode_early": "scale_k", "direct_k": 0.50},
]

WINDOWS = ((0, 300), (200, 350), (0, 500), (200, 500), (350, 800), (500, 800))


def _make_job(cohort: dict[str, Any], seed: int) -> dict[str, Any]:
    nh = N_HEAD[seed]
    cfg = {
        "vocab": 64,
        "seq_len": 64,
        "d_model": 64,
        "n_head": nh,
        "n_layer": 2,
        "mlp_ratio": 4,
        "attn_only": False,
        "rep_min": 12,
        "rep_max": 32,
        "p_repeat": 1.0,
        "layout": "single",
        "probe_size": 128,
        "data_seed": int(seed),
    }
    train = {
        "steps": 12_000,
        "batch_size": 32,
        "optimizer": "adamw",
        "lr": 1e-3,
        "weight_decay": 0.1,
        "warmup_steps": 200,
        "lr_schedule": "constant",
    }
    return {
        "cohort_id": cohort["cohort_id"],
        "seed": seed,
        "n_head": nh,
        "cfg": cfg,
        "train": train,
        "target_scope": cohort["target_scope"],
        "lr_mult": float(cohort["lr_mult"]),
        "mode_early": cohort["mode_early"],
        "direct_k": float(cohort["direct_k"]),
        "switch_step": 1000,
    }


def _masks(task, rep: np.ndarray, T: int):
    import torch

    bi, ti = np.nonzero(rep)
    om_band = np.zeros((len(bi), T), dtype=np.float32)
    for d in range(task.rep_min - 1, task.rep_max):
        ok = ti >= d
        om_band[ok, ti[ok] - d] = 1.0
    om_prev1 = np.zeros((len(bi), T), dtype=np.float32)
    ok1 = ti >= 1
    om_prev1[ok1, ti[ok1] - 1] = 1.0
    return (
        torch.as_tensor(bi),
        torch.as_tensor(ti),
        torch.as_tensor(om_band),
        torch.as_tensor(om_prev1),
    )


def _attn_matrix(block, h_in, cmask):
    attn = block.attn
    x_in = block.ln1(h_in)
    B, T, C = x_in.shape
    q, k, _ = attn.qkv(x_in).split(C, dim=-1)
    q = q.reshape(B, T, attn.n_head, attn.d_head).transpose(1, 2)
    k = k.reshape(B, T, attn.n_head, attn.d_head).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
    return att.masked_fill(~cmask, float("-inf")).softmax(dim=-1)


def run_one(args: tuple[dict[str, Any], int, int]) -> dict[str, Any]:
    job, steps, every = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import ADAM_EPS, LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    model.train()

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    index = {n: i for i, (n, _) in enumerate(named)}

    scope = str(job["target_scope"])
    lr_mult = float(job["lr_mult"])
    mode_early = str(job["mode_early"])
    direct_k = float(job["direct_k"])
    switch_step = int(job["switch_step"])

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

    emb_names = ["tok.weight", "pos.weight"]
    emb_tags = ("tok", "pos")
    att_names = ["blocks.0.ln1.weight", "blocks.0.ln1.bias", "blocks.0.attn.qkv.weight", "blocks.0.attn.qkv.bias"]
    emb = [params[index[n]] for n in emb_names]
    att = [params[index[n]] for n in att_names]
    tracked = emb + att
    tracked_idx = [index[n] for n in emb_names + att_names]
    for gi in tracked_idx:
        assert gi in rest_idxs, "Tracked parameters must run at base 1.0x LR"

    PATHS_EMB = ("identity", "l0_direct", "l1_only", "l0_then_l1")
    PATHS_ATT = ("l0_direct", "via_l1")
    m_emb = {p: [torch.zeros_like(t) for t in emb] for p in PATHS_EMB}
    m_att = {p: [torch.zeros_like(t) for t in att] for p in PATHS_ATT}
    beta1, beta2 = float(tc.beta1), float(tc.beta2)

    pr = task._probe
    xp, yp, rep = pr["x"], pr["y"], pr["rep"].numpy()
    Tp = xp.shape[1]
    cmask = model.causal_mask[:Tp, :Tp]
    bi, ti, om_band, om_prev1 = _masks(task, rep, Tp)
    b0, b1 = model.blocks[0], model.blocks[1]
    pos_idx = torch.arange(Tp)

    def targets_and_grads():
        h0 = model.tok(xp) + model.pos(pos_idx)
        att0 = _attn_matrix(b0, h0, cmask)
        att_rep = att0[bi, :, ti, :]
        band = (att_rep * om_band[:, None, :]).sum(dim=-1).mean()
        prev1 = (att_rep * om_prev1[:, None, :]).sum(dim=-1).mean()
        u_band = [g.detach() for g in torch.autograd.grad(band, tracked, retain_graph=True)]
        u_prev = [g.detach() for g in torch.autograd.grad(prev1, tracked)]
        return float(band.detach()), float(prev1.detach()), u_band, u_prev

    def readout_probe():
        with torch.no_grad():
            h0 = model.tok(xp) + model.pos(pos_idx)
            h1 = b0(h0, cmask)
            d = h1 - h0
            h2 = b1(h1, cmask)
            att1 = _attn_matrix(b1, h1, cmask)
            band1 = float((att1[bi, :, ti, :] * om_band[:, None, :]).sum(dim=-1).mean())

            def rep_nll(res):
                lp = model.head(model.ln_f(res)).log_softmax(-1)
                return float(-lp[bi, ti, yp[bi, ti]].double().mean())

            nll_full = rep_nll(h2)
            nll_no_l0 = rep_nll(h2 - d)
            nll_no_l1 = rep_nll(h1)
            y0 = b0.attn(b0.ln1(h0), cmask)
            rms_emb = float(torch.sqrt((h0[pr["rep"]] ** 2).mean()))
            rms_y0 = float(torch.sqrt((y0[pr["rep"]] ** 2).mean()))
            return {
                "band_l1": band1,
                "loss_rep": nll_full,
                "r1": rms_y0 / rms_emb if rms_emb > 0 else float("nan"),
                "direct_l0_nll_delta": nll_no_l0 - nll_full,
                "l1_write_nll_delta": nll_no_l1 - nll_full,
            }

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    keys = ([f"{e}/{p}" for e in emb_tags for p in PATHS_EMB] + [f"att/{p}" for p in PATHS_ATT]
            + [f"{e}/wd" for e in emb_tags] + ["att/wd"])
    per_step_band = {k: np.zeros(steps, dtype=np.float64) for k in keys}
    per_step_prev = {k: np.zeros(steps, dtype=np.float64) for k in keys}
    band_series = np.zeros(steps + 1, dtype=np.float64)
    prev_series = np.zeros(steps + 1, dtype=np.float64)
    probes: list[dict[str, Any]] = []
    max_split_err = 0.0

    band_now, prev_now, u_band, u_prev = targets_and_grads()
    band_series[0] = band_now
    prev_series[0] = prev_now

    for step in range(steps):
        if step % every == 0:
            probes.append({"step": step, "band_l0": band_now, "prev1_l0": prev_now, **readout_probe()})

        x, y = task.sample_batch(tc.batch_size, gen)
        Tb = x.shape[-1]
        mask = model.causal_mask[:Tb, :Tb]
        h0 = model.tok(x) + model.pos(torch.arange(Tb))
        h1 = b0(h0, mask)
        d = h1 - h0
        h2 = b1(h1, mask)

        cur_m = mode_early if step < switch_step else "standard"
        if cur_m == "scale_k":
            k_eff = direct_k
            z = h2 + (k_eff - 1.0) * (d - d.detach())
        else:
            k_eff = 1.0
            z = h2

        loss = task.loss(model.head(model.ln_f(z)), y)
        grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
        g_z = torch.autograd.grad(loss, z, retain_graph=True)[0]
        g_h1 = torch.autograd.grad(loss, h1, retain_graph=True)[0]
        g_dir_out = k_eff * g_z
        g_l1 = g_h1 - g_dir_out

        ga_dir = torch.autograd.grad(d, att, grad_outputs=g_dir_out, retain_graph=True)
        ge_id = torch.autograd.grad(h0, emb, grad_outputs=g_z, retain_graph=True)
        ge_dir = torch.autograd.grad(d, emb, grad_outputs=g_dir_out, retain_graph=True)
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

        lr = lr_at(step, tc) if use_schedule else tc.lr
        before = [p.detach().clone() for p in tracked]
        if opt_tgt is None:
            opt_rest.step(grads, lr)
        else:
            opt_rest.step([grads[i] for i in rest_idxs], lr)
            opt_tgt.step([grads[i] for i in tgt_idxs], lr * lr_mult)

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
                opt_i, loc = where[gi]
                denoms.append(opt_i.exp_avg_sq[loc].sqrt() / bc2 + ADAM_EPS)
            n_emb = len(emb)
            wd = lr * float(tc.weight_decay) if tc.optimizer == "adamw" else 0.0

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

    probes.append({"step": steps, "band_l0": band_now, "prev1_l0": prev_now, **readout_probe()})

    def summarize_windows(per_step_tgt, series):
        out = {}
        for lo, hi in WINDOWS:
            if hi > steps:
                continue
            parts = {k: float(per_step_tgt[k][lo:hi].sum()) for k in keys}
            total = sum(parts.values())
            for e in emb_tags:
                parts[f"{e}/via_l1"] = parts[f"{e}/l1_only"] + parts[f"{e}/l0_then_l1"]
            for p in PATHS_EMB + ("via_l1", "wd"):
                parts[f"emb/{p}"] = parts[f"tok/{p}"] + parts[f"pos/{p}"]
            parts["total_l0_direct"] = parts["att/l0_direct"] + parts["emb/l0_direct"]
            parts["total_via_l1"] = parts["att/via_l1"] + parts["emb/via_l1"]
            parts["total_l0_then_l1"] = parts["att/via_l1"] + parts["emb/l0_then_l1"]
            actual = float(series[hi] - series[lo])
            closure = total / actual if abs(actual) > 1e-6 else float("nan")
            out[f"{lo}-{hi}"] = {
                "actual": actual,
                "first_order_total": total,
                "closure": closure,
                **parts,
            }
        return out

    win_band = summarize_windows(per_step_band, band_series)
    win_prev = summarize_windows(per_step_prev, prev_series)

    rho_by_win = {}
    for wname in ("0-300", "200-350", "0-500"):
        if wname not in win_band:
            continue
        db = win_band[wname]["total_l0_direct"]
        dp = win_prev[wname]["total_l0_direct"]
        denom = abs(dp) + abs(db)
        rho_by_win[wname] = {
            "D_band": db,
            "D_prev": dp,
            "rho": (dp / denom) if denom > 0 else float("nan"),
        }

    p400 = [p for p in probes if p["step"] == 400]
    g400 = p400[0]["direct_l0_nll_delta"] if p400 else float("nan")

    return {
        "cohort_id": job["cohort_id"],
        "seed": job["seed"],
        "n_head": job["n_head"],
        "steps": steps,
        "max_split_err": max_split_err,
        "g400_direct_l0_nll_delta": g400,
        "rho": rho_by_win,
        "band_windows": win_band,
        "prev1_windows": win_prev,
        "band_l0_every25": [float(band_series[s]) for s in range(0, steps + 1, 25)],
        "prev1_l0_every25": [float(prev_series[s]) for s in range(0, steps + 1, 25)],
        "per25_band": {k: [float(per_step_band[k][s:s + 25].sum()) for s in range(0, steps, 25)] for k in keys},
        "per25_prev1": {k: [float(per_step_prev[k][s:s + 25].sum()) for s in range(0, steps, 25)] for k in keys},
        "probes": probes,
    }


def _med(xs: list[float]) -> float:
    ys = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return float(statistics.median(ys)) if ys else float("nan")


def _q(xs: list[float], q: float) -> float:
    ys = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return float(np.quantile(ys, q)) if ys else float("nan")


def aggregate_cohort(cid: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    runs = sorted(runs, key=lambda r: r["seed"])
    max_err = max(r["max_split_err"] for r in runs)

    rho_summary = {}
    for wname in ("0-300", "200-350", "0-500"):
        dbs = [r["rho"][wname]["D_band"] for r in runs]
        dps = [r["rho"][wname]["D_prev"] for r in runs]
        rhos = [r["rho"][wname]["rho"] for r in runs]
        rho_summary[wname] = {
            "D_band_med": _med(dbs),
            "D_band_pos_count": sum(1 for x in dbs if x > 0),
            "D_prev_med": _med(dps),
            "D_prev_le0_count": sum(1 for x in dps if x <= 0),
            "rho_med": _med(rhos),
            "rho_q25": _q(rhos, 0.25),
            "rho_q75": _q(rhos, 0.75),
            "rho_le0_count": sum(1 for x in rhos if x <= 0),
        }

    # Additional late-window feedback readout: via_l1 -> prev1_l0 over [350, 800)
    v1_tot = [r["prev1_windows"]["350-800"]["total_via_l1"] for r in runs]
    v1_att = [r["prev1_windows"]["350-800"]["att/via_l1"] for r in runs]
    v1_emb = [r["prev1_windows"]["350-800"]["emb/via_l1"] for r in runs]
    v1_l0l1 = [r["prev1_windows"]["350-800"]["total_l0_then_l1"] for r in runs]
    dir_prev_late = [r["prev1_windows"]["350-800"]["total_l0_direct"] for r in runs]
    act_prev_late = [r["prev1_windows"]["350-800"]["actual"] for r in runs]
    fo_prev_late = [r["prev1_windows"]["350-800"]["first_order_total"] for r in runs]
    clos_prev_late = [r["prev1_windows"]["350-800"]["closure"] for r in runs]

    late_v1_prev1 = {
        "window": "350-800",
        "actual_med": _med(act_prev_late),
        "first_order_med": _med(fo_prev_late),
        "closure_med": _med(clos_prev_late),
        "via_l1_total_med": _med(v1_tot),
        "via_l1_total_q25": _q(v1_tot, 0.25),
        "via_l1_total_q75": _q(v1_tot, 0.75),
        "via_l1_total_pos_count": sum(1 for x in v1_tot if x > 0),
        "att_via_l1_med": _med(v1_att),
        "att_via_l1_pos_count": sum(1 for x in v1_att if x > 0),
        "emb_via_l1_med": _med(v1_emb),
        "emb_via_l1_pos_count": sum(1 for x in v1_emb if x > 0),
        "l0_then_l1_total_med": _med(v1_l0l1),
        "l0_direct_med": _med(dir_prev_late),
    }

    # Closure summaries across all windows for both band_l0 and prev1_l0
    closures = {}
    for wname in ("0-300", "200-350", "0-500", "200-500", "350-800", "500-800"):
        closures[wname] = {
            "band_actual_med": _med([r["band_windows"][wname]["actual"] for r in runs]),
            "band_fo_med": _med([r["band_windows"][wname]["first_order_total"] for r in runs]),
            "band_closure_med": _med([r["band_windows"][wname]["closure"] for r in runs]),
            "prev1_actual_med": _med([r["prev1_windows"][wname]["actual"] for r in runs]),
            "prev1_fo_med": _med([r["prev1_windows"][wname]["first_order_total"] for r in runs]),
            "prev1_closure_med": _med([r["prev1_windows"][wname]["closure"] for r in runs]),
        }

    # Probes median every 25 steps
    steps_probe = [p["step"] for p in runs[0]["probes"]]
    probe_keys = ("band_l0", "prev1_l0", "band_l1", "loss_rep", "r1", "direct_l0_nll_delta", "l1_write_nll_delta")
    probes_median = {}
    for pk in probe_keys:
        probes_median[pk] = [_med([r["probes"][idx][pk] for r in runs]) for idx in range(len(steps_probe))]

    g400_vals = [r["g400_direct_l0_nll_delta"] for r in runs]
    per25_keys = list(runs[0]["per25_band"].keys())
    per25_band_med = {k: [_med([r["per25_band"][k][i] for r in runs]) for i in range(len(runs[0]["per25_band"][k]))] for k in per25_keys}
    per25_prev1_med = {k: [_med([r["per25_prev1"][k][i] for r in runs]) for i in range(len(runs[0]["per25_prev1"][k]))] for k in per25_keys}

    return {
        "cohort_id": cid,
        "n_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "max_split_err": max_err,
        "g400_direct_l0_nll_delta_med": _med(g400_vals),
        "g400_direct_l0_nll_delta_q25": _q(g400_vals, 0.25),
        "g400_direct_l0_nll_delta_q75": _q(g400_vals, 0.75),
        "rho_summary": rho_summary,
        "late_via_l1_prev1": late_v1_prev1,
        "closures": closures,
        "probe_steps": steps_probe,
        "probes_median": probes_median,
        "per25_band_median": per25_band_med,
        "per25_prev1_median": per25_prev1_med,
        "per_seed": [
            {
                "seed": r["seed"],
                "n_head": r["n_head"],
                "max_split_err": r["max_split_err"],
                "g400_direct_l0_nll_delta": r["g400_direct_l0_nll_delta"],
                "rho": r["rho"],
                "prev1_350_800": {
                    "actual": r["prev1_windows"]["350-800"]["actual"],
                    "first_order_total": r["prev1_windows"]["350-800"]["first_order_total"],
                    "total_via_l1": r["prev1_windows"]["350-800"]["total_via_l1"],
                    "att_via_l1": r["prev1_windows"]["350-800"]["att/via_l1"],
                    "emb_via_l1": r["prev1_windows"]["350-800"]["emb/via_l1"],
                    "total_l0_direct": r["prev1_windows"]["350-800"]["total_l0_direct"],
                },
                "band_200_500_total_l0_direct": r["band_windows"]["200-500"]["total_l0_direct"],
                "band_200_500_actual": r["band_windows"]["200-500"]["actual"],
            }
            for r in runs
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", type=str, default="all", help="Comma-separated cohort IDs or 'all'")
    ap.add_argument("--seeds", type=str, default="confirm", help="'confirm' (1048..1071) or comma-separated ints")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cohorts = COHORTS if args.cohorts == "all" else [c for c in COHORTS if c["cohort_id"] in set(args.cohorts.split(","))]
    seeds = CONFIRM_SEEDS if args.seeds == "confirm" else [int(s) for s in args.seeds.split(",")]
    tasks = [(_make_job(c, s), args.steps, args.every) for c in cohorts for s in seeds]
    print(f"Running {len(tasks)} replays ({len(cohorts)} cohorts x {len(seeds)} seeds, steps={args.steps}) with jobs={args.jobs}...", flush=True)

    if args.jobs <= 1:
        raw = [run_one(t) for t in tasks]
    else:
        with Pool(args.jobs) as pool:
            raw = pool.map(run_one, tasks)

    by_cohort: dict[str, list[dict[str, Any]]] = {}
    for r in raw:
        by_cohort.setdefault(r["cohort_id"], []).append(r)

    agg = {c["cohort_id"]: aggregate_cohort(c["cohort_id"], by_cohort[c["cohort_id"]]) for c in cohorts}
    max_err_all = max(v["max_split_err"] for v in agg.values())
    assert max_err_all < 1e-5, f"Chain-rule split check failed: max_split_err={max_err_all}"

    payload = {
        "meta": {
            "script": "scripts/analysis_v2/v06_measure_rho.py",
            "spec": "docs/results/v06_race_model_and_rho_spec.md",
            "steps": args.steps,
            "every": args.every,
            "n_cohorts": len(cohorts),
            "n_seeds_per_cohort": len(seeds),
            "max_split_err_all": max_err_all,
        },
        "cohorts": agg,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"\n=== Summary (max_split_err={max_err_all:.2e}) ===", flush=True)
    for cid, v in agg.items():
        r0 = v["rho_summary"]["0-300"]
        lv = v["late_via_l1_prev1"]
        print(
            f"  {cid:18s} | [0,300) D_band={r0['D_band_med']:+.4f} ({r0['D_band_pos_count']}/24>0) "
            f"D_prev={r0['D_prev_med']:+.5f} ({r0['D_prev_le0_count']}/24<=0) "
            f"rho={r0['rho_med']:+.4f} ({r0['rho_le0_count']}/24<=0) | "
            f"V1_prev[350,800)={lv['via_l1_total_med']:+.4f} ({lv['via_l1_total_pos_count']}/24>0) | "
            f"g400={v['g400_direct_l0_nll_delta_med']:+.5f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
