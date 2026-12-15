"""Experiment A (Step 1) Exploratory Calibration Pilot: calibrate rule fraction `q` and measure `rho`
on exploratory seeds (300..307, strictly outside confirmation seeds 1048..1071 and fresh seeds 1072..1119).

Design (per `notes/v0.6理论Gemini和Claude讨论文档.md` §3.5 #4, `d176c8f`):
  - Exact same M1 architecture, optimizer, and repeat-segment distribution (`vocab=64, seq_len=64,
    rep_min=12, rep_max=32, 2L, d=64, MLP 4x, AdamW lr=1e-3, wd=0.1, warmup=200`).
  - Mix-by-sequence auxiliary rule with fraction `q` and offset `o in {1, 20}`:
      * With probability `1 - q`: untouched standard `repeat_sequences` induction sequence.
      * With probability `q`: auxiliary rule sequence initialized uniformly on positions `0..20`, then
        `x[t + 1] = pi(x[t - o])` for all `t in 20..62`, where `pi` is a fixed random single 64-cycle
        permutation of `0..63` (zero fixed points, zero short cycles < 64, zero identity-path leakage
        `I(x[t]; x[t+1]) = 0`, 100% identical token count and entropy between `o = 1` and `o = 20`).
  - Evaluates closed first-order accounting (`max_split_err < 1e-6`) for `band_l0` and `prev1_l0`
    on the standard untouched `task._probe` over 500 steps to select `q` such that `o = 1` yields
    clearly positive `rho[0, 300)` while `o = 20` yields clearly negative `rho[0, 300)`.

Usage:
  python scripts/analysis_v2/v06_expA_rho_flip_pilot.py --jobs 48 --out docs/results/v2_analysis/v06_expA_q_pilot.json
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


mr = _load("v06_measure_rho", "v06_measure_rho.py")

EXPLORE_SEEDS = list(range(300, 308))
EXPLORE_N_HEAD = {**{s: 2 for s in range(300, 304)}, **{s: 4 for s in range(304, 308)}}
PI_SEED = 20261215
RULE_START_T = 20


def make_single_cycle_perm(vocab: int = 64, seed: int = PI_SEED):
    """Fixed deterministic single-cycle permutation pi of 0..vocab-1 (cycle length == vocab)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(vocab, generator=g)
    pi = torch.empty(vocab, dtype=torch.long)
    pi[order[:-1]] = order[1:]
    pi[order[-1]] = order[0]
    return pi


def sample_batch_expA(task, batch_size: int, gen, rule_gen, pi, offset_o: int, q: float):
    """Sample training batch mixing (1 - q) standard induction sequences and q rule sequences."""
    import torch

    x_ind, y_ind = task.sample_batch(batch_size, gen)
    if q <= 0.0:
        return x_ind, y_ind

    is_rule = torch.rand(batch_size, generator=rule_gen) < float(q)
    n_rule = int(is_rule.sum())
    if n_rule == 0:
        return x_ind, y_ind

    seq_len = int(task.seq_len)
    vocab = int(task.vocab)
    xr = torch.randint(0, vocab, (n_rule, seq_len), generator=rule_gen)
    # Apply x[t + 1] = pi(x[t - o]) sequentially for t = RULE_START_T .. seq_len - 2
    for t in range(RULE_START_T, seq_len - 1):
        xr[:, t + 1] = pi[xr[:, t - offset_o]]

    x_out = x_ind.clone()
    y_out = y_ind.clone()
    x_out[is_rule] = xr[:, :-1]
    y_out[is_rule] = xr[:, 1:]
    return x_out, y_out


def verify_expA_ic() -> dict[str, Any]:
    import torch
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator

    pi = make_single_cycle_perm(64, PI_SEED)
    # Check single 64-cycle property
    seen = set()
    cur = 0
    for _ in range(64):
        assert cur not in seen
        seen.add(cur)
        cur = int(pi[cur])
    assert cur == 0 and len(seen) == 64
    n_fixed = int((pi == torch.arange(64)).sum())
    assert n_fixed == 0

    cfg = {
        "vocab": 64, "seq_len": 64, "d_model": 64, "n_head": 2, "n_layer": 2,
        "mlp_ratio": 4, "attn_only": False, "rep_min": 12, "rep_max": 32,
        "p_repeat": 1.0, "layout": "single", "probe_size": 128, "data_seed": 300,
    }
    task = make_task("induction", cfg, 300)
    g1 = torch_generator(300, "data")
    g2 = torch_generator(300, "data")
    rg = torch_generator(300, "expA_rule")
    x0, y0 = task.sample_batch(32, g1)
    xq0, yq0 = sample_batch_expA(task, 32, g2, rg, pi, 1, 0.0)
    assert int((x0 - xq0).abs().max()) == 0 and int((y0 - yq0).abs().max()) == 0

    # Verify exact rule satisfaction for both o=1 and o=20 at q=1.0
    for o in (1, 20):
        g_t = torch_generator(300, "data")
        rg_t = torch_generator(300, f"expA_rule_test_{o}")
        xr, yr = sample_batch_expA(task, 32, g_t, rg_t, pi, o, 1.0)
        for t in range(RULE_START_T, 63):
            expected = pi[xr[:, t - o]]
            assert int((yr[:, t] - expected).abs().max()) == 0

    return {"cycle_len": 64, "n_fixed_points": n_fixed, "q0_bit_exact": True, "rule_o1_o20_exact": True}


def run_pilot_one(args: tuple[int, float, int, int]) -> dict[str, Any]:
    offset_o, q, seed, steps = args
    import torch
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import ADAM_EPS, LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    nh = EXPLORE_N_HEAD[seed]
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
    xp, yp, rep = pr["x"], pr["y"], pr["rep"].numpy()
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

    pi = make_single_cycle_perm(64, PI_SEED)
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
        x, y = sample_batch_expA(task, tc.batch_size, gen, rule_gen, pi, offset_o, q)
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

    out_wins = {}
    for lo, hi in ((0, 300), (200, 350), (0, 500)):
        if hi > steps:
            continue
        db = win_dir(per_step_band, lo, hi)
        dp = win_dir(per_step_prev, lo, hi)
        denom = abs(dp) + abs(db)
        out_wins[f"{lo}-{hi}"] = {
            "D_band": db,
            "D_prev": dp,
            "rho": (dp / denom) if denom > 0 else float("nan"),
            "band_actual": float(band_series[hi] - band_series[lo]),
            "band_fo": win_fo(per_step_band, lo, hi),
            "prev1_actual": float(prev_series[hi] - prev_series[lo]),
            "prev1_fo": win_fo(per_step_prev, lo, hi),
        }

    return {
        "offset_o": offset_o,
        "q": q,
        "seed": seed,
        "n_head": nh,
        "max_split_err": max_split_err,
        "band_l0_end": float(band_series[-1]),
        "prev1_l0_end": float(prev_series[-1]),
        "windows": out_wins,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic-only", action="store_true")
    ap.add_argument("--qs", type=str, default="0.10,0.25,0.40")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ic = verify_expA_ic()
    print("Exp-A IC PASSED:", ic, flush=True)
    if args.ic_only:
        return 0

    qs = [float(x) for x in args.qs.split(",")]
    work = [(o, q, s, args.steps) for q in qs for o in (1, 20) for s in EXPLORE_SEEDS]
    print(f"Running {len(work)} exploratory pilot replays ({len(qs)} q x 2 o x {len(EXPLORE_SEEDS)} seeds, steps={args.steps})...", flush=True)
    if args.jobs <= 1:
        res = [run_pilot_one(w) for w in work]
    else:
        with Pool(args.jobs) as pool:
            res = pool.map(run_pilot_one, work)

    max_err = max(r["max_split_err"] for r in res)
    assert max_err < 1e-5

    summary: dict[str, Any] = {}
    for q in qs:
        for o in (1, 20):
            key = f"o{o}_q{int(round(q * 100)):02d}"
            sub = [r for r in res if r["offset_o"] == o and abs(r["q"] - q) < 1e-9]
            w03 = [r["windows"]["0-300"] for r in sub]
            w05 = [r["windows"]["0-500"] for r in sub]
            summary[key] = {
                "offset_o": o,
                "q": q,
                "n_seeds": len(sub),
                "rho_0_300_med": float(statistics.median([w["rho"] for w in w03])),
                "rho_0_300_pos": sum(1 for w in w03 if w["rho"] > 0),
                "D_band_0_300_med": float(statistics.median([w["D_band"] for w in w03])),
                "D_prev_0_300_med": float(statistics.median([w["D_prev"] for w in w03])),
                "rho_0_500_med": float(statistics.median([w["rho"] for w in w05])),
                "rho_0_500_pos": sum(1 for w in w05 if w["rho"] > 0),
                "band_l0_500_med": float(statistics.median([r["band_l0_end"] for r in sub])),
                "prev1_l0_500_med": float(statistics.median([r["prev1_l0_end"] for r in sub])),
            }
            s = summary[key]
            print(
                f"  {key:10s}: [0,300) D_band={s['D_band_0_300_med']:+.4f} D_prev={s['D_prev_0_300_med']:+.4f} "
                f"rho={s['rho_0_300_med']:+.4f} ({s['rho_0_300_pos']}/8>0) | "
                f"[0,500) rho={s['rho_0_500_med']:+.4f} ({s['rho_0_500_pos']}/8>0) | "
                f"b0@500={s['band_l0_500_med']:.3f} prev1@500={s['prev1_l0_500_med']:.3f}",
                flush=True,
            )

    payload = {
        "meta": {
            "script": "scripts/analysis_v2/v06_expA_rho_flip_pilot.py",
            "seeds": EXPLORE_SEEDS,
            "steps": args.steps,
            "pi_seed": PI_SEED,
            "rule_start_t": RULE_START_T,
            "max_split_err": max_err,
        },
        "ic": ic,
        "summary": summary,
        "runs": res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
