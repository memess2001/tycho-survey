"""Separate <BOS> Causal Dissection Suite (Outside Experiment A's Holm Family, per 390c36e §3.7).

Tests whether the 18/24 -> 2/24 (21/24 shifted relays) collapse in `V06-S3-rope-bos` (`2cbb57c`)
causally requires the emergent common mean vector of content embeddings `tok.weight[:64]`.

Cells (2L RoPE + MLP, lr=1e-3, AdamW wd=0.1, warmup=200, confirmation seeds 1048..1071, 12k steps):
  1. V06-BOS-demean         : V06-S3-rope-bos + subtract mean(tok.weight[:64], dim=0) at step 0 and after every opt.step
  2. V06-BOS-demean-blocked : V06-BOS-demean + Layer-0 direct path blocked (h_out = h2 - d)

Cache (isolated): work/v06_bos_demean_suite/
Outputs:
  - docs/results/v2_analysis/v06_bos_demean_results.json
  - docs/results/v2_analysis/v06_bos_demean_early_curves_summary.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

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


s3 = _load("v06_step3_rope_suite")
w7 = s3.w7
p2 = s3.p2
an = s3.an
rc = s3.rc

CACHE_DIR = REPO / "work" / "v06_bos_demean_suite"
OUT_RESULTS = REPO / "docs" / "results" / "v2_analysis" / "v06_bos_demean_results.json"
OUT_EARLY = REPO / "docs" / "results" / "v2_analysis" / "v06_bos_demean_early_curves_summary.json"
S3_RESULTS_JSON = REPO / "docs" / "results" / "v2_analysis" / "v06_step3_rope_results.json"
W7_RESULTS_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_results.json"

SEEDS_H2 = list(range(1048, 1060))
SEEDS_H4 = list(range(1060, 1072))
SEEDS_ALL = SEEDS_H2 + SEEDS_H4
N_HEAD = {**{s: 2 for s in SEEDS_H2}, **{s: 4 for s in SEEDS_H4}}

BOS_DM_STAT_KEYS = tuple(s3.S3_STAT_KEYS) + ("tok_mean_over_rms", "ln1_bias_rms", "bos_emb_rms")
THRESH_LOSSES = (0.25, 0.30, 0.40, 0.50)
THRESH_DECOYS = (0.85, 0.90, 0.95)


@dataclass(frozen=True)
class BosDmCell:
    cell_id: str
    demean_tok: bool = True
    blocked: bool = False
    steps: int = 12_000
    note: str = ""


BOS_DM_CELLS: list[BosDmCell] = [
    BosDmCell("V06-BOS-demean", demean_tok=True, blocked=False,
              note="V06-S3-rope-bos + subtract common mean of tok[:64] at step 0 and after every step"),
    BosDmCell("V06-BOS-demean-blocked", demean_tok=True, blocked=True,
              note="V06-BOS-demean + Layer-0 direct path blocked"),
]


def make_job(sp: BosDmCell, seed: int, n_head: int, steps_override: int | None = None) -> dict[str, Any]:
    steps = sp.steps if steps_override is None else steps_override
    return {
        "name": f"{sp.cell_id}_h{n_head}_s{seed}",
        "cell_id": sp.cell_id,
        "role": "bos_causal",
        "seed": int(seed),
        "use_rope": True,
        "use_const": False,
        "const_scale": 1.0,
        "const_learnable": True,
        "direct_k": 1.0,
        "switch_step": 1000,
        "use_bos": True,
        "demean_tok": bool(sp.demean_tok),
        "blocked": bool(sp.blocked),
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
            "p_repeat": 1.0,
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


def _project_content_tok_zero_mean(model) -> None:
    import torch

    with torch.no_grad():
        model.tok.weight[:64].sub_(model.tok.weight[:64].mean(dim=0, keepdim=True))


def measure_stats_bos_dm(model, task, cs, *, eval_blocked: bool) -> dict[str, float]:
    import torch

    out = s3.measure_stats_s3(model, task, cs, use_bos=True, eval_blocked=eval_blocked)
    with torch.no_grad():
        tok64 = model.tok.weight[:64]
        tm = float((tok64.mean(dim=0) ** 2).mean().sqrt())
        tr = float((tok64 ** 2).mean().sqrt())
        out["tok_mean_over_rms"] = tm / max(tr, 1e-12)
        out["ln1_bias_rms"] = float((model.blocks[0].ln1.bias ** 2).mean().sqrt())
        out["bos_emb_rms"] = float((model.tok.weight[64] ** 2).mean().sqrt())
    return out


def train_bos_dm(job: dict[str, Any], dense: bool = True):
    import torch
    import torch.nn.functional as F
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    blocked = bool(job["blocked"])
    demean = bool(job["demean_tok"])

    model = s3.build_s3_model(task, int(job["seed"]), False, 1.0, True, use_bos=True, blocked=blocked)
    if demean:
        _project_content_tok_zero_mean(model)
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

    cs = [p2.rope_cos_sin(model.max_len, b.attn.d_head) for b in model.blocks]
    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")

    stats_by_step: dict[int, dict[str, float]] = {}
    if 0 in mset:
        stats_by_step[0] = measure_stats_bos_dm(model, task, cs, eval_blocked=blocked)

    for step in range(steps):
        x, y = task.sample_batch(tc.batch_size, gen)
        logits_all = model(s3.prepend_bos(x))
        logits_eff = logits_all[:, 1:, :]
        loss = F.cross_entropy(logits_eff.reshape(-1, logits_eff.shape[-1]), y.reshape(-1))
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        lr_now = lr_at(step, tc) if use_schedule else tc.lr
        opt.step(grads, lr_now)
        if demean:
            _project_content_tok_zero_mean(model)
        step1 = step + 1
        if step1 in mset:
            stats_by_step[step1] = measure_stats_bos_dm(model, task, cs, eval_blocked=blocked)

    return model, task, msteps, stats_by_step


def _run_bos_dm_worker(job: dict[str, Any]) -> tuple[str, float, float, float]:
    out_path = CACHE_DIR / f"{job['name']}.npz"
    if out_path.exists():
        with np.load(out_path, allow_pickle=False) as f:
            return job["name"], float(f["stat_loss_rep"][-1]), float(f["stat_band_l0"][-1]), 0.0

    t0 = time.perf_counter()
    model, _, msteps, stats_by_step = train_bos_dm(job, dense=True)
    wall = time.perf_counter() - t0

    meta = dict(job)
    meta["wall_s"] = round(wall, 3)
    save: dict[str, Any] = {
        "meta_json": np.array(json.dumps(meta)),
        "lc_step": np.array(msteps, dtype=np.int64),
    }
    for k in BOS_DM_STAT_KEYS:
        save[f"stat_{k}"] = np.array([stats_by_step[s][k] for s in msteps], dtype=np.float32)
    for k, v in model.state_dict().items():
        save[f"param/{k}"] = v.detach().cpu().numpy()

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save)
    tmp.replace(out_path)
    return job["name"], float(stats_by_step[msteps[-1]]["loss_rep"]), float(stats_by_step[msteps[-1]]["band_l0"]), wall


def verify_ic_bos_demean() -> dict[str, Any]:
    import torch

    # IC-1: demean=False matches V06-S3-rope-bos (train_s3) bit-for-bit over 5 steps
    j_dm0 = make_job(BosDmCell("ic-nodm", demean_tok=False, blocked=False), 1048, 2, steps_override=5)
    j_s3 = s3.make_job(s3.CELL_MAP["V06-S3-rope-bos"], 1048, 2, steps_override=5)
    m_dm0, t0, _, _ = train_bos_dm(j_dm0, dense=False)
    m_s3, _, _, _ = s3.train_s3(j_s3, dense=False)
    xb = s3.prepend_bos(t0._probe["x"][:8])
    with torch.no_grad():
        ic1_logit_diff = float((m_dm0(xb) - m_s3(xb)).abs().max())
        ic1_param_diff = max(float((p1 - p2_).abs().max()) for p1, p2_ in zip(m_dm0.parameters(), m_s3.parameters()))

    # IC-2: demean=True enforces zero mean on tok[:64] while leaving tok[64] untouched/nonzero
    j_dm1 = make_job(BOS_DM_CELLS[0], 1048, 2, steps_override=5)
    m_dm1, _, _, st1 = train_bos_dm(j_dm1, dense=False)
    with torch.no_grad():
        mean_abs_max = float(m_dm1.tok.weight[:64].mean(dim=0).abs().max())
        bos_norm = float(m_dm1.tok.weight[64].norm())

    all_pass = ic1_logit_diff == 0.0 and ic1_param_diff == 0.0 and mean_abs_max < 1e-7 and bos_norm > 0.01
    out = {
        "ic1_nodemean_vs_s3_bos_logit_diff": ic1_logit_diff,
        "ic1_nodemean_vs_s3_bos_param_diff": ic1_param_diff,
        "ic2_tok64_mean_abs_max": mean_abs_max,
        "ic2_bos_row_norm": bos_norm,
        "all_pass": all_pass,
    }
    assert all_pass, f"BOS-demean IC failed: {out}"
    return out


def mcnemar_exact(a_map: dict[int, bool], b_map: dict[int, bool]) -> dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    n01 = sum((not a_map[k]) and b_map[k] for k in keys)
    n10 = sum(a_map[k] and (not b_map[k]) for k in keys)
    n = n01 + n10
    p = float(binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    return {"n": len(keys), "a": sum(a_map[k] for k in keys), "b": sum(b_map[k] for k in keys),
            "delta": sum(b_map[k] for k in keys) - sum(a_map[k] for k in keys), "n01": n01, "n10": n10, "p_exact": p}


def analyze_bos_dm(ic: dict[str, Any], jobs: int) -> None:
    npz_paths = sorted(str(CACHE_DIR / f"{make_job(c, s, N_HEAD[s])['name']}.npz") for c in BOS_DM_CELLS for s in SEEDS_ALL)
    missing = [p for p in npz_paths if not Path(p).exists()]
    assert not missing, f"Missing {len(missing)} checkpoints"

    print(f"Classifying {len(npz_paths)} BOS-demean runs...", flush=True)
    if jobs <= 1:
        runs = [s3._classify_s3_worker(p) for p in npz_paths]
    else:
        with Pool(min(jobs, 24)) as pool:
            runs = pool.map(s3._classify_s3_worker, npz_paths)

    early_summary: dict[str, Any] = {}
    for c in BOS_DM_CELLS:
        arrs: dict[str, list[np.ndarray]] = {}
        steps_ref = None
        for s in SEEDS_ALL:
            p = CACHE_DIR / f"{make_job(c, s, N_HEAD[s])['name']}.npz"
            with np.load(p, allow_pickle=False) as f:
                steps_ref = f["lc_step"].astype(int).tolist()
                for k in BOS_DM_STAT_KEYS:
                    if f"stat_{k}" in f.files:
                        arrs.setdefault(k, []).append(f[f"stat_{k}"].astype(np.float64))
        cur: dict[str, Any] = {"steps": steps_ref}
        for k, mats in arrs.items():
            mat = np.stack(mats, axis=0)
            cur[k] = {
                "median": [round(float(x), 5) for x in np.median(mat, axis=0)],
                "q25": [round(float(x), 5) for x in np.quantile(mat, 0.25, axis=0)],
                "q75": [round(float(x), 5) for x in np.quantile(mat, 0.75, axis=0)],
            }
        early_summary[c.cell_id] = cur
    OUT_EARLY.write_text(json.dumps(early_summary, indent=2) + "\n")

    by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_cell.setdefault(r["cell_id"], []).append(r)

    cells_summary: dict[str, Any] = {}
    for c in BOS_DM_CELLS:
        cid = c.cell_id
        cr = sorted(by_cell[cid], key=lambda x: x["seed"])
        cats = Counter(r["cat"] for r in cr)
        r_deltas = Counter(r["relay_delta"] for r in cr if r["cat"] == "R")
        st = early_summary[cid]["steps"]
        b0_med = early_summary[cid]["band_l0"]["median"]
        hit70 = next((int(s) for s, v in zip(st, b0_med) if s <= 1500 and v >= 0.70), -1)
        t12 = [
            sum(math.isfinite(r["loss_rep"]) and math.isfinite(r["deep_decoy_over_clean"])
                and r["loss_rep"] < lt and r["deep_decoy_over_clean"] >= dt for r in cr)
            for lt in THRESH_LOSSES for dt in THRESH_DECOYS
        ]
        cells_summary[cid] = {
            "n": len(cr),
            "bt": sum(r["is_bt"] for r in cr),
            "bt_h2": sum(r["is_bt"] for r in cr if r["n_head"] == 2),
            "bt_h4": sum(r["is_bt"] for r in cr if r["n_head"] == 4),
            "thresh12_range": [int(min(t12)), int(max(t12))],
            "counts": dict(cats),
            "relay_deltas": {str(k): v for k, v in sorted(r_deltas.items())},
            "l0_band_dom_step600": sum(r["l0_band_dom_step600"] for r in cr),
            "med_curve_hit70_step": hit70,
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_const_share_l0_step600": early_summary[cid]["const_share_l0"]["median"][st.index(600)],
            "med_const_share_l0_step1000": early_summary[cid]["const_share_l0"]["median"][st.index(1000)],
            "med_tok_mean_over_rms_step600": early_summary[cid]["tok_mean_over_rms"]["median"][st.index(600)],
            "med_ln1_bias_rms_step600": early_summary[cid]["ln1_bias_rms"]["median"][st.index(600)],
            "med_bos_attn_l0_step600": float(np.median([r["bos_attn_l0_step600"] for r in cr])),
        }

    # Contrasts vs committed V06-S3-rope-bos (2/24) and W7-5-rope-1e3 (18/24)
    s3_runs = json.load(open(S3_RESULTS_JSON))["runs"]
    w7_runs = json.load(open(W7_RESULTS_JSON))["runs"]
    bos_bt = {int(r["seed"]): bool(r["is_bt"]) for r in s3_runs if r["cell_id"] == "V06-S3-rope-bos"}
    rope_bt = {int(r["seed"]): bool(r["is_bt"]) for r in w7_runs if r["cell_id"] == "W7-5-rope-1e3"}
    dm_bt = {int(r["seed"]): bool(r["is_bt"]) for r in by_cell["V06-BOS-demean"]}
    dmb_bt = {int(r["seed"]): bool(r["is_bt"]) for r in by_cell["V06-BOS-demean-blocked"]}

    contrasts = {
        "bos_demean_vs_bos_BT": mcnemar_exact(bos_bt, dm_bt),
        "bos_demean_blocked_vs_bos_demean_BT": mcnemar_exact(dm_bt, dmb_bt),
        "bos_demean_vs_rope_base_BT": mcnemar_exact(rope_bt, dm_bt),
    }

    payload = {
        "meta": {"script": "scripts/analysis_v2/v06_bos_demean_suite.py", "spec": "docs/results/v06_expA_rho_flip_spec.md#5", "n_cells": 2, "n_runs": len(runs)},
        "integrity_checks": ic,
        "cells": cells_summary,
        "contrasts": contrasts,
        "runs": runs,
    }
    OUT_RESULTS.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== SEPARATE <BOS>-DEMEAN CAUSAL SUITE SUMMARY ===")
    for cid, v in cells_summary.items():
        print(
            f"  {cid:24s}: B_T={v['bt']:2d}/24 (2h={v['bt_h2']}, 4h={v['bt_h4']}, t12={v['thresh12_range']}) | "
            f"L0dom600={v['l0_band_dom_step600']:2d}/24 | hit70={v['med_curve_hit70_step']:4d} | "
            f"const0@600={v['med_const_share_l0_step600']:.4f} tok_m@600={v['med_tok_mean_over_rms_step600']:.2e} | cats={v['counts']}",
            flush=True,
        )
    for k, v in contrasts.items():
        print(f"  {k:38s}: {v['a']:2d} -> {v['b']:2d} (delta={v['delta']:+3d}, p_exact={v['p_exact']:.3e})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=48)
    args = ap.parse_args()

    ic = verify_ic_bos_demean()
    print("BOS-demean IC PASSED:", json.dumps(ic), flush=True)
    if args.ic_only:
        return 0

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not args.analyze_only:
        jobs_list = [make_job(c, s, N_HEAD[s]) for c in BOS_DM_CELLS for s in SEEDS_ALL]
        print(f"Running {len(jobs_list)} BOS-demean 12k jobs (2 cells x 24 seeds) with jobs={args.jobs}...", flush=True)
        t0 = time.perf_counter()
        if args.jobs <= 1:
            done = [_run_bos_dm_worker(j) for j in jobs_list]
        else:
            with Pool(args.jobs) as pool:
                done = pool.map(_run_bos_dm_worker, jobs_list)
        print(f"Completed {len(done)} BOS-demean runs in {time.perf_counter() - t0:.1f}s.", flush=True)

    analyze_bos_dm(ic, jobs=args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
