"""Wave 3 of Relay Mechanistic Controls (7 cells x 24 fresh seeds = 168 runs on s82).

Pre-registration spec: ``docs/results/relay_lit_controls_wave3_spec.md``
Motivated by ``notes/relay_draft_v01_review_2026-12-08.md`` (§4, §B, §E; 58632b4):
  1. W3-4l-l0out-lr01:  4L abs-pos + MLP (D1-abs-24k base, 24k steps), L0 attn.proj & mlp.2 LR x0.10
  2. W3-early-lr01:     2L M1-base (12k), L0 attn.proj & mlp.2 LR x0.10 for step < 1000, then 1.0x
  3. W3-late-lr01:      2L M1-base (12k), L0 attn.proj & mlp.2 LR x1.0 for step < 1000, then 0.10x
  4. W3-attn-lr01:      2L M1-base (12k), ONLY blocks.0.attn.proj.* LR x0.10
  5. W3-mlp-lr01:       2L M1-base (12k), ONLY blocks.0.mlp.2.* LR x0.10
  6. W3-init4-lr01:     2L M1-base (12k), L0 attn.proj & mlp.2 init x4.0 + LR x0.10
  7. W3-init025-lr05:   2L M1-base (12k), L0 attn.proj & mlp.2 init x0.25 + LR x0.50

Longest-first scheduling: all 24 4L-24k jobs start at t=0 alongside 60 2L-12k jobs on 84 workers.
Cache directory: ``work/relay_lit_controls_wave3/`` (strictly isolated).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time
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
rc = lc.rc
p2 = lc.p2
STAT_KEYS = lc.STAT_KEYS
SEEDS_H2 = lc.SEEDS_H2  # 1048..1059
SEEDS_H4 = lc.SEEDS_H4  # 1060..1071


@dataclass(frozen=True)
class W3Cell:
    cell_id: str
    group: str
    n_layer: int = 2
    steps: int = 12_000
    target_scope: str = "l0_out"   # "l0_out" | "l0_attn_out" | "l0_mlp_out" | "none"
    init_scale: float | None = None
    lr_scale_early: float = 1.0    # multiplier for step < switch_step (or all steps if switch_step is None)
    lr_scale_late: float = 1.0     # multiplier for step >= switch_step (ignored if switch_step is None)
    switch_step: int | None = None
    note: str = ""


# Scheduled longest-first (4L 24k first) for optimal 84-worker packing
WAVE3_CELLS: list[W3Cell] = [
    W3Cell("W3-4l-l0out-lr01", "W3-Depth", n_layer=4, steps=24_000, target_scope="l0_out",
           lr_scale_early=0.10, lr_scale_late=0.10, note="4L abs + MLP (24k), L0 attn.proj & mlp.2 LR x0.10"),
    W3Cell("W3-early-lr01", "W3-Window", target_scope="l0_out",
           lr_scale_early=0.10, lr_scale_late=1.0, switch_step=1000,
           note="2L M1, L0-out LR x0.10 for step < 1000 then 1.0x"),
    W3Cell("W3-late-lr01", "W3-Window", target_scope="l0_out",
           lr_scale_early=1.0, lr_scale_late=0.10, switch_step=1000,
           note="2L M1, L0-out LR x1.0 for step < 1000 then 0.10x"),
    W3Cell("W3-attn-lr01", "W3-Branch", target_scope="l0_attn_out",
           lr_scale_early=0.10, lr_scale_late=0.10, note="2L M1, ONLY L0 attn.proj LR x0.10"),
    W3Cell("W3-mlp-lr01", "W3-Branch", target_scope="l0_mlp_out",
           lr_scale_early=0.10, lr_scale_late=0.10, note="2L M1, ONLY L0 mlp.2 LR x0.10"),
    W3Cell("W3-init4-lr01", "W3-Interact", target_scope="l0_out", init_scale=4.0,
           lr_scale_early=0.10, lr_scale_late=0.10, note="2L M1, L0-out init x4.0 + LR x0.10"),
    W3Cell("W3-init025-lr05", "W3-Interact", target_scope="l0_out", init_scale=0.25,
           lr_scale_early=0.50, lr_scale_late=0.50, note="2L M1, L0-out init x0.25 + LR x0.50"),
]

DISPLAY_ORDER = [
    "W3-4l-l0out-lr01",
    "W3-early-lr01",
    "W3-late-lr01",
    "W3-attn-lr01",
    "W3-mlp-lr01",
    "W3-init4-lr01",
    "W3-init025-lr05",
]
CELL_MAP = {c.cell_id: c for c in WAVE3_CELLS}


def _matches_scope(name: str, scope: str) -> bool:
    if scope == "l0_out":
        return name.startswith("blocks.0.attn.proj.") or name.startswith("blocks.0.mlp.2.")
    if scope == "l0_attn_out":
        return name.startswith("blocks.0.attn.proj.")
    if scope == "l0_mlp_out":
        return name.startswith("blocks.0.mlp.2.")
    if scope == "none":
        return False
    raise ValueError(f"Unknown scope: {scope!r}")


def make_job(sp: W3Cell, seed: int, n_head: int, *, steps_override: int | None = None,
             switch_override: int | None = None, name_override: str | None = None) -> dict[str, Any]:
    steps = int(steps_override if steps_override is not None else sp.steps)
    sw = sp.switch_step if switch_override is None else switch_override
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
            "n_layer": sp.n_layer,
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
        "init_scale": sp.init_scale,
        "lr_scale_early": sp.lr_scale_early,
        "lr_scale_late": sp.lr_scale_late,
        "switch_step": sw,
    }


def train_w3(job: dict[str, Any]):
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    steps = int(job["train"]["steps"])
    at = rc.measure_steps(steps)
    at_set = set(at)

    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()

    scope = str(job["target_scope"])
    init_scale = job.get("init_scale")
    if init_scale is not None:
        sf = float(init_scale)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if _matches_scope(name, scope):
                    p.mul_(sf)

    model.train()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]

    lr_early = float(job["lr_scale_early"])
    lr_late = float(job["lr_scale_late"])
    switch_step = job.get("switch_step")
    needs_split = (scope != "none") and (lr_early != 1.0 or lr_late != 1.0)

    if needs_split:
        tgt_idxs = [i for i, (n, _) in enumerate(named_params) if _matches_scope(n, scope)]
        rest_idxs = [i for i, (n, _) in enumerate(named_params) if not _matches_scope(n, scope)]
        opt_rest = LeanOptimizer([params[i] for i in rest_idxs], tc)
        opt_tgt = LeanOptimizer([params[i] for i in tgt_idxs], tc)
    else:
        tgt_idxs = []
        rest_idxs = list(range(len(params)))
        opt_rest = LeanOptimizer(params, tc)
        opt_tgt = None

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    stats: dict[int, dict[str, float]] = {}

    for step in range(steps + 1):
        if step in at_set:
            model.eval()
            stats[step] = p2.measure_stats(model, task)
            model.train()
        if step == steps:
            break
        x, y = task.sample_batch(tc.batch_size, gen)
        loss = task.loss(model(x), y)
        step_lr = lr_at(step, tc) if use_schedule else tc.lr
        all_grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        if opt_tgt is None:
            opt_rest.step(all_grads, step_lr)
        else:
            mult = lr_early if (switch_step is None or step < int(switch_step)) else lr_late
            opt_rest.step([all_grads[i] for i in rest_idxs], step_lr)
            opt_tgt.step([all_grads[i] for i in tgt_idxs], step_lr * mult)

    model.eval()
    return model, task, at, stats


def verify_ic_wave3() -> dict[str, Any]:
    """Run IC-W3.1..5 strictly on exploratory seed=300 (never touches 1048..1071)."""
    import torch

    def max_w_diff(m1, m2) -> float:
        return max(
            float((a - b).abs().max())
            for a, b in zip(m1.state_dict().values(), m2.state_dict().values())
        )

    # IC-W3.1: 4L identity vs Phase 2 D1-abs-24k (10 steps, seed 300)
    sp_4l_id = W3Cell("IC-4l-id", "IC", n_layer=4, steps=10, target_scope="none")
    m_p2_4l, t_4l, _, _ = p2.train_p2(p2.make_job(p2.CELL_MAP["D1-abs-24k"], 300, 2, steps_override=10, name_override="icw3_p2_4l"))
    m_w3_4l, _, _, _ = train_w3(make_job(sp_4l_id, 300, 2, steps_override=10, name_override="icw3_w3_4l"))
    d_4l_id = max_w_diff(m_p2_4l, m_w3_4l)
    assert d_4l_id == 0.0, f"IC-W3.1 failed: {d_4l_id}"

    # IC-W3.2: Step-0 forward invariance for all 5 LR-only cells
    sp_2l_id = W3Cell("IC-2l-id", "IC", n_layer=2, steps=0, target_scope="none")
    m_b2, t_2l, _, _ = train_w3(make_job(sp_2l_id, 300, 2, steps_override=0, name_override="icw3_b2"))
    m_b4, _, _, _ = train_w3(make_job(sp_4l_id, 300, 2, steps_override=0, name_override="icw3_b4"))
    x2 = t_2l._probe["x"][:8]
    x4 = t_4l._probe["x"][:8]
    fwd0_diffs: dict[str, float] = {}
    for cid in ("W3-4l-l0out-lr01", "W3-early-lr01", "W3-late-lr01", "W3-attn-lr01", "W3-mlp-lr01"):
        sp = CELL_MAP[cid]
        m_c, _, _, _ = train_w3(make_job(sp, 300, 2, steps_override=0, name_override=f"icw3_f0_{cid}"))
        ref_m = m_b4 if sp.n_layer == 4 else m_b2
        xx = x4 if sp.n_layer == 4 else x2
        with torch.no_grad():
            fd = float((ref_m(xx) - m_c(xx)).abs().max())
        assert fd == 0.0, f"IC-W3.2 failed on {cid}: {fd}"
        fwd0_diffs[cid] = fd

    # IC-W3.3: Bit-exact prefix equivalence before switch_step=6 & divergence after switch_step
    m_lc_base6, _, _, _ = lc.train_lc(lc.make_job(lc.LCCell("IC-id", "IC"), 300, 2, steps_override=6, name_override="icw3_lcb6"))
    m_lc_lr01_6, _, _, _ = lc.train_lc(lc.make_job(lc.CELL_MAP["LC2-l0out-lr01"], 300, 2, steps_override=6, name_override="icw3_lcr6"))
    m_early6, _, _, _ = train_w3(make_job(CELL_MAP["W3-early-lr01"], 300, 2, steps_override=6, switch_override=6, name_override="icw3_e6"))
    m_late6, _, _, _ = train_w3(make_job(CELL_MAP["W3-late-lr01"], 300, 2, steps_override=6, switch_override=6, name_override="icw3_l6"))
    d_early_pre = max_w_diff(m_early6, m_lc_lr01_6)
    d_late_pre = max_w_diff(m_late6, m_lc_base6)
    assert d_early_pre == 0.0, f"IC-W3.3 early prefix failed: {d_early_pre}"
    assert d_late_pre == 0.0, f"IC-W3.3 late prefix failed: {d_late_pre}"

    # Verify post-switch divergence at step 10 (switch at 6)
    m_lc_base10, _, _, _ = lc.train_lc(lc.make_job(lc.LCCell("IC-id", "IC"), 300, 2, steps_override=10, name_override="icw3_lcb10"))
    m_lc_lr01_10, _, _, _ = lc.train_lc(lc.make_job(lc.CELL_MAP["LC2-l0out-lr01"], 300, 2, steps_override=10, name_override="icw3_lcr10"))
    m_early10, _, _, _ = train_w3(make_job(CELL_MAP["W3-early-lr01"], 300, 2, steps_override=10, switch_override=6, name_override="icw3_e10"))
    m_late10, _, _, _ = train_w3(make_job(CELL_MAP["W3-late-lr01"], 300, 2, steps_override=10, switch_override=6, name_override="icw3_l10"))
    d_early_post = max_w_diff(m_early10, m_lc_lr01_10)
    d_late_post = max_w_diff(m_late10, m_lc_base10)
    assert d_early_post > 1e-6 and d_late_post > 1e-6, f"IC-W3.3 post-switch did not diverge: {d_early_post}, {d_late_post}"

    # IC-W3.4: Exact tensor counts for scopes
    pnames = [n for n, _ in m_b2.named_parameters()]
    counts = {
        "l0_out": [n for n in pnames if _matches_scope(n, "l0_out")],
        "l0_attn_out": [n for n in pnames if _matches_scope(n, "l0_attn_out")],
        "l0_mlp_out": [n for n in pnames if _matches_scope(n, "l0_mlp_out")],
    }
    assert len(counts["l0_out"]) == 4 and len(counts["l0_attn_out"]) == 2 and len(counts["l0_mlp_out"]) == 2

    # IC-W3.5: Exact init scaling ratios for W3-init4-lr01 and W3-init025-lr05
    init_checks: dict[str, dict[str, float]] = {}
    for cid, expected in (("W3-init4-lr01", 4.0), ("W3-init025-lr05", 0.25)):
        m_i, _, _, _ = train_w3(make_job(CELL_MAP[cid], 300, 2, steps_override=0, name_override=f"icw3_{cid}"))
        tgt_ratios = []
        other_diffs = []
        for (n, p_ref), (_, p_cur) in zip(m_b2.named_parameters(), m_i.named_parameters()):
            if _matches_scope(n, "l0_out") and p_ref.ndim >= 2:
                tgt_ratios.append(float(p_cur.norm() / p_ref.norm()))
            elif not _matches_scope(n, "l0_out"):
                other_diffs.append(float((p_cur - p_ref).abs().max()))
        assert all(abs(r - expected) < 1e-6 for r in tgt_ratios), f"IC-W3.5 ratio failed for {cid}: {tgt_ratios}"
        assert max(other_diffs) == 0.0, f"IC-W3.5 leaked outside l0_out for {cid}: {max(other_diffs)}"
        init_checks[cid] = {"ratios": [round(r, 6) for r in tgt_ratios], "max_other_diff": max(other_diffs)}

    res = {
        "ic_w3_1_4l_identity_diff": d_4l_id,
        "ic_w3_2_step0_fwd_diffs": fwd0_diffs,
        "ic_w3_3_early_prefix_diff": d_early_pre,
        "ic_w3_3_late_prefix_diff": d_late_pre,
        "ic_w3_3_early_post_div": round(d_early_post, 6),
        "ic_w3_3_late_post_div": round(d_late_post, 6),
        "ic_w3_4_tensor_counts": {k: len(v) for k, v in counts.items()},
        "ic_w3_5_init_checks": init_checks,
        "pass": True,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def run_one(args: tuple[dict[str, Any], str, bool]) -> str:
    job, work_dir, overwrite = args
    import torch

    out = Path(work_dir) / f"{job['name']}.npz"
    if out.exists() and not overwrite:
        return f"cached {job['name']}"
    t0 = time.monotonic()
    model, _, at, stats = train_w3(job)
    wall_s = time.monotonic() - t0
    arrays = {f"param/{k}": v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    for k in STAT_KEYS:
        arrays[f"stat_{k}"] = np.asarray([stats[s][k] for s in at], dtype=np.float64)
    meta = {
        **job,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "cpu_model": platform.processor() or platform.machine(),
        "num_threads": 1,
        "wall_s": round(wall_s, 3),
    }
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        lc_step=np.asarray(at, dtype=np.int64),
        lc_loss_rep=arrays["stat_loss_rep"],
        meta_json=np.asarray(json.dumps(meta)),
        **arrays,
    )
    os.replace(tmp, out)
    return f"done {job['name']} ({wall_s:.1f}s, loss={stats[at[-1]]['loss_rep']:.3f}, max_src={stats[at[-1]]['max_src_upper_head']:.3f})"


def _mcnemar_exact(a_rows: list[dict], b_rows: list[dict]) -> dict[str, Any]:
    ma = {(r["n_head"], r["seed"]): bool(r["is_bt"]) for r in a_rows}
    mb = {(r["n_head"], r["seed"]): bool(r["is_bt"]) for r in b_rows}
    keys = sorted(set(ma) & set(mb))
    a_only = sum(1 for k in keys if ma[k] and (not mb[k]))
    b_only = sum(1 for k in keys if (not ma[k]) and mb[k])
    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k_min = min(a_only, b_only)
        p_val = min(1.0, 2.0 * sum(comb(n_disc, k) for k in range(k_min + 1)) / (2 ** n_disc))
    return {
        "a_bt": sum(ma[k] for k in keys),
        "b_bt": sum(mb[k] for k in keys),
        "a_only": a_only,
        "b_only": b_only,
        "p_mcnemar": round(p_val, 6),
    }


def analyze_wave3(work_dir: Path, out_json: Path, out_md: Path, workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for cid in DISPLAY_ORDER:
        for nh, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                npz = work_dir / f"{cid}_h{nh}_s{s}.npz"
                if not npz.exists():
                    raise FileNotFoundError(f"Missing {npz}")
                paths.append(str(npz))

    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(lc._classify_lc_worker, paths))

    # Full 24-seed bit-exact step-1000 prefix checks against cached M1-base & LC2-l0out-lr01
    early_prefix_diffs: list[float] = []
    late_prefix_diffs: list[float] = []
    p2_dir = REPO / "work" / "relay_confirm_phase2"
    w1_dir = REPO / "work" / "relay_lit_controls"
    for nh, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
        for s in seeds:
            pe = work_dir / f"W3-early-lr01_h{nh}_s{s}.npz"
            pr = w1_dir / f"LC2-l0out-lr01_h{nh}_s{s}.npz"
            if pe.exists() and pr.exists():
                with np.load(pe) as fe, np.load(pr) as fr:
                    ie = int(np.where(fe["lc_step"].astype(np.int64) == 1000)[0][0])
                    ir = int(np.where(fr["lc_step"].astype(np.int64) == 1000)[0][0])
                    early_prefix_diffs.append(abs(float(fe["lc_loss_rep"][ie]) - float(fr["lc_loss_rep"][ir])))
            pl = work_dir / f"W3-late-lr01_h{nh}_s{s}.npz"
            pb = p2_dir / f"M1-base_h{nh}_s{s}.npz"
            if pl.exists() and pb.exists():
                with np.load(pl) as fl, np.load(pb) as fb:
                    il = int(np.where(fl["lc_step"].astype(np.int64) == 1000)[0][0])
                    ib = int(np.where(fb["lc_step"].astype(np.int64) == 1000)[0][0])
                    late_prefix_diffs.append(abs(float(fl["lc_loss_rep"][il]) - float(fb["lc_loss_rep"][ib])))

    p2_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_phase2_results.json").read_text())
    w1_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_results.json").read_text())
    ref_cells: dict[str, list[dict[str, Any]]] = {}
    for r in p2_res["runs"]:
        ref_cells.setdefault(r["cell_id"], []).append(r)
    for r in w1_res["runs"]:
        ref_cells.setdefault(r["cell_id"], []).append(r)

    by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cell.setdefault(r["cell_id"], []).append(r)

    summary_cells: dict[str, Any] = {}
    lines = [
        "# Relay Station — Mechanistic Controls Wave 3 Summary (`168` Runs, Fresh Seeds `1048–1071`)",
        "",
        f"- Step-1000 prefix check (`W3-early-lr01` vs `LC2-l0out-lr01`, `n={len(early_prefix_diffs)}`): "
        f"`max_diff = {max(early_prefix_diffs) if early_prefix_diffs else float('nan'):.2e}`",
        f"- Step-1000 prefix check (`W3-late-lr01` vs `M1-base`, `n={len(late_prefix_diffs)}`): "
        f"`max_diff = {max(late_prefix_diffs) if late_prefix_diffs else float('nan'):.2e}`",
        "",
        "| Cell ID | Steps | `B_T / 24` (`h2`, `h4`) | Cats (`T_beh/R/U/S/M`) | Med `loss_rep` | Med `decoy` | Med `R1@300` | Primary Comparison (`p`) | Note |",
        "|---|---:|---:|---|---:|---:|---:|---|---|",
    ]

    prim_ref_map = {
        "W3-4l-l0out-lr01": ("D1-abs-24k", ref_cells["D1-abs-24k"]),
        "W3-early-lr01": ("M1-base", ref_cells["M1-base"]),
        "W3-late-lr01": ("W3-early-lr01", by_cell["W3-early-lr01"]),
        "W3-attn-lr01": ("W3-mlp-lr01", by_cell["W3-mlp-lr01"]),
        "W3-mlp-lr01": ("M1-base", ref_cells["M1-base"]),
        "W3-init4-lr01": ("LC2-l0out-lr01", ref_cells["LC2-l0out-lr01"]),
        "W3-init025-lr05": ("LC2-l0out-lr05", ref_cells["LC2-l0out-lr05"]),
    }

    for cid in DISPLAY_ORDER:
        sp = CELL_MAP[cid]
        rs = by_cell[cid]
        bt_all = sum(1 for r in rs if r["is_bt"])
        bt_h2 = sum(1 for r in rs if r["n_head"] == 2 and r["is_bt"])
        bt_h4 = sum(1 for r in rs if r["n_head"] == 4 and r["is_bt"])
        cats = Counter(r["cat"] for r in rs)
        cat_str = f"{cats.get('T_beh',0)}/{cats.get('R',0)}/{cats.get('U',0)}/{cats.get('S',0)}/{cats.get('M',0)}"
        med_loss = float(np.median([r["loss_rep"] for r in rs]))
        med_decoy = float(np.median([r["deep_decoy_over_clean"] for r in rs]))
        med_r1 = float(np.median([r["r1_aligned"] for r in rs]))

        ref_name, ref_rows = prim_ref_map[cid]
        vs_prim = _mcnemar_exact(rs, ref_rows)
        vs_base = _mcnemar_exact(rs, ref_cells["D1-abs-24k" if sp.n_layer == 4 else "M1-base"])
        vs_lr01 = _mcnemar_exact(rs, ref_cells["LC2-l0out-lr01"]) if sp.n_layer == 2 else None

        summary_cells[cid] = {
            "group": sp.group,
            "n_layer": sp.n_layer,
            "steps": sp.steps,
            "note": sp.note,
            "n": len(rs),
            "bt_all": bt_all,
            "bt_h2": bt_h2,
            "bt_h4": bt_h4,
            "cats": dict(cats),
            "med_loss_rep": round(med_loss, 4),
            "med_decoy": round(med_decoy, 4),
            "med_r1_aligned": round(med_r1, 4),
            "primary_ref": ref_name,
            "vs_primary": vs_prim,
            "vs_baseline": vs_base,
            "vs_LC2_l0out_lr01": vs_lr01,
        }
        diff_str = f"{bt_all - vs_prim['b_bt']:+d} vs `{ref_name}` (`p={vs_prim['p_mcnemar']:.4g}`)"
        lines.append(
            f"| `{cid}` | {sp.steps:,} | **{bt_all}/24** (`{bt_h2}`, `{bt_h4}`) | `{cat_str}` | "
            f"{med_loss:.3f} | {med_decoy:.3f} | {med_r1:.3f} | {diff_str} | {sp.note} |"
        )

    out_data = {
        "n_runs": len(records),
        "n_cells": len(DISPLAY_ORDER),
        "early_step1000_checked": len(early_prefix_diffs),
        "early_step1000_max_diff": max(early_prefix_diffs) if early_prefix_diffs else None,
        "late_step1000_checked": len(late_prefix_diffs),
        "late_step1000_max_diff": max(late_prefix_diffs) if late_prefix_diffs else None,
        "cells": summary_cells,
        "runs": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_data, indent=2) + "\n")
    out_md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"\nSaved {out_json} & {out_md}", flush=True)
    return out_data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=REPO / "work" / "relay_lit_controls_wave3")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave3_results.json")
    ap.add_argument("--out-md", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave3_summary.md")
    ap.add_argument("--workers", type=int, default=84)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.ic_only:
        verify_ic_wave3()
        return 0

    if args.analyze_only:
        analyze_wave3(args.work_dir, args.out_json, args.out_md)
        return 0

    ic_res = verify_ic_wave3()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "ic_w3_report.json").write_text(json.dumps(ic_res, indent=2) + "\n")

    jobs = []
    for sp in WAVE3_CELLS:
        for nh, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                jobs.append(make_job(sp, s, nh))

    print(f"Launching {len(jobs)} Wave-3 runs (longest-first: 24 4L-24k + 144 2L-12k) on {args.workers} workers into {args.work_dir}...", flush=True)
    t0 = time.monotonic()
    done = 0
    with Pool(processes=args.workers) as pool:
        for msg in pool.imap_unordered(run_one, [(j, str(args.work_dir), args.overwrite) for j in jobs]):
            done += 1
            if done % 12 == 0 or done == len(jobs):
                print(f"[{done:3d}/{len(jobs)} | {(time.monotonic()-t0)/60:.1f}m] {msg}", flush=True)

    print(f"All {len(jobs)} Wave-3 runs finished in {(time.monotonic()-t0)/60:.2f} min. Running frozen B_T analyzer...", flush=True)
    analyze_wave3(args.work_dir, args.out_json, args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
