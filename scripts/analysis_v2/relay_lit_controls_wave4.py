"""Wave 4 of Relay Mechanistic Controls (6 cells x 24 fresh seeds = 144 runs on s82).

Self-registration spec: ``docs/results/relay_lit_controls_wave4_spec.md``
Motivated by ``notes/relay_external_review_assessment_2026-12-09.md`` (213cf8d):
  1. W4-base-48k:      2L M1-base extended 4x to 48,000 steps (bit-exact 12k prefix)
  2. W4-glob-lr01:     2L M1-base (12k), ALL parameters LR x0.10 (lr = 1e-4)
  3. W4-l1-lr4:        2L M1-base (12k), ONLY blocks.1.{attn,mlp}.* LR x4.0 (4e-3)
  4. W4-win-0-300:     2L M1-base (12k), L0 attn.proj & mlp.2 LR x0.10 for step in [0, 300)
  5. W4-win-300-600:   2L M1-base (12k), L0 attn.proj & mlp.2 LR x0.10 for step in [300, 600)
  6. W4-win-600-1000:  2L M1-base (12k), L0 attn.proj & mlp.2 LR x0.10 for step in [600, 1000)

Longest-first scheduling: all 24 W4-base-48k jobs start at t=0 alongside 60 12k jobs on 84 workers.
Cache directory: ``work/relay_lit_controls_wave4/`` (strictly isolated).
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
w3 = _load_mod("relay_lit_controls_wave3", "relay_lit_controls_wave3.py")
rc = lc.rc
p2 = lc.p2
STAT_KEYS = lc.STAT_KEYS
SEEDS_H2 = lc.SEEDS_H2  # 1048..1059
SEEDS_H4 = lc.SEEDS_H4  # 1060..1071


@dataclass(frozen=True)
class W4Cell:
    cell_id: str
    group: str
    steps: int = 12_000
    target_scope: str = "none"     # "none" | "all" | "l1_all" | "l0_out"
    lr_mult: float = 1.0           # multiplier applied inside [win_start, win_end) (or all steps if None)
    win_start: int | None = None
    win_end: int | None = None
    note: str = ""


# Scheduled longest-first (48k first) for optimal 84-worker packing
WAVE4_CELLS: list[W4Cell] = [
    W4Cell("W4-base-48k", "W4-Horizon", steps=48_000, target_scope="none", lr_mult=1.0,
           note="2L M1-base extended 4x to 48,000 steps (bit-exact 12k prefix)"),
    W4Cell("W4-glob-lr01", "W4-Relative", steps=12_000, target_scope="all", lr_mult=0.10,
           note="2L M1, ALL parameters LR x0.10 (lr = 1e-4, 12k steps)"),
    W4Cell("W4-l1-lr4", "W4-Relative", steps=12_000, target_scope="l1_all", lr_mult=4.0,
           note="2L M1, ONLY blocks.1.{attn,mlp}.* LR x4.0 (4e-3, L0 untouched)"),
    W4Cell("W4-win-0-300", "W4-SubWindow", steps=12_000, target_scope="l0_out", lr_mult=0.10,
           win_start=0, win_end=300,
           note="2L M1, L0-out LR x0.10 ONLY for step in [0, 300)"),
    W4Cell("W4-win-300-600", "W4-SubWindow", steps=12_000, target_scope="l0_out", lr_mult=0.10,
           win_start=300, win_end=600,
           note="2L M1, L0-out LR x0.10 ONLY for step in [300, 600)"),
    W4Cell("W4-win-600-1000", "W4-SubWindow", steps=12_000, target_scope="l0_out", lr_mult=0.10,
           win_start=600, win_end=1000,
           note="2L M1, L0-out LR x0.10 ONLY for step in [600, 1000)"),
]

DISPLAY_ORDER = [
    "W4-base-48k",
    "W4-glob-lr01",
    "W4-l1-lr4",
    "W4-win-0-300",
    "W4-win-300-600",
    "W4-win-600-1000",
]
CELL_MAP = {c.cell_id: c for c in WAVE4_CELLS}


def _matches_scope(name: str, scope: str) -> bool:
    if scope == "none":
        return False
    if scope == "all":
        return True
    if scope == "l1_all":
        return name.startswith("blocks.1.attn.") or name.startswith("blocks.1.mlp.")
    if scope == "l0_out":
        return name.startswith("blocks.0.attn.proj.") or name.startswith("blocks.0.mlp.2.")
    raise ValueError(f"Unknown scope: {scope!r}")


def make_job(sp: W4Cell, seed: int, n_head: int, *, steps_override: int | None = None,
             name_override: str | None = None) -> dict[str, Any]:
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
    }


def train_w4(job: dict[str, Any]):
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
        tgt_idxs = [i for i, (n, _) in enumerate(named_params) if _matches_scope(n, scope)]
        rest_idxs = [i for i, (n, _) in enumerate(named_params) if not _matches_scope(n, scope)]
        opt_rest = LeanOptimizer([params[i] for i in rest_idxs], tc)
        opt_tgt = LeanOptimizer([params[i] for i in tgt_idxs], tc)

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
            in_win = (win_start is None and win_end is None) or (int(win_start) <= step < int(win_end))
            mult = lr_mult if in_win else 1.0
            if opt_rest is not None:
                opt_rest.step([all_grads[i] for i in rest_idxs], step_lr)
                opt_tgt.step([all_grads[i] for i in tgt_idxs], step_lr * mult)
            else:
                opt_tgt.step(all_grads, step_lr * mult)

    model.eval()
    return model, task, at, stats


def verify_ic_wave4() -> dict[str, Any]:
    """Run IC-W4.1..4 strictly on exploratory seed=300 (never touches 1048..1071)."""
    import torch

    def max_w_diff(m1, m2) -> float:
        return max(
            float((a - b).abs().max())
            for a, b in zip(m1.state_dict().values(), m2.state_dict().values())
        )

    # IC-W4.1: W4-base-48k matches M1-base (p2.train_p2) at step 10 to 0.0
    m_p2_10, t_2l, _, _ = p2.train_p2(p2.make_job(p2.CELL_MAP["M1-base"], 300, 2, steps_override=10, name_override="icw4_p2_10"))
    m_w4_10, _, _, _ = train_w4(make_job(CELL_MAP["W4-base-48k"], 300, 2, steps_override=10, name_override="icw4_base_10"))
    d_base_id = max_w_diff(m_p2_10, m_w4_10)
    assert d_base_id == 0.0, f"IC-W4.1 failed: {d_base_id}"

    # IC-W4.2: W4-glob-lr01 matches TrainConfig(lr=1e-4) to 0.0 at step 10, and matches M1-base step-0 logits to 0.0
    j_direct = make_job(CELL_MAP["W4-base-48k"], 300, 2, steps_override=10, name_override="icw4_direct_1e4")
    j_direct["train"]["lr"] = 1e-4
    m_dir, _, _, _ = train_w4(j_direct)
    m_glob, _, _, _ = train_w4(make_job(CELL_MAP["W4-glob-lr01"], 300, 2, steps_override=10, name_override="icw4_glob_10"))
    d_glob_eq = max_w_diff(m_dir, m_glob)
    assert d_glob_eq == 0.0, f"IC-W4.2 failed: {d_glob_eq}"

    # Step-0 forward invariance for all Wave-4 cells
    m_b0, _, _, _ = train_w4(make_job(CELL_MAP["W4-base-48k"], 300, 2, steps_override=0, name_override="icw4_b0"))
    x2 = t_2l._probe["x"][:8]
    with torch.no_grad():
        ref_logits = m_b0(x2)
    fwd0_diffs: dict[str, float] = {}
    for cid in DISPLAY_ORDER:
        m_c, _, _, _ = train_w4(make_job(CELL_MAP[cid], 300, 2, steps_override=0, name_override=f"icw4_f0_{cid}"))
        with torch.no_grad():
            fd = float((m_c(x2) - ref_logits).abs().max())
        assert fd == 0.0, f"Step-0 forward diff failed for {cid}: {fd}"
        fwd0_diffs[cid] = fd

    # IC-W4.3: W4-l1-lr4 parameter scope check (exact 8 tensors in blocks.1.{attn,mlp}.*)
    l1_names = [n for n, _ in m_b0.named_parameters() if _matches_scope(n, "l1_all")]
    assert len(l1_names) == 8, f"IC-W4.3 expected 8 tensors, got {l1_names}"
    assert all(n.startswith("blocks.1.attn.") or n.startswith("blocks.1.mlp.") for n in l1_names)

    # IC-W4.4: Window prefix bit-exactness on seed 300
    m_base_300, _, _, _ = train_w4(make_job(CELL_MAP["W4-base-48k"], 300, 2, steps_override=300, name_override="icw4_b300"))
    m_w3e_300, _, _, _ = w3.train_w3(w3.make_job(w3.CELL_MAP["W3-early-lr01"], 300, 2, steps_override=300, name_override="icw4_w3e300"))
    m_0_300, _, _, _ = train_w4(make_job(CELL_MAP["W4-win-0-300"], 300, 2, steps_override=300, name_override="icw4_0_300"))
    m_3_600_at300, _, _, _ = train_w4(make_job(CELL_MAP["W4-win-300-600"], 300, 2, steps_override=300, name_override="icw4_3_6_300"))
    d_0_300_vs_w3e = max_w_diff(m_0_300, m_w3e_300)
    d_3_600_vs_base = max_w_diff(m_3_600_at300, m_base_300)
    assert d_0_300_vs_w3e == 0.0, f"IC-W4.4a failed: {d_0_300_vs_w3e}"
    assert d_3_600_vs_base == 0.0, f"IC-W4.4b failed: {d_3_600_vs_base}"

    m_base_310, _, _, _ = train_w4(make_job(CELL_MAP["W4-base-48k"], 300, 2, steps_override=310, name_override="icw4_b310"))
    m_w3e_310, _, _, _ = w3.train_w3(w3.make_job(w3.CELL_MAP["W3-early-lr01"], 300, 2, steps_override=310, name_override="icw4_w3e310"))
    m_0_310, _, _, _ = train_w4(make_job(CELL_MAP["W4-win-0-300"], 300, 2, steps_override=310, name_override="icw4_0_310"))
    m_3_600_at310, _, _, _ = train_w4(make_job(CELL_MAP["W4-win-300-600"], 300, 2, steps_override=310, name_override="icw4_3_6_310"))
    d_0_310_div = max_w_diff(m_0_310, m_w3e_310)
    d_3_600_div = max_w_diff(m_3_600_at310, m_base_310)
    assert d_0_310_div > 1e-4 and d_3_600_div > 1e-4, f"IC-W4.4 divergence check failed: {d_0_310_div}, {d_3_600_div}"

    m_base_600, _, _, _ = train_w4(make_job(CELL_MAP["W4-base-48k"], 300, 2, steps_override=600, name_override="icw4_b600"))
    m_6_1000_at600, _, _, _ = train_w4(make_job(CELL_MAP["W4-win-600-1000"], 300, 2, steps_override=600, name_override="icw4_6_10_600"))
    d_6_1000_vs_base = max_w_diff(m_6_1000_at600, m_base_600)
    assert d_6_1000_vs_base == 0.0, f"IC-W4.4c failed: {d_6_1000_vs_base}"

    m_base_610, _, _, _ = train_w4(make_job(CELL_MAP["W4-base-48k"], 300, 2, steps_override=610, name_override="icw4_b610"))
    m_6_1000_at610, _, _, _ = train_w4(make_job(CELL_MAP["W4-win-600-1000"], 300, 2, steps_override=610, name_override="icw4_6_10_610"))
    d_6_1000_div = max_w_diff(m_6_1000_at610, m_base_610)
    assert d_6_1000_div > 1e-4, f"IC-W4.4d divergence failed: {d_6_1000_div}"

    return {
        "IC_W4_1_base_id_10step": d_base_id,
        "IC_W4_2_glob_lr01_eq_10step": d_glob_eq,
        "IC_W4_2_fwd0_diffs": fwd0_diffs,
        "IC_W4_3_l1_scope_tensors": l1_names,
        "IC_W4_4_win_0_300_vs_w3early_at300": d_0_300_vs_w3e,
        "IC_W4_4_win_0_300_div_at310": round(d_0_310_div, 6),
        "IC_W4_4_win_300_600_vs_base_at300": d_3_600_vs_base,
        "IC_W4_4_win_300_600_div_at310": round(d_3_600_div, 6),
        "IC_W4_4_win_600_1000_vs_base_at600": d_6_1000_vs_base,
        "IC_W4_4_win_600_1000_div_at610": round(d_6_1000_div, 6),
    }


def run_one(args: tuple[dict[str, Any], str, bool]) -> str:
    job, cache_dir, force = args
    import torch

    cpath = Path(cache_dir) / f"{job['name']}.npz"
    if cpath.exists() and not force:
        return f"cached {job['name']}"

    t0 = time.monotonic()
    model, _, at, stats = train_w4(job)
    wall_s = time.monotonic() - t0
    arrays: dict[str, Any] = {f"param/{k}": v.detach().cpu().numpy() for k, v in model.state_dict().items()}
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


def _roc_auc(rows: list[dict[str, Any]], key: str = "r1_step600") -> float | None:
    pos = [r[key] for r in rows if r["is_bt"] and r.get(key) is not None]
    neg = [r[key] for r in rows if (not r["is_bt"]) and r.get(key) is not None]
    if not pos or not neg:
        return None
    wins = sum(1.0 if x < y else (0.5 if x == y else 0.0) for x in pos for y in neg)
    return wins / (len(pos) * len(neg))


def _extract_step_metrics(npz_path: Path) -> dict[str, Any]:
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
                    "source_l1": _val("stat_source_l1", hs),
                    "max_src_upper_head": _val("stat_max_src_upper_head", hs),
                    "r1": _val("stat_r1", hs),
                }
        return {
            "r1_step300": _val("stat_r1", 300),
            "r1_step600": _val("stat_r1", 600),
            "r1_step900": _val("stat_r1", 900),
            "r1_step1000": _val("stat_r1", 1000),
            "r1_step6000": _val("stat_r1", 6000),
            "band_l0_step600": _val("stat_band_l0", 600),
            "m0_ratio_step600": m0_ratio_600,
            "horizon": horizon,
        }


def _check_prefixes(cache_dir: Path) -> dict[str, Any]:
    """IC-W4.5: verify bit-exact prefix matches against cached M1-base and W3-early-lr01 npz files."""
    p2_dir = REPO / "work" / "relay_confirm_phase2"
    w3_dir = REPO / "work" / "relay_lit_controls_wave3"
    checks: dict[str, Any] = {}

    specs = [
        ("base_48k_vs_m1base_at12000", "W4-base-48k", p2_dir, "M1-base", 12_000),
        ("win_0_300_vs_w3early_at300", "W4-win-0-300", w3_dir, "W3-early-lr01", 300),
        ("win_300_600_vs_m1base_at300", "W4-win-300-600", p2_dir, "M1-base", 300),
        ("win_600_1000_vs_m1base_at600", "W4-win-600-1000", p2_dir, "M1-base", 600),
    ]
    for label, w4_cid, ref_dir, ref_cid, step_t in specs:
        max_loss_diff = 0.0
        max_r1_diff = 0.0
        checked = 0
        for h, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                p_new = cache_dir / f"{w4_cid}_h{h}_s{s}.npz"
                p_ref = ref_dir / f"{ref_cid}_h{h}_s{s}.npz"
                if not p_new.exists() or not p_ref.exists():
                    continue
                d_new = np.load(p_new, allow_pickle=True)
                d_ref = np.load(p_ref, allow_pickle=True)
                i_new = int(np.where(d_new["lc_step"].astype(np.int64) == step_t)[0][0])
                i_ref = int(np.where(d_ref["lc_step"].astype(np.int64) == step_t)[0][0])
                max_loss_diff = max(max_loss_diff, float(abs(d_new["stat_loss_rep"][i_new] - d_ref["stat_loss_rep"][i_ref])))
                max_r1_diff = max(max_r1_diff, float(abs(d_new["stat_r1"][i_new] - d_ref["stat_r1"][i_ref])))
                checked += 1
        checks[label] = {
            "checked": checked,
            "step": step_t,
            "max_loss_diff": max_loss_diff,
            "max_r1_diff": max_r1_diff,
        }
    return checks


def analyze_and_save(cache_dir: Path, ic: dict[str, Any], prefix_checks: dict[str, Any],
                     wall_total: float, out_json: Path, out_r1_table: Path, workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for cid in DISPLAY_ORDER:
        for h, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                p = cache_dir / f"{cid}_h{h}_s{s}.npz"
                if not p.exists():
                    raise FileNotFoundError(f"Missing {p}")
                paths.append(str(p))

    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(lc._classify_lc_worker, paths))

    runs: list[dict[str, Any]] = []
    for p_str, rec in zip(paths, records):
        extra = _extract_step_metrics(Path(p_str))
        rec_full = {**rec, **extra, "steps": CELL_MAP[rec["cell_id"]].steps}
        runs.append(rec_full)

    p2_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_phase2_results.json").read_text())
    w1_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_results.json").read_text())
    w3_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave3_results.json").read_text())

    def _ref_map(res_dict: dict[str, Any], cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in res_dict["runs"] if r["cell_id"] == cid}

    ref_m1 = _ref_map(p2_res, "M1-base")
    ref_lr01 = _ref_map(w1_res, "LC2-l0out-lr01")
    ref_early = _ref_map(w3_res, "W3-early-lr01")
    ref_late = _ref_map(w3_res, "W3-late-lr01")

    by_cell: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for r in runs:
        by_cell[r["cell_id"]].append(r)

    cells_summary: dict[str, Any] = {}
    r1_table_rows: list[dict[str, Any]] = []

    for cid in DISPLAY_ORDER:
        cr = sorted(by_cell[cid], key=lambda x: (x["n_head"], x["seed"]))
        keys = [(int(r["n_head"]), int(r["seed"])) for r in cr]
        bt_flags = [bool(r["is_bt"]) for r in cr]
        cats = Counter(r["cat"] for r in cr)
        r1_600s = [r["r1_step600"] for r in cr if r.get("r1_step600") is not None]

        cell_rows = []
        for r, is_bt in zip(cr, bt_flags):
            pred = bool(r["r1_step600"] < 1.20) if r.get("r1_step600") is not None else None
            row = {
                "name": r["name"],
                "cell_id": cid,
                "n_head": int(r["n_head"]),
                "seed": int(r["seed"]),
                "steps": int(r["steps"]),
                "is_bt": is_bt,
                "cat": r["cat"],
                "loss_rep": float(r["loss_rep"]),
                "deep_decoy_over_clean": float(r["deep_decoy_over_clean"]),
                "r1_step300": r["r1_step300"],
                "r1_step600": r["r1_step600"],
                "r1_step900": r["r1_step900"],
                "r1_step1000": r["r1_step1000"],
                "r1_step6000": r.get("r1_step6000"),
                "band_l0_step600": r["band_l0_step600"],
                "m0_ratio_step600": r["m0_ratio_step600"],
                "pred_r1_lt_1_20": pred,
                "correct_r1_rule": (pred == is_bt) if pred is not None else None,
            }
            cell_rows.append(row)
            r1_table_rows.append(row)

        n_bt = sum(bt_flags)
        maj_acc = max(n_bt, len(bt_flags) - n_bt)
        rule_acc = sum(1 for row in cell_rows if row["correct_r1_rule"])

        cells_summary[cid] = {
            "n": len(cr),
            "steps": CELL_MAP[cid].steps,
            "bt_all": n_bt,
            "bt_h2": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 2),
            "bt_h4": sum(f for r, f in zip(cr, bt_flags) if int(r["n_head"]) == 4),
            "cats": {k: cats.get(k, 0) for k in ("T_beh", "R", "U", "S", "M")},
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy_ratio": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_r1_step600": float(np.median(r1_600s)) if r1_600s else None,
            "r1_600_rule_correct": rule_acc,
            "majority_oracle_correct": maj_acc,
            "within_cell_auc_r1_600": _roc_auc(cell_rows, "r1_step600"),
            "vs_m1_base": _mcnemar_exact([ref_m1[k] for k in keys], bt_flags),
            "vs_lr01": _mcnemar_exact([ref_lr01[k] for k in keys], bt_flags),
            "note": CELL_MAP[cid].note,
        }

    # Key paired Wave-4 contrasts
    def _bt_map(cid: str) -> dict[tuple[int, int], bool]:
        return {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell[cid]}

    m_0 = _bt_map("W4-win-0-300")
    m_3 = _bt_map("W4-win-300-600")
    m_6 = _bt_map("W4-win-600-1000")
    m_l1 = _bt_map("W4-l1-lr4")
    m_g = _bt_map("W4-glob-lr01")
    keys24 = sorted(m_0.keys())

    contrasts = {
        "win_300_600_vs_win_0_300": _mcnemar_exact([m_0[k] for k in keys24], [m_3[k] for k in keys24]),
        "win_300_600_vs_win_600_1000": _mcnemar_exact([m_6[k] for k in keys24], [m_3[k] for k in keys24]),
        "win_300_600_vs_early_0_1000": _mcnemar_exact([ref_early[k] for k in keys24], [m_3[k] for k in keys24]),
        "win_600_1000_vs_late_1000_12000": _mcnemar_exact([ref_late[k] for k in keys24], [m_6[k] for k in keys24]),
        "l1_lr4_vs_lr01": _mcnemar_exact([ref_lr01[k] for k in keys24], [m_l1[k] for k in keys24]),
        "glob_lr01_vs_lr01": _mcnemar_exact([ref_lr01[k] for k in keys24], [m_g[k] for k in keys24]),
    }

    # Frozen r1@600 < 1.20 summary across partitions (reporting within-cell pair-weighted AUC + majority oracle!)
    def _partition_score(cids: list[str]) -> dict[str, Any]:
        sub = [r for r in r1_table_rows if r["cell_id"] in cids]
        acc = sum(1 for r in sub if r["correct_r1_rule"])
        maj = sum(cells_summary[c]["majority_oracle_correct"] for c in cids)
        mixed_cids = [c for c in cids if 0 < cells_summary[c]["bt_all"] < cells_summary[c]["n"]]
        wins, total_pairs = 0.0, 0
        for c in mixed_cids:
            cs = [r for r in sub if r["cell_id"] == c]
            pos = [r["r1_step600"] for r in cs if r["is_bt"] and r["r1_step600"] is not None]
            neg = [r["r1_step600"] for r in cs if (not r["is_bt"]) and r["r1_step600"] is not None]
            wins += sum(1.0 if x < y else (0.5 if x == y else 0.0) for x in pos for y in neg)
            total_pairs += len(pos) * len(neg)
        return {
            "cells": cids,
            "n": len(sub),
            "rule_correct": acc,
            "rule_acc": round(acc / len(sub), 4) if sub else None,
            "majority_oracle_correct": maj,
            "majority_oracle_acc": round(maj / len(sub), 4) if sub else None,
            "pooled_auc": _roc_auc(sub, "r1_step600"),
            "mixed_cells": mixed_cids,
            "within_cell_pair_weighted_auc": round(wins / total_pairs, 4) if total_pairs else None,
        }

    r1_summary = {
        "matched_lr_novel_3cells": _partition_score(["W4-l1-lr4", "W4-win-0-300", "W4-win-300-600"]),
        "fixed_prefix_2cells": _partition_score(["W4-base-48k", "W4-win-600-1000"]),
        "global_lr_shifted_1cell": _partition_score(["W4-glob-lr01"]),
        "all_12k_5cells": _partition_score(["W4-glob-lr01", "W4-l1-lr4", "W4-win-0-300", "W4-win-300-600", "W4-win-600-1000"]),
    }

    payload = {
        "meta": {
            "spec": "docs/results/relay_lit_controls_wave4_spec.md",
            "host": platform.node(),
            "n_runs": len(runs),
            "wall_total_s": round(wall_total, 2),
        },
        "integrity_checks": ic,
        "prefix_checks": prefix_checks,
        "cells": cells_summary,
        "contrasts": contrasts,
        "frozen_r1_600_summary": r1_summary,
        "runs": runs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_r1_table.write_text(json.dumps(r1_table_rows, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=84)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "work" / "relay_lit_controls_wave4")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave4_results.json")
    ap.add_argument("--out-r1-table", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave4_r1_600_table.json")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ic = verify_ic_wave4()
    print("IC-W4.1..4 PASSED:", json.dumps(ic, indent=2), flush=True)
    if args.check_only:
        return

    all_jobs: list[dict[str, Any]] = []
    for sp in WAVE4_CELLS:
        for h, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                all_jobs.append(make_job(sp, s, h))

    if not args.analyze_only:
        print(f"Launching {len(all_jobs)} Wave-4 runs on {args.jobs} workers -> {args.cache_dir}", flush=True)
        work = [(j, str(args.cache_dir), args.force) for j in all_jobs]
        with Pool(processes=args.jobs) as pool:
            for idx, msg in enumerate(pool.imap_unordered(run_one, work), 1):
                if idx % 12 == 0 or idx == len(all_jobs):
                    print(f"  [{idx:3d}/{len(all_jobs)}] ({time.perf_counter() - t0:.1f}s) {msg}", flush=True)

    prefix_checks = _check_prefixes(args.cache_dir)
    payload = analyze_and_save(args.cache_dir, ic, prefix_checks, time.perf_counter() - t0,
                               args.out_json, args.out_r1_table, workers=min(32, args.jobs))
    print("\n=== Wave 4 Summary ===", flush=True)
    for cid in DISPLAY_ORDER:
        c = payload["cells"][cid]
        print(f"{cid:18s}: {c['bt_all']:2d}/24 (2h={c['bt_h2']:2d}, 4h={c['bt_h4']:2d}) cats={c['cats']} med_loss={c['med_loss_rep']:.3f} med_r1@600={c['med_r1_step600']:.3f} rule={c['r1_600_rule_correct']}/24 maj={c['majority_oracle_correct']}/24 auc={c['within_cell_auc_r1_600']}", flush=True)
    print("Prefix checks:", json.dumps(prefix_checks, indent=2), flush=True)
    print("Frozen r1@600 partitions:", json.dumps(payload["frozen_r1_600_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
