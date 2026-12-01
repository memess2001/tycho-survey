"""Pre-registered Literature Follow-Up Controls for the Relay Station (8 cells x 24 fresh seeds = 192 runs).

Specification: ``docs/results/relay_lit_controls_spec.md``
Reuses the exact Phase 2 M1 setup (2L abs-pos + 4x MLP, d=64, AdamW lr=1e-3, wd=0.1, warmup=200, B=32, 12k steps),
exact fresh seeds 1048..1059 (h=2) & 1060..1071 (h=4), and exact frozen unified B_T evaluator.

Cache directory: ``work/relay_lit_controls/`` (strictly isolated from Phase 1 and Phase 2 caches).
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

rc = _load_mod("relay_confirm", "relay_confirm.py")
an = _load_mod("relay_confirm_analyze", "relay_confirm_analyze.py")
p2 = _load_mod("relay_confirm_phase2", "relay_confirm_phase2.py")

SEEDS_H2 = p2.SEEDS_P2_H2  # 1048..1059
SEEDS_H4 = p2.SEEDS_P2_H4  # 1060..1071
STAT_KEYS = p2.STAT_KEYS
LOSS_T_THRESH = p2.LOSS_T_THRESH
DECOY_T_THRESH = p2.DECOY_T_THRESH


@dataclass(frozen=True)
class LCCell:
    cell_id: str
    group: str
    global_init_scale: float | None = None      # scales ALL 2D weights (tok, pos, qkv, proj, mlp.0, mlp.2, head); LN stays 1.0
    l0_out_init_scale: float | None = None      # scales ONLY blocks.0.attn.proj.weight & blocks.0.mlp.2.weight
    l0_out_lr_scale: float | None = None        # scales AdamW step_lr on blocks.0.attn.proj.* & blocks.0.mlp.2.*
    l0_all_lr_scale: float | None = None        # scales AdamW step_lr on ALL blocks.0.attn.* & blocks.0.mlp.*
    attn_out_scale: dict[int, float] | None = None
    mlp_out_scale: dict[int, float] | None = None
    note: str = ""


LC_CELLS: list[LCCell] = [
    LCCell("LC1-glob-init05", "LC1-Zhang", global_init_scale=0.5, note="Zhang global 2D weight init x0.5 (LN=1)"),
    LCCell("LC1-glob-init025", "LC1-Zhang", global_init_scale=0.25, note="Zhang global 2D weight init x0.25 (LN=1)"),
    LCCell("LC1-glob-init01", "LC1-Zhang", global_init_scale=0.1, note="Zhang global 2D weight init x0.10 (LN=1)"),
    LCCell("LC1-l0-init05", "LC1-YangInit", l0_out_init_scale=0.5, note="L0 attn.proj & mlp.2 init x0.5 only (fwd/LR unchanged)"),
    LCCell("LC2-l0out-lr05", "LC2-YangLR", l0_out_lr_scale=0.5, note="L0 attn.proj & mlp.2 LR x0.5 only (fwd/init unchanged)"),
    LCCell("LC2-l0out-lr01", "LC2-Gibson", l0_out_lr_scale=0.1, note="L0 attn.proj & mlp.2 LR x0.1 only (fwd/init unchanged)"),
    LCCell("LC2-l0all-lr01", "LC2-Gibson", l0_all_lr_scale=0.1, note="ALL L0 attn+mlp LR x0.1 only (Gibson App X.2 analog)"),
    LCCell("LC3-l1-both05", "LC3-LayerSpec", attn_out_scale={1: 0.5}, mlp_out_scale={1: 0.5}, note="Layer-1 Attn+MLP output x0.5 only (L0 untouched)"),
]

CELL_MAP: dict[str, LCCell] = {c.cell_id: c for c in LC_CELLS}


def make_job(sp: LCCell, seed: int, n_head: int, *, steps_override: int | None = None, name_override: str | None = None) -> dict[str, Any]:
    steps = int(steps_override if steps_override is not None else 12_000)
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
        "global_init_scale": sp.global_init_scale,
        "l0_out_init_scale": sp.l0_out_init_scale,
        "l0_out_lr_scale": sp.l0_out_lr_scale,
        "l0_all_lr_scale": sp.l0_all_lr_scale,
        "attn_out_scale": dict(sp.attn_out_scale) if sp.attn_out_scale else None,
        "mlp_out_scale": dict(sp.mlp_out_scale) if sp.mlp_out_scale else None,
    }


def _param_lr_mult(name: str, job: dict[str, Any]) -> float:
    l0_all = job.get("l0_all_lr_scale")
    l0_out = job.get("l0_out_lr_scale")
    if l0_all is not None and (name.startswith("blocks.0.attn.") or name.startswith("blocks.0.mlp.")):
        return float(l0_all)
    if l0_out is not None and (name.startswith("blocks.0.attn.proj.") or name.startswith("blocks.0.mlp.2.")):
        return float(l0_out)
    return 1.0


def train_lc(job: dict[str, Any], *, return_pre_fold_logits: bool = False):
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

    # Init interventions (strictly before training loop)
    g_init = job.get("global_init_scale")
    if g_init is not None:
        g_f = float(g_init)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim >= 2:  # all 2D weight matrices; LayerNorm gains stay 1.0, biases are 0.0
                    p.mul_(g_f)

    l0_init = job.get("l0_out_init_scale")
    if l0_init is not None:
        l0_f = float(l0_init)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ("blocks.0.attn.proj.weight", "blocks.0.attn.proj.bias", "blocks.0.mlp.2.weight", "blocks.0.mlp.2.bias"):
                    p.mul_(l0_f)

    model.train()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]

    # Partition into LeanOptimizer buckets by lr_mult (1 bucket when all mult == 1.0 -> bit-exact with train_p2!)
    mult_to_idx: dict[float, list[int]] = {}
    for idx, (n, _) in enumerate(named_params):
        m = _param_lr_mult(n, job)
        mult_to_idx.setdefault(m, []).append(idx)
    opt_groups: list[tuple[float, list[int], LeanOptimizer]] = [
        (m, idxs, LeanOptimizer([params[i] for i in idxs], tc))
        for m, idxs in mult_to_idx.items()
    ]

    gen = torch_generator(job["seed"], "data")

    a_factors = {int(lyr): float(factor) for lyr, factor in (job.get("attn_out_scale") or {}).items()}
    for lyr in a_factors:
        a = model.blocks[lyr].attn
        inner = a.forward
        a.forward = (lambda x, mask, inner=inner, lyr=lyr: a_factors[lyr] * inner(x, mask))

    m_factors = {int(lyr): float(factor) for lyr, factor in (job.get("mlp_out_scale") or {}).items()}
    for lyr in m_factors:
        m = model.blocks[lyr].mlp
        inner_m = m.forward
        m.forward = (lambda x, inner_m=inner_m, lyr=lyr: m_factors[lyr] * inner_m(x))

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
        for mult, idxs, opt in opt_groups:
            opt.step([all_grads[i] for i in idxs], step_lr * mult)

    pre_fold = None
    if return_pre_fold_logits:
        model.eval()
        with torch.no_grad():
            pre_fold = model(task._probe["x"][:8]).detach().clone()

    for lyr, factor in a_factors.items():
        a = model.blocks[lyr].attn
        a.forward = type(a).forward.__get__(a)
        with torch.no_grad():
            a.proj.weight.mul_(factor)
            a.proj.bias.mul_(factor)
    for lyr, factor in m_factors.items():
        m = model.blocks[lyr].mlp
        m.forward = type(m).forward.__get__(m)
        with torch.no_grad():
            m[2].weight.mul_(factor)
            m[2].bias.mul_(factor)

    model.eval()
    if return_pre_fold_logits:
        return model, task, at, stats, pre_fold
    return model, task, at, stats


def verify_ic() -> dict[str, Any]:
    """Run IC-LC.1..4 strictly on exploratory seed=300 (never touches 1048..1071)."""
    import torch

    # IC-LC.1: Identity vs Phase 2 M1-base -> 0.0 max weight diff
    j_p2_base = p2.make_job(p2.CELL_MAP["M1-base"], 300, 2, steps_override=10, name_override="ic_p2_base")
    m_p2_base, task_ref, _, _ = p2.train_p2(j_p2_base)
    sp_id = LCCell("IC-id", "IC")
    m_lc_base, _, _, _ = train_lc(make_job(sp_id, 300, 2, steps_override=10, name_override="ic_lc_base"))
    max_id_diff = max(
        float((a - b).abs().max())
        for a, b in zip(m_p2_base.state_dict().values(), m_lc_base.state_dict().values())
    )
    assert max_id_diff == 0.0, f"IC-LC.1 failed: {max_id_diff}"

    # IC-LC.2: Exact Yang TP-V Lemma J.1 + AdamW partition: (l0_init x0.5 + l0_lr x0.5) == M1-both05!
    j_p2_b05 = p2.make_job(p2.CELL_MAP["M1-both05"], 300, 2, steps_override=10, name_override="ic_p2_b05")
    m_p2_b05, _, _, _ = p2.train_p2(j_p2_b05)
    sp_yang = LCCell("IC-yang", "IC", l0_out_init_scale=0.5, l0_out_lr_scale=0.5)
    m_lc_yang, _, _, _ = train_lc(make_job(sp_yang, 300, 2, steps_override=10, name_override="ic_lc_yang"))
    x = task_ref._probe["x"][:8]
    with torch.no_grad():
        yang_logit_diff = float((m_p2_b05(x) - m_lc_yang(x)).abs().max())
        yang_w_diff = max(
            float((a - b).abs().max())
            for a, b in zip(m_p2_b05.state_dict().values(), m_lc_yang.state_dict().values())
        )
    assert yang_logit_diff < 1e-5, f"IC-LC.2 Yang partition failed: logit_diff={yang_logit_diff}"

    # IC-LC.3: Forward invariance at step=0 for LC2-* vs M1-base
    m_base0, _, _, _ = train_lc(make_job(sp_id, 300, 2, steps_override=0, name_override="ic_b0"))
    m_lr0, _, _, _ = train_lc(make_job(CELL_MAP["LC2-l0all-lr01"], 300, 2, steps_override=0, name_override="ic_lr0"))
    with torch.no_grad():
        fwd0_diff = float((m_base0(x) - m_lr0(x)).abs().max())
    assert fwd0_diff == 0.0, f"IC-LC.3 step-0 forward invariance failed: {fwd0_diff}"

    # IC-LC.4: Exact fold of LC3-l1-both05
    m_l1, t_l1, _, _, pre_l1 = train_lc(make_job(CELL_MAP["LC3-l1-both05"], 300, 2, steps_override=6, name_override="ic_l1"), return_pre_fold_logits=True)
    with torch.no_grad():
        post_l1 = m_l1(t_l1._probe["x"][:8])
    m_l1_rel = t_l1.build_model()
    m_l1_rel.load_state_dict(m_l1.state_dict())
    m_l1_rel.eval()
    with torch.no_grad():
        rel_l1 = m_l1_rel(t_l1._probe["x"][:8])
    fold_err = float((pre_l1 - post_l1).abs().max())
    reload_err = float((post_l1 - rel_l1).abs().max())
    assert fold_err < 1e-5 and reload_err == 0.0

    # Verify parameter counts affected by LC1/LC2
    n_2d = sum(1 for _, p in m_base0.named_parameters() if p.ndim >= 2)
    n_l0_out = sum(1 for n, _ in m_base0.named_parameters() if n.startswith("blocks.0.attn.proj.") or n.startswith("blocks.0.mlp.2."))
    n_l0_all = sum(1 for n, _ in m_base0.named_parameters() if n.startswith("blocks.0.attn.") or n.startswith("blocks.0.mlp."))

    res = {
        "ic_lc1_base_max_weight_diff": max_id_diff,
        "ic_lc2_yang_logit_diff": yang_logit_diff,
        "ic_lc2_yang_weight_diff": yang_w_diff,
        "ic_lc3_step0_fwd_diff": fwd0_diff,
        "ic_lc4_l1_fold_diff": fold_err,
        "ic_lc4_l1_reload_diff": reload_err,
        "counts": {"n_2d_weights": n_2d, "n_l0_out_tensors": n_l0_out, "n_l0_all_tensors": n_l0_all},
        "pass": True,
    }
    print(json.dumps(res, indent=2))
    return res


def run_one(args: tuple[dict[str, Any], str, bool]) -> str:
    job, work_dir, overwrite = args
    import torch

    out = Path(work_dir) / f"{job['name']}.npz"
    if out.exists() and not overwrite:
        return f"cached {job['name']}"
    t0 = time.monotonic()
    model, _, at, stats = train_lc(job)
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


def _classify_lc_worker(p_str: str) -> dict[str, Any]:
    import math
    import torch
    from tycho.tasks.induction import Induction

    npz_path = Path(p_str)
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        state = {k[6:]: torch.as_tensor(f[k]) for k in f.files if k.startswith("param/")}
        steps = f["lc_step"].astype(np.int64)
        stats = {k: f[f"stat_{k}"].astype(np.float64) for k in STAT_KEYS if f"stat_{k}" in f.files}

    cfg = meta["cfg"]
    seed = int(meta["seed"])
    rep_min = int(cfg["rep_min"])
    nh = int(cfg["n_head"])
    n_layer = int(cfg["n_layer"])

    task = Induction(cfg, seed)
    model = task.build_model()
    model.load_state_dict(state)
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

    is_bt = bool(math.isfinite(loss_rep) and math.isfinite(decoy) and loss_rep < LOSS_T_THRESH and decoy >= DECOY_T_THRESH)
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
        "use_rope": False,
        "n_layer": n_layer,
        "d_model": int(cfg["d_model"]),
        "lr": lr,
        "seed": seed,
        "n_head": nh,
        "cat": cat,
        "is_bt": is_bt,
        "loss_rep": loss_rep,
        "deep_decoy_over_clean": decoy,
        "relay_delta": relay_delta,
        "best_head": best_head["head"],
        "best_src_att": round(best_src_att, 4),
        "r1_aligned": float(stats["r1"][r1_idx]),
        "rms_m0_aligned": float(stats["rms_m0"][r1_idx]),
        "rms_emb_step0": float(stats["rms_emb"][0]),
        "rms_y0_step0": float(stats["rms_y0"][0]),
        "rms_m0_step0": float(stats["rms_m0"][0]),
        "wall_s": meta.get("wall_s"),
    }


def analyze(work_dir: Path, out_json: Path, out_md: Path, workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for sp in LC_CELLS:
        for nh, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                npz = work_dir / f"{sp.cell_id}_h{nh}_s{s}.npz"
                if not npz.exists():
                    raise FileNotFoundError(f"Missing {npz}")
                paths.append(str(npz))
    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(_classify_lc_worker, paths))

    # Load Phase 2 M1 anchors for exact paired McNemar comparison
    p2_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_phase2_results.json").read_text())
    p2_by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in p2_res["runs"]:
        if r["cell_id"].startswith("M1-"):
            p2_by_cell.setdefault(r["cell_id"], []).append(r)

    by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cell.setdefault(r["cell_id"], []).append(r)

    def mcnemar_exact(a_rows: list[dict], b_rows: list[dict]) -> dict[str, Any]:
        ma = {(r["n_head"], r["seed"]): bool(r["is_bt"]) for r in a_rows}
        mb = {(r["n_head"], r["seed"]): bool(r["is_bt"]) for r in b_rows}
        keys = sorted(set(ma) & set(mb))
        b_only = sum(1 for k in keys if (not ma[k]) and mb[k])
        a_only = sum(1 for k in keys if ma[k] and (not mb[k]))
        n_disc = a_only + b_only
        if n_disc == 0:
            p_val = 1.0
        else:
            from math import comb
            k_min = min(a_only, b_only)
            p_val = min(1.0, 2.0 * sum(comb(n_disc, k) for k in range(k_min + 1)) / (2 ** n_disc))
        return {"a_bt": sum(ma[k] for k in keys), "b_bt": sum(mb[k] for k in keys), "a_only": a_only, "b_only": b_only, "p_mcnemar": round(p_val, 6)}

    summary_cells: dict[str, Any] = {}
    m1_base = p2_by_cell["M1-base"]
    m1_both05 = p2_by_cell["M1-both05"]

    lines = [
        "# Relay Station — Literature Follow-Up Controls Summary (`192` Runs, Fresh Seeds `1048–1071`)",
        "",
        "Reference Phase 2 `M1` anchors (exact same 24 seeds `1048–1071`, `h2` + `h4`):",
        "- `M1-base` (unscaled): **`0/24`** `B_T` (`24/24` Relay)",
        "- `M1-mlp05` (`MLP0 × 0.5`): **`0/24`** `B_T`",
        "- `M1-attn05` (`Attn0 × 0.5`): **`11/24`** `B_T`",
        "- `M1-both05` (`Attn0+MLP0 × 0.5`): **`23/24`** `B_T`",
        "- `M1-both025` (`Attn0+MLP0 × 0.25`): **`22/24`** `B_T`",
        "",
        "| Cell ID | Group | `B_T / 24` (`h2`, `h4`) | Cats (`T_beh/R/U/S/M`) | Med `loss_rep` | vs `M1-base` (`p`) | vs `M1-both05` (`p`) | Note |",
        "|---|---|---:|---|---:|---|---|---|",
    ]

    for sp in LC_CELLS:
        rs = by_cell[sp.cell_id]
        bt_all = sum(1 for r in rs if r["is_bt"])
        bt_h2 = sum(1 for r in rs if r["n_head"] == 2 and r["is_bt"])
        bt_h4 = sum(1 for r in rs if r["n_head"] == 4 and r["is_bt"])
        cats = Counter(r["cat"] for r in rs)
        cat_str = f"{cats.get('T_beh',0)}/{cats.get('R',0)}/{cats.get('U',0)}/{cats.get('S',0)}/{cats.get('M',0)}"
        med_loss = float(np.median([r["loss_rep"] for r in rs]))
        vs_base = mcnemar_exact(rs, m1_base)
        vs_both = mcnemar_exact(rs, m1_both05)
        summary_cells[sp.cell_id] = {
            "group": sp.group,
            "note": sp.note,
            "n": len(rs),
            "bt_all": bt_all,
            "bt_h2": bt_h2,
            "bt_h4": bt_h4,
            "cats": dict(cats),
            "med_loss_rep": round(med_loss, 4),
            "vs_M1_base": vs_base,
            "vs_M1_both05": vs_both,
        }
        lines.append(
            f"| `{sp.cell_id}` | {sp.group} | **{bt_all}/24** (`{bt_h2}`, `{bt_h4}`) | `{cat_str}` | {med_loss:.3f} "
            f"| +{bt_all} (`p={vs_base['p_mcnemar']:.4g}`) | {bt_all-23:+d} (`p={vs_both['p_mcnemar']:.4g}`) | {sp.note} |"
        )

    out_data = {
        "n_runs": len(records),
        "n_cells": len(LC_CELLS),
        "cells": summary_cells,
        "runs": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_data, indent=2) + "\n")
    out_md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {out_json} & {out_md}")
    return out_data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=REPO / "work" / "relay_lit_controls")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_results.json")
    ap.add_argument("--out-md", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_summary.md")
    ap.add_argument("--workers", type=int, default=80)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.ic_only:
        verify_ic()
        return 0

    if args.analyze_only:
        analyze(args.work_dir, args.out_json, args.out_md)
        return 0

    ic_res = verify_ic()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "ic_lc_report.json").write_text(json.dumps(ic_res, indent=2) + "\n")

    jobs = []
    for sp in LC_CELLS:
        for nh, seeds in ((2, SEEDS_H2), (4, SEEDS_H4)):
            for s in seeds:
                jobs.append(make_job(sp, s, nh))

    print(f"Launching {len(jobs)} literature-control runs on {args.workers} workers into {args.work_dir}...", flush=True)
    t0 = time.monotonic()
    done = 0
    with Pool(processes=args.workers) as pool:
        for msg in pool.imap_unordered(run_one, [(j, str(args.work_dir), args.overwrite) for j in jobs]):
            done += 1
            if done % 16 == 0 or done == len(jobs):
                print(f"[{done:3d}/{len(jobs)} | {(time.monotonic()-t0)/60:.1f}m] {msg}", flush=True)

    print(f"All {len(jobs)} runs finished in {(time.monotonic()-t0)/60:.2f} min. Running frozen B_T analyzer...", flush=True)
    analyze(args.work_dir, args.out_json, args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
