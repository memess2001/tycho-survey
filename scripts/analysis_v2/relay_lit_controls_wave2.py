"""Wave 2 of Relay Literature Controls (4 cells x 24 fresh seeds = 96 runs on s82).

Specification: ``docs/results/relay_lit_controls_wave2_spec.md``
Motivated by Claude's audit ``notes/relay_lit_controls_check_2026-12-07.md`` (§5, d454d2b):
  1. LC1-l0-init025:       ONLY L0 attn.proj & mlp.2 init x0.25 (12k steps)
  2. LC1-l0-init01:        ONLY L0 attn.proj & mlp.2 init x0.10 (12k steps)
  3. LC2-l0out-lr025:      ONLY L0 attn.proj & mlp.2 LR x0.25, fwd/init unchanged (12k steps)
  4. LC1-glob-init025-48k: ALL 2D weight init x0.25 extended to 48,000 steps

Jobs are scheduled longest-first (all 24 48k runs launch at t=0 alongside 60 12k runs on 84 cores)
so total wall time is ~65 min instead of ~100 min.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter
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
p2 = lc.p2
LCCell = lc.LCCell

WAVE2_CELLS: list[tuple[LCCell, int]] = [
    # Longest first for optimal 84-core scheduling!
    (LCCell("LC1-glob-init025-48k", "LC1-Zhang-48k", global_init_scale=0.25, note="Zhang global 2D init x0.25 extended to 48k"), 48_000),
    (LCCell("LC1-l0-init025", "LC1-YangInit", l0_out_init_scale=0.25, note="L0 attn.proj & mlp.2 init x0.25 only (fwd/LR unchanged)"), 12_000),
    (LCCell("LC1-l0-init01", "LC1-YangInit", l0_out_init_scale=0.10, note="L0 attn.proj & mlp.2 init x0.10 only (fwd/LR unchanged)"), 12_000),
    (LCCell("LC2-l0out-lr025", "LC2-YangLR", l0_out_lr_scale=0.25, note="L0 attn.proj & mlp.2 LR x0.25 only (fwd/init unchanged)"), 12_000),
]

DISPLAY_ORDER = ["LC1-l0-init025", "LC1-l0-init01", "LC2-l0out-lr025", "LC1-glob-init025-48k"]
CELL_META = {sp.cell_id: (sp, steps) for sp, steps in WAVE2_CELLS}


def verify_ic_wave2() -> dict[str, Any]:
    import torch

    # IC-W2.2: step-0 forward invariance for LC2-l0out-lr025 vs M1-base
    sp_id = LCCell("IC-id", "IC")
    m_b0, t_ref, _, _ = lc.train_lc(lc.make_job(sp_id, 300, 2, steps_override=0, name_override="icw2_b0"))
    sp_lr25, _ = CELL_META["LC2-l0out-lr025"]
    m_lr0, _, _, _ = lc.train_lc(lc.make_job(sp_lr25, 300, 2, steps_override=0, name_override="icw2_lr0"))
    x = t_ref._probe["x"][:8]
    with torch.no_grad():
        fwd0_diff = float((m_b0(x) - m_lr0(x)).abs().max())
    assert fwd0_diff == 0.0, f"IC-W2.2 failed: {fwd0_diff}"

    # IC-W2.3: Exact Yang TP-V partition at 0.25x: (l0_init x0.25 + l0_lr x0.25) == M1-both025!
    j_p2_b25 = p2.make_job(p2.CELL_MAP["M1-both025"], 300, 2, steps_override=10, name_override="icw2_p2_b25")
    m_p2_b25, _, _, _ = p2.train_p2(j_p2_b25)
    sp_y25 = LCCell("IC-y25", "IC", l0_out_init_scale=0.25, l0_out_lr_scale=0.25)
    m_lc_y25, _, _, _ = lc.train_lc(lc.make_job(sp_y25, 300, 2, steps_override=10, name_override="icw2_lc_y25"))
    with torch.no_grad():
        y25_logit_diff = float((m_p2_b25(x) - m_lc_y25(x)).abs().max())
        y25_w_diff = max(
            float((a - b).abs().max())
            for a, b in zip(m_p2_b25.state_dict().values(), m_lc_y25.state_dict().values())
        )
    assert y25_logit_diff < 1e-5, f"IC-W2.3 Yang 0.25x partition failed: {y25_logit_diff}"

    res = {
        "ic_w2_2_step0_fwd_diff": fwd0_diff,
        "ic_w2_3_yang025_logit_diff": y25_logit_diff,
        "ic_w2_3_yang025_weight_diff": y25_w_diff,
        "pass": True,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def analyze_wave2(work_dir: Path, out_json: Path, out_md: Path, workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for cid in DISPLAY_ORDER:
        for nh, seeds in ((2, lc.SEEDS_H2), (4, lc.SEEDS_H4)):
            for s in seeds:
                npz = work_dir / f"{cid}_h{nh}_s{s}.npz"
                if not npz.exists():
                    raise FileNotFoundError(f"Missing {npz}")
                paths.append(str(npz))

    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(lc._classify_lc_worker, paths))

    # Optional bit-exact 12k prefix check against Wave-1 LC1-glob-init025 if Wave-1 cache is present
    prefix_diffs: list[float] = []
    w1_dir = REPO / "work" / "relay_lit_controls"
    if w1_dir.exists():
        for nh, seeds in ((2, lc.SEEDS_H2), (4, lc.SEEDS_H4)):
            for s in seeds:
                p12 = w1_dir / f"LC1-glob-init025_h{nh}_s{s}.npz"
                p48 = work_dir / f"LC1-glob-init025-48k_h{nh}_s{s}.npz"
                if p12.exists() and p48.exists():
                    with np.load(p12) as f12, np.load(p48) as f48:
                        st48 = f48["lc_step"].astype(np.int64)
                        idx12 = int(np.where(st48 == 12_000)[0][0])
                        diff = abs(float(f12["lc_loss_rep"][-1]) - float(f48["lc_loss_rep"][idx12]))
                        prefix_diffs.append(diff)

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

    m1_base = p2_by_cell["M1-base"]
    m1_both05 = p2_by_cell["M1-both05"]

    summary_cells: dict[str, Any] = {}
    lines = [
        "# Relay Station — Literature Controls Wave 2 Summary (`96` Runs, Fresh Seeds `1048–1071`)",
        "",
        f"Bit-exact 12k prefix check (`LC1-glob-init025-48k` vs Wave-1 `12k`, `n={len(prefix_diffs)}` runs): "
        f"`max_diff = {max(prefix_diffs) if prefix_diffs else float('nan'):.2e}`",
        "",
        "| Cell ID | Steps | `B_T / 24` (`h2`, `h4`) | Cats (`T_beh/R/U/S/M`) | Med `loss_rep` | Med `decoy` | Med `R1@300` | vs `M1-base` (`p`) | vs `M1-both05` (`p`) | Note |",
        "|---|---:|---:|---|---:|---:|---:|---|---|---|",
    ]

    for cid in DISPLAY_ORDER:
        sp, steps = CELL_META[cid]
        rs = by_cell[cid]
        bt_all = sum(1 for r in rs if r["is_bt"])
        bt_h2 = sum(1 for r in rs if r["n_head"] == 2 and r["is_bt"])
        bt_h4 = sum(1 for r in rs if r["n_head"] == 4 and r["is_bt"])
        cats = Counter(r["cat"] for r in rs)
        cat_str = f"{cats.get('T_beh',0)}/{cats.get('R',0)}/{cats.get('U',0)}/{cats.get('S',0)}/{cats.get('M',0)}"
        med_loss = float(np.median([r["loss_rep"] for r in rs]))
        med_decoy = float(np.median([r["deep_decoy_over_clean"] for r in rs]))
        med_r1 = float(np.median([r["r1_aligned"] for r in rs]))
        vs_base = mcnemar_exact(rs, m1_base)
        vs_both = mcnemar_exact(rs, m1_both05)
        summary_cells[cid] = {
            "group": sp.group,
            "steps": steps,
            "note": sp.note,
            "n": len(rs),
            "bt_all": bt_all,
            "bt_h2": bt_h2,
            "bt_h4": bt_h4,
            "cats": dict(cats),
            "med_loss_rep": round(med_loss, 4),
            "med_decoy": round(med_decoy, 4),
            "med_r1_aligned": round(med_r1, 4),
            "vs_M1_base": vs_base,
            "vs_M1_both05": vs_both,
        }
        lines.append(
            f"| `{cid}` | {steps:,} | **{bt_all}/24** (`{bt_h2}`, `{bt_h4}`) | `{cat_str}` | {med_loss:.3f} | {med_decoy:.3f} | {med_r1:.3f} "
            f"| +{bt_all} (`p={vs_base['p_mcnemar']:.4g}`) | {bt_all-23:+d} (`p={vs_both['p_mcnemar']:.4g}`) | {sp.note} |"
        )

    out_data = {
        "n_runs": len(records),
        "n_cells": len(DISPLAY_ORDER),
        "prefix_12k_checked": len(prefix_diffs),
        "prefix_12k_max_diff": max(prefix_diffs) if prefix_diffs else None,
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
    ap.add_argument("--work-dir", type=Path, default=REPO / "work" / "relay_lit_controls_wave2")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave2_results.json")
    ap.add_argument("--out-md", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave2_summary.md")
    ap.add_argument("--workers", type=int, default=84)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.ic_only:
        verify_ic_wave2()
        return 0

    if args.analyze_only:
        analyze_wave2(args.work_dir, args.out_json, args.out_md)
        return 0

    ic_res = verify_ic_wave2()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "ic_w2_report.json").write_text(json.dumps(ic_res, indent=2) + "\n")

    jobs = []
    for sp, steps in WAVE2_CELLS:
        for nh, seeds in ((2, lc.SEEDS_H2), (4, lc.SEEDS_H4)):
            for s in seeds:
                jobs.append(lc.make_job(sp, s, nh, steps_override=steps))

    print(f"Launching {len(jobs)} Wave-2 runs (longest-first!) on {args.workers} workers into {args.work_dir}...", flush=True)
    t0 = time.monotonic()
    done = 0
    with Pool(processes=args.workers) as pool:
        for msg in pool.imap_unordered(lc.run_one, [(j, str(args.work_dir), args.overwrite) for j in jobs]):
            done += 1
            if done % 12 == 0 or done == len(jobs):
                print(f"[{done:2d}/{len(jobs)} | {(time.monotonic()-t0)/60:.1f}m] {msg}", flush=True)

    print(f"All {len(jobs)} Wave-2 runs finished in {(time.monotonic()-t0)/60:.2f} min. Running frozen B_T analyzer...", flush=True)
    analyze_wave2(args.work_dir, args.out_json, args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
