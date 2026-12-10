"""Self-registered Wave 7 Supplement S5: 4-Layer Direct-Path Blocking Replication on 48 Fresh Seeds (1072-1119).

Spec: docs/results/relay_lit_controls_wave7_s5_spec.md
Advisor pre-run predictions: notes/relay_wave7_followup_predictions_2026-12-10.md §S5 (8410d21)
Cache (isolated): work/relay_lit_controls_wave7_s5/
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
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, rel: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w7 = _load("relay_lit_controls_wave7", "scripts/analysis_v2/relay_lit_controls_wave7.py")
w6 = w7.w6
p2 = w7.p2

S5_CELLS: list[w7.W7Cell] = [
    w7.W7Cell("W7S-S5-4L-base", "S5", seed_block="fresh_48", n_layer=4, steps=24_000,
              note="4L abs-pos + MLP 24k baseline on 48 fresh seeds 1072-1119"),
    w7.W7Cell("W7S-S5-4L-blocked", "S5", seed_block="fresh_48", n_layer=4, steps=24_000,
              mode_early="blocked", mode_late="blocked", switch_step=24_000,
              note="4L abs-pos + MLP 24k L0 direct-path blocked on 48 fresh seeds 1072-1119"),
]
DISPLAY_ORDER = [c.cell_id for c in S5_CELLS]
CELL_MAP = {c.cell_id: c for c in S5_CELLS}


def verify_ic_s5() -> dict[str, Any]:
    """Run IC-S5.1..2 strictly on exploratory seed=300."""
    def max_w_diff(m1, m2) -> float:
        return max(float((a - b).abs().max()) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))

    # IC-S5.1: 4L base matches Phase-2 D1-abs-24k to 0.0 at step 10
    m_d1, _, _, _ = p2.train_p2(p2.make_job(p2.CELL_MAP["D1-abs-24k"], 300, 2, steps_override=10))
    m_s5b, _, _, st_b = w7.train_w7(w7.make_job(CELL_MAP["W7S-S5-4L-base"], 300, 2, steps_override=10), dense=False)
    d_base = max_w_diff(m_d1, m_s5b)
    assert d_base == 0.0, f"IC-S5.1 4L base mismatch vs D1-abs-24k: {d_base}"

    # IC-S5.2: 4L blocked matches W7-6-4L-blocked to 0.0 at step 10
    m_w76, _, _, _ = w7.train_w7(w7.make_job(w7.CELL_MAP["W7-6-4L-blocked"], 300, 2, steps_override=10), dense=False)
    m_s5k, _, _, st_k = w7.train_w7(w7.make_job(CELL_MAP["W7S-S5-4L-blocked"], 300, 2, steps_override=10), dense=False)
    d_blk = max_w_diff(m_w76, m_s5k)
    assert d_blk == 0.0, f"IC-S5.2 4L blocked mismatch vs W7-6-4L-blocked: {d_blk}"
    assert len(m_s5k.blocks) == 4 and math.isfinite(st_k[10]["loss_rep"])

    return {
        "IC_S5_1_4L_base_vs_D1_at10": d_base,
        "IC_S5_2_4L_blocked_vs_W76_at10": d_blk,
        "IC_S5_2_loss10_base": round(st_b[10]["loss_rep"], 4),
        "IC_S5_2_loss10_blocked": round(st_k[10]["loss_rep"], 4),
    }


def analyze_and_save(cache_dir: Path, ic: dict[str, Any], wall_total: float,
                     out_json: Path, out_r1_table: Path, out_curves_json: Path,
                     workers: int = 32) -> dict[str, Any]:
    paths: list[str] = []
    for cid in DISPLAY_ORDER:
        sp = CELL_MAP[cid]
        for h, s in w7._seed_pairs_for(sp.seed_block):
            p = cache_dir / f"{cid}_h{h}_s{s}.npz"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}")
            paths.append(str(p))

    with Pool(processes=min(workers, len(paths))) as pool:
        records = list(pool.map(w7._classify_w7_worker, paths))

    runs: list[dict[str, Any]] = []
    curves_by_cell: dict[str, list[dict[str, Any]]] = {cid: [] for cid in DISPLAY_ORDER}
    for p_str, rec in zip(paths, records):
        extra, curve = w7._extract_w7_metrics(Path(p_str))
        u_sub = None
        if rec["cat"] == "U":
            u_sub = "U_unstarted" if (not math.isfinite(rec["loss_rep"]) or rec["loss_rep"] > 3.9) else "U_solo"
        runs.append({**rec, **extra, "u_subtype": u_sub, "steps": 24_000})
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

    by_cell = {cid: sorted([r for r in runs if r["cell_id"] == cid], key=lambda x: (x["n_head"], x["seed"])) for cid in DISPLAY_ORDER}
    cells_summary: dict[str, Any] = {}
    r1_rows: list[dict[str, Any]] = []
    for cid in DISPLAY_ORDER:
        cr = by_cell[cid]
        bt_flags = [bool(r["is_bt"]) for r in cr]
        cats = Counter(r["cat"] for r in cr)
        t12 = [
            sum(r["loss_rep"] < lt and r["deep_decoy_over_clean"] >= dt for r in cr)
            for lt in (0.25, 0.30, 0.35, 0.50)
            for dt in (0.85, 0.90, 0.95)
        ]
        for r in cr:
            r1_rows.append({
                "name": r["name"], "cell_id": cid, "n_head": int(r["n_head"]), "seed": int(r["seed"]),
                "is_bt": bool(r["is_bt"]), "cat": r["cat"], "u_subtype": r["u_subtype"],
                "relay_delta": int(r["relay_delta"]), "loss_rep": float(r["loss_rep"]),
                "deep_decoy_over_clean": float(r["deep_decoy_over_clean"]),
                "r1_step600": r["r1_step600"], "band_l0_step600": r["band_l0_step600"],
                "band_l1_step600": r["band_l1_step600"],
            })
        cells_summary[cid] = {
            "n": len(cr),
            "bt_all": sum(bt_flags),
            "bt_h2": sum(r["is_bt"] for r in cr if int(r["n_head"]) == 2),
            "bt_h4": sum(r["is_bt"] for r in cr if int(r["n_head"]) == 4),
            "cats": {k: cats.get(k, 0) for k in ("T_beh", "R", "U", "S", "M")},
            "relays_h2": sum(r["cat"] == "R" for r in cr if int(r["n_head"]) == 2),
            "relays_h4": sum(r["cat"] == "R" for r in cr if int(r["n_head"]) == 4),
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy_ratio": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_r1_step600": float(np.median([r["r1_step600"] for r in cr if r.get("r1_step600") is not None])),
            "med_band_l0_step600": float(np.median([r["band_l0_step600"] for r in cr if r.get("band_l0_step600") is not None])),
            "thresh12_range": [min(t12), max(t12)],
        }

    # Primary fresh n=48 paired tests
    k48 = sorted((int(r["n_head"]), int(r["seed"])) for r in by_cell["W7S-S5-4L-base"])
    b_bt = {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell["W7S-S5-4L-base"]}
    k_bt = {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell["W7S-S5-4L-blocked"]}
    b_r = {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in by_cell["W7S-S5-4L-base"]}
    k_r = {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in by_cell["W7S-S5-4L-blocked"]}

    contrasts = {
        "S5_fresh48_4L_blocked_vs_base_bt": w6._mcnemar_exact([b_bt[k] for k in k48], [k_bt[k] for k in k48]),
        "S5_fresh48_4L_blocked_vs_base_relay": w6._mcnemar_exact([b_r[k] for k in k48], [k_r[k] for k in k48]),
    }

    # Secondary exploratory pooled n=72 (1048-1071 from P2/W7 + fresh 1072-1119)
    p2_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_phase2_results.json").read_text())
    w7_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_results.json").read_text())
    d1_bt = {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in p2_res["runs"] if r["cell_id"] == "D1-abs-24k"}
    d1_r = {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in p2_res["runs"] if r["cell_id"] == "D1-abs-24k"}
    w76_bt = {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in w7_res["runs"] if r["cell_id"] == "W7-6-4L-blocked"}
    w76_r = {(int(r["n_head"]), int(r["seed"])): (r["cat"] == "R") for r in w7_res["runs"] if r["cell_id"] == "W7-6-4L-blocked"}
    k24 = sorted(d1_bt.keys())
    pooled_contrasts = {
        "S5_pooled72_exploratory_bt": w6._mcnemar_exact(
            [d1_bt[k] for k in k24] + [b_bt[k] for k in k48],
            [w76_bt[k] for k in k24] + [k_bt[k] for k in k48],
        ),
        "S5_pooled72_exploratory_relay": w6._mcnemar_exact(
            [d1_r[k] for k in k24] + [b_r[k] for k in k48],
            [w76_r[k] for k in k24] + [k_r[k] for k in k48],
        ),
    }

    payload = {
        "meta": {
            "spec": "docs/results/relay_lit_controls_wave7_s5_spec.md",
            "host": platform.node(),
            "n_full_runs": len(runs),
            "wall_total_s": round(wall_total, 2),
        },
        "integrity_checks": ic,
        "cells": cells_summary,
        "contrasts_fresh48": contrasts,
        "contrasts_pooled72_exploratory": pooled_contrasts,
        "runs": runs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_r1_table.write_text(json.dumps(r1_rows, indent=2), encoding="utf-8")
    out_curves_json.write_text(json.dumps(curves_summary, indent=1), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=84)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "work" / "relay_lit_controls_wave7_s5")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_s5_results.json")
    ap.add_argument("--out-r1-table", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_s5_r1_600_table.json")
    ap.add_argument("--out-curves-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_s5_early_curves_summary.json")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ic = verify_ic_s5()
    print("IC-S5.1..2 PASSED:", json.dumps(ic, indent=2), flush=True)
    if args.check_only:
        return

    all_jobs = [w7.make_job(sp, s, h) for sp in S5_CELLS for h, s in w7._seed_pairs_for(sp.seed_block)]
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.analyze_only:
        print(f"Launching {len(all_jobs)} S5 4L 24k runs on {args.jobs} workers -> {args.cache_dir}", flush=True)
        work = [(j, str(args.cache_dir), args.force) for j in all_jobs]
        with Pool(processes=args.jobs) as pool:
            for idx, msg in enumerate(pool.imap_unordered(w7.run_one, work), 1):
                if idx % 12 == 0 or idx == len(all_jobs):
                    print(f"  [{idx:2d}/{len(all_jobs)}] ({time.perf_counter() - t0:.1f}s) {msg}", flush=True)

    payload = analyze_and_save(
        args.cache_dir, ic, time.perf_counter() - t0,
        args.out_json, args.out_r1_table, args.out_curves_json,
        workers=min(32, args.jobs),
    )
    print("\n=== S5 Summary (4L 24k, 48 Fresh Seeds) ===", flush=True)
    for cid in DISPLAY_ORDER:
        c = payload["cells"][cid]
        print(
            f"  {cid:20s}: BT={c['bt_all']:2d}/{c['n']} (2h={c['bt_h2']:2d}, 4h={c['bt_h4']:2d}) "
            f"cats={c['cats']} (R: 2h={c['relays_h2']}, 4h={c['relays_h4']}) med_loss={c['med_loss_rep']:.3f} t12={c['thresh12_range']}",
            flush=True,
        )
    print("Fresh n=48 contrasts:", json.dumps(payload["contrasts_fresh48"], indent=2), flush=True)
    print("Pooled n=72 (exploratory):", json.dumps(payload["contrasts_pooled72_exploratory"], indent=2), flush=True)


if __name__ == "__main__":
    main()
