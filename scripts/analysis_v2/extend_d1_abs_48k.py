"""Extend the 10 non-passing Phase 2 D1-abs-24k runs to 48,000 steps on CPU (s82).

Requested as an optional follow-up in notes/relay_confirm_phase2_check_2026-11-30.md (§7)
to distinguish "slow formation" from "trapped in relay" in 4-layer absolute-position models.

Uses the exact frozen ``train_p2``, ``run_one``, and ``classify_p2_npz`` functions from
``relay_confirm_phase2.py`` (constant LR schedule, so steps 0..24,000 are bit-for-bit
identical to Phase 2 on s82; verified automatically against the cached 24k npz files).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_p2_spec = importlib.util.spec_from_file_location(
    "relay_confirm_phase2", Path(__file__).with_name("relay_confirm_phase2.py")
)
p2 = importlib.util.module_from_spec(_p2_spec)
sys.modules["relay_confirm_phase2"] = p2
_p2_spec.loader.exec_module(p2)

# Exact 10 non-passing runs from Phase 2 D1-abs-24k (is_bt == False at 24,000 steps)
TARGET_RUNS = [
    (2, 1048),
    (2, 1049),
    (2, 1052),
    (2, 1054),
    (2, 1055),
    (2, 1057),
    (4, 1062),
    (4, 1066),
    (4, 1067),
    (4, 1069),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=REPO / "work" / "relay_confirm_phase2_d1_48k")
    ap.add_argument("--p2-cache", type=Path, default=REPO / "work" / "relay_confirm_phase2")
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "phase2_d1_48k_extension.json")
    ap.add_argument("--steps", type=int, default=48_000)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    sp = p2.CELL_MAP["D1-abs-24k"]

    tasks = []
    for nh, seed in TARGET_RUNS:
        job = p2.make_job(
            sp,
            seed,
            nh,
            steps_override=args.steps,
            name_override=f"D1-abs-48k_h{nh}_s{seed}",
        )
        tasks.append((job, str(args.work_dir), args.overwrite))

    t0 = time.monotonic()
    print(f"[D1-48k] Launching {len(tasks)} runs to {args.steps} steps with {args.jobs} workers...", flush=True)
    with Pool(processes=args.jobs) as pool:
        for msg in pool.imap_unordered(p2.run_one, tasks):
            print(f"  {msg}", flush=True)
    print(f"[D1-48k] Training finished in {(time.monotonic()-t0)/60.0:.1f} min. Classifying...", flush=True)

    # Load 24k Phase 2 summary for side-by-side comparison
    p2_res = json.loads((REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_phase2_results.json").read_text())
    p2_by_key = {(r["n_head"], r["seed"]): r for r in p2_res["runs"] if r["cell_id"] == "D1-abs-24k"}

    rows = []
    max_24k_diff = 0.0
    for nh, seed in TARGET_RUNS:
        npz48 = args.work_dir / f"D1-abs-48k_h{nh}_s{seed}.npz"
        cls48 = p2.classify_p2_npz(npz48)

        # Bit-exact check at step 24,000 vs Phase 2 cached npz
        with np.load(npz48, allow_pickle=False) as d48:
            st48 = d48["lc_step"].tolist()
            lo48 = d48["lc_loss_rep"].tolist()
        loss_at_24k_new = lo48[st48.index(24000)] if 24000 in st48 else None
        loss_at_36k_new = lo48[st48.index(36000)] if 36000 in st48 else None
        loss_at_48k_new = lo48[-1]
        first_lt03 = next((st for st, lo in zip(st48, lo48) if lo < 0.30), None)

        diff_24k = None
        npz24 = args.p2_cache / f"D1-abs-24k_h{nh}_s{seed}.npz"
        if npz24.exists() and loss_at_24k_new is not None:
            with np.load(npz24, allow_pickle=False) as d24:
                st24 = d24["lc_step"].tolist()
                lo24 = d24["lc_loss_rep"].tolist()
            diff_24k = abs(float(loss_at_24k_new) - float(lo24[st24.index(24000)]))
            max_24k_diff = max(max_24k_diff, diff_24k)

        r24 = p2_by_key[(nh, seed)]
        rec = {
            "n_head": nh,
            "seed": seed,
            "cat_24k": r24["cat"],
            "is_bt_24k": r24["is_bt"],
            "loss_24k_eval": round(float(r24["loss_rep"]), 4),
            "decoy_24k": round(float(r24["deep_decoy_over_clean"]), 4),
            "relay_delta_24k": r24["relay_delta"],
            "cat_48k": cls48["cat"],
            "is_bt_48k": cls48["is_bt"],
            "loss_48k_eval": round(float(cls48["loss_rep"]), 4),
            "decoy_48k": round(float(cls48["deep_decoy_over_clean"]), 4),
            "relay_delta_48k": cls48["relay_delta"],
            "probe_loss_24k": None if loss_at_24k_new is None else round(float(loss_at_24k_new), 4),
            "probe_loss_36k": None if loss_at_36k_new is None else round(float(loss_at_36k_new), 4),
            "probe_loss_48k": round(float(loss_at_48k_new), 4),
            "first_step_probe_lt03": first_lt03,
            "bit_exact_diff_24k": diff_24k,
            "wall_s": cls48["wall_s"],
        }
        rows.append(rec)
        print(
            f"  h={nh} s={seed} | 24k: {r24['cat']:5s} (loss={r24['loss_rep']:.3f}, dec={r24['deep_decoy_over_clean']:.3f}, d={r24['relay_delta']}) "
            f"-> 48k: {cls48['cat']:5s} (loss={cls48['loss_rep']:.3f}, dec={cls48['deep_decoy_over_clean']:.3f}, d={cls48['relay_delta']}, BT={cls48['is_bt']}) "
            f"| first<0.3={first_lt03} | diff24k={diff_24k}",
            flush=True,
        )

    n_new_bt = sum(1 for r in rows if r["is_bt_48k"])
    n_new_h2 = sum(1 for r in rows if r["n_head"] == 2 and r["is_bt_48k"])
    n_new_h4 = sum(1 for r in rows if r["n_head"] == 4 and r["is_bt_48k"])
    summary = {
        "target_steps": args.steps,
        "n_extended": len(rows),
        "newly_passing_bt": n_new_bt,
        "newly_passing_h2": n_new_h2,
        "newly_passing_h4": n_new_h4,
        "total_bt_out_of_24": 14 + n_new_bt,
        "total_bt_h2_out_of_12": 6 + n_new_h2,
        "total_bt_h4_out_of_12": 8 + n_new_h4,
        "max_bit_exact_diff_at_24k": max_24k_diff,
        "runs": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\n[D1-48k SUMMARY] Newly passing B_T: {n_new_bt}/10 (h2: +{n_new_h2}, h4: +{n_new_h4}) "
        f"-> Total D1-abs @48k: {14+n_new_bt}/24 (h2: {6+n_new_h2}/12, h4: {8+n_new_h4}/12) "
        f"| max_24k_diff={max_24k_diff:.2e}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
