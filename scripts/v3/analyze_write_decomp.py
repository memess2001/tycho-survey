#!/usr/bin/env python3
"""Analyze all 314 checkpoints of Tycho v3 Stage-1 Sensor #2 (All-Layer 4-Way Write Decomposition).

Exports:
  - docs/results/v3_stage1_write_decomp/write_decomp_summary_314.csv  (314 rows, 1 per checkpoint)
  - docs/results/v3_stage1_write_decomp/write_decomp_scorecard.json   (IC summary + W1/W2/W3 stats)
"""
from __future__ import annotations

import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "docs" / "results" / "v3_stage1_write_decomp"
CKPT_DIR = OUT_DIR / "checkpoints"


def parse_step(rev: str) -> int:
    m = re.search(r"step(\d+)", rev)
    return int(m.group(1)) if m else -1


def parse_tok_b(model_id: str, rev: str) -> float:
    m = re.search(r"tokens(\d+)B", rev)
    if m:
        return float(m.group(1))
    s = parse_step(rev)
    return round(s * 2097152.0 / 1e9, 4) if "pythia" in model_id else float(s)


def find_w1_bump(vals: list[float]) -> dict[str, Any]:
    """Measure late-mid MLP s_tok resurgence: trough in [1..0.6*L) -> peak in (trough..L-1)."""
    L = len(vals)
    mid_hi = max(2, int(0.6 * L))
    tr_l = min(range(1, mid_hi), key=lambda l: vals[l])
    pk_lo = tr_l + 1
    pk_hi = L - 1
    pk_l = max(range(pk_lo, pk_hi), key=lambda l: vals[l]) if pk_lo < pk_hi else L - 1
    return {
        "L0": round(vals[0], 5),
        "trough_layer": tr_l,
        "trough_val": round(vals[tr_l], 5),
        "peak2_layer": pk_l,
        "peak2_rel_depth": round(pk_l / L, 3),
        "peak2_val": round(vals[pk_l], 5),
        "bump": round(vals[pk_l] - vals[tr_l], 5),
        "Lend": round(vals[-1], 5),
    }


def main() -> None:
    ckpts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ic_worst = {
        "total": 0,
        "all_pass": 0,
        "max_w1_abs": 0.0,
        "max_w1_rel": 0.0,
        "max_w2_plug": 0.0,
        "max_w2_unbiased": 0.0,
        "max_w2_orth": 0.0,
        "max_w3_pythia_mlp0": 0.0,
        "max_w4_det": 0.0,
        "max_w4_null_u": 0.0,
        "med_w5_core_alt_tok_diff": [],
        "med_w5_core_alt_ctx_diff": [],
    }

    rows: list[dict[str, Any]] = []
    for p in sorted(glob.glob(str(CKPT_DIR / "*" / "*.json"))):
        d = json.load(open(p))
        step = parse_step(d["revision"])
        tokB = parse_tok_b(d["model_id"], d["revision"])
        lbl = d["model_id"].split("/")[-1]
        d["_step"] = step
        d["_tokB"] = tokB
        ckpts[lbl].append(d)

        ic = d["ic"]
        ic_worst["total"] += 1
        if ic["all_pass"]:
            ic_worst["all_pass"] += 1
        ic_worst["max_w1_abs"] = max(ic_worst["max_w1_abs"], ic["IC_W1_residual_closure"]["max_abs_err"])
        ic_worst["max_w1_rel"] = max(ic_worst["max_w1_rel"], ic["IC_W1_residual_closure"]["max_rel_err"])
        ic_worst["max_w2_plug"] = max(ic_worst["max_w2_plug"], ic["IC_W2_max_plug_err"])
        ic_worst["max_w2_unbiased"] = max(ic_worst["max_w2_unbiased"], ic["IC_W2_max_unbiased_err"])
        ic_worst["max_w2_orth"] = max(ic_worst["max_w2_orth"], ic["IC_W2_max_orth_err"])
        ic_worst["max_w3_pythia_mlp0"] = max(ic_worst["max_w3_pythia_mlp0"], ic["IC_W3_pythia_mlp0_max_pos_ctx"])
        ic_worst["max_w4_det"] = max(ic_worst["max_w4_det"], ic["IC_W4_det_diff"])
        ic_worst["max_w4_null_u"] = max(ic_worst["max_w4_null_u"], ic["IC_W4_gaussian_null"]["max_abs_u"])
        ic_worst["med_w5_core_alt_tok_diff"].append(ic["IC_W5_core_vs_alt_trimmed_med_abs_diff"]["s_tok"])
        ic_worst["med_w5_core_alt_ctx_diff"].append(ic["IC_W5_core_vs_alt_trimmed_med_abs_diff"]["s_ctx"])

        L = d["n_layers"]
        anc = d["behavioral_anchor"]
        c_lyrs = d["suites"]["core_pref"]["layers"]
        a_lyrs = d["suites"]["alt_pref"]["layers"]
        r_lyrs = d["suites"]["rand_pref"]["layers"]
        p_lyrs = d["suites"]["rand_pure"]["layers"]

        # Depth means (trimmed & zdim, core_pref)
        def dmean(lyrs, blk, view, key):
            return round(float(np.mean([x[blk][view][key] for x in lyrs])), 5)

        w1_c_tr = find_w1_bump([x["mlp"]["trimmed"]["s_tok"] for x in c_lyrs])
        w1_c_zd = find_w1_bump([x["mlp"]["zdim"]["s_tok"] for x in c_lyrs])
        w1_a_zd = find_w1_bump([x["mlp"]["zdim"]["s_tok"] for x in a_lyrs])
        w1_r_zd = find_w1_bump([x["mlp"]["zdim"]["s_tok"] for x in r_lyrs])
        w1_p_zd = find_w1_bump([x["mlp"]["zdim"]["s_tok"] for x in p_lyrs])

        mid_cos_c = [c_lyrs[l]["coupling"]["trimmed"]["cos_all"] for l in range(1, L - 1)]
        mid_cos_a = [a_lyrs[l]["coupling"]["trimmed"]["cos_all"] for l in range(1, L - 1)]
        mid_cos_r = [r_lyrs[l]["coupling"]["trimmed"]["cos_all"] for l in range(1, L - 1)]

        rows.append({
            "model_id": d["model_id"],
            "model_label": lbl,
            "model_type": d["model_type"],
            "n_layers": L,
            "revision": d["revision"],
            "step": step,
            "tokens_B": tokB,
            "all_ic_pass": ic["all_pass"],
            "ic_w1_rel": ic["IC_W1_residual_closure"]["max_rel_err"],
            "ic_w2_u": ic["IC_W2_max_unbiased_err"],
            "ic_w3_mlp0": ic["IC_W3_pythia_mlp0_max_pos_ctx"],
            "ic_w5_tok_med": ic["IC_W5_core_vs_alt_trimmed_med_abs_diff"]["s_tok"],
            "ic_w5_ctx_med": ic["IC_W5_core_vs_alt_trimmed_med_abs_diff"]["s_ctx"],
            # Behavioral anchor
            "loss_k1": anc["loss_k1"],
            "loss_k8": anc["loss_k8"],
            "loss_k64": anc["loss_k64"],
            "gain_1_to_8": anc["gain_1_to_8"],
            "gain_8_to_64": anc["gain_8_to_64"],
            "gain_1_to_64": anc["gain_1_to_64"],
            # Trimmed depth means (core)
            "attn_tr_const": dmean(c_lyrs, "attn", "trimmed", "s_const"),
            "attn_tr_tok": dmean(c_lyrs, "attn", "trimmed", "s_tok"),
            "attn_tr_pos": dmean(c_lyrs, "attn", "trimmed", "s_pos"),
            "attn_tr_ctx": dmean(c_lyrs, "attn", "trimmed", "s_ctx"),
            "mlp_tr_const": dmean(c_lyrs, "mlp", "trimmed", "s_const"),
            "mlp_tr_tok": dmean(c_lyrs, "mlp", "trimmed", "s_tok"),
            "mlp_tr_pos": dmean(c_lyrs, "mlp", "trimmed", "s_pos"),
            "mlp_tr_ctx": dmean(c_lyrs, "mlp", "trimmed", "s_ctx"),
            # Raw depth means (core) for massive-activation contrast
            "attn_raw_const": dmean(c_lyrs, "attn", "raw", "s_const"),
            "mlp_raw_const": dmean(c_lyrs, "mlp", "raw", "s_const"),
            "max_top4_attn": round(max(x["attn"]["top4_energy_frac"] for x in c_lyrs), 4),
            "max_top4_mlp": round(max(x["mlp"]["top4_energy_frac"] for x in c_lyrs), 4),
            # Zdim depth means (core)
            "attn_zd_const": dmean(c_lyrs, "attn", "zdim", "s_const"),
            "attn_zd_ctx": dmean(c_lyrs, "attn", "zdim", "s_ctx"),
            "mlp_zd_const": dmean(c_lyrs, "mlp", "zdim", "s_const"),
            "mlp_zd_tok": dmean(c_lyrs, "mlp", "zdim", "s_tok"),
            "mlp_zd_ctx": dmean(c_lyrs, "mlp", "zdim", "s_ctx"),
            # L0_mlp & Lend_mlp (trimmed, core)
            "L0_mlp_tr_const": c_lyrs[0]["mlp"]["trimmed"]["s_const"],
            "L0_mlp_tr_tok": c_lyrs[0]["mlp"]["trimmed"]["s_tok"],
            "L0_mlp_tr_pos": c_lyrs[0]["mlp"]["trimmed"]["s_pos"],
            "L0_mlp_tr_ctx": c_lyrs[0]["mlp"]["trimmed"]["s_ctx"],
            "Lend_mlp_tr_const": c_lyrs[-1]["mlp"]["trimmed"]["s_const"],
            "Lend_mlp_tr_ctx": c_lyrs[-1]["mlp"]["trimmed"]["s_ctx"],
            # Candidate W1 (late-mid MLP s_tok resurgence)
            "w1_core_tr_bump": w1_c_tr["bump"],
            "w1_core_zd_bump": w1_c_zd["bump"],
            "w1_core_zd_pk_layer": w1_c_zd["peak2_layer"],
            "w1_core_zd_pk_val": w1_c_zd["peak2_val"],
            "w1_alt_zd_bump": w1_a_zd["bump"],
            "w1_randpref_zd_bump": w1_r_zd["bump"],
            "w1_randpure_zd_bump": w1_p_zd["bump"],
            # Candidate W2 (interior vs final-layer cos(Attn, MLP))
            "w2_core_mid_cos_med": round(float(np.median(mid_cos_c)), 5),
            "w2_core_mid_neg_frac": round(sum(1 for v in mid_cos_c if v < 0) / len(mid_cos_c), 4),
            "w2_core_Lend_cos": c_lyrs[-1]["coupling"]["trimmed"]["cos_all"],
            "w2_alt_mid_cos_med": round(float(np.median(mid_cos_a)), 5),
            "w2_alt_Lend_cos": a_lyrs[-1]["coupling"]["trimmed"]["cos_all"],
            "w2_rand_mid_cos_med": round(float(np.median(mid_cos_r)), 5),
            "w2_rand_Lend_cos": r_lyrs[-1]["coupling"]["trimmed"]["cos_all"],
        })

    for lbl in ckpts:
        ckpts[lbl].sort(key=lambda x: x["_step"])

    rows.sort(key=lambda r: (r["model_label"], r["step"]))
    csv_path = OUT_DIR / "write_decomp_summary_314.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {csv_path}")

    ic_summary = {
        "all_pass": f"{ic_worst['all_pass']}/{ic_worst['total']}",
        "max_IC_W1_abs_err": ic_worst["max_w1_abs"],
        "max_IC_W1_rel_err": ic_worst["max_w1_rel"],
        "max_IC_W2_plug_err": ic_worst["max_w2_plug"],
        "max_IC_W2_unbiased_err": ic_worst["max_w2_unbiased"],
        "max_IC_W2_orth_err": ic_worst["max_w2_orth"],
        "max_IC_W3_pythia_mlp0_pos_ctx": ic_worst["max_w3_pythia_mlp0"],
        "max_IC_W4_det_diff": ic_worst["max_w4_det"],
        "max_IC_W4_gaussian_null_max_abs_u": ic_worst["max_w4_null_u"],
        "IC_W5_core_vs_alt_med_s_tok_diff_across_314": round(float(np.median(ic_worst["med_w5_core_alt_tok_diff"])), 5),
        "IC_W5_core_vs_alt_med_s_ctx_diff_across_314": round(float(np.median(ic_worst["med_w5_core_alt_ctx_diff"])), 5),
    }

    # Summarize W1 & W2 across all 15 models at final checkpoint + emergence timing
    w1_table = {}
    w2_table = {}
    for lbl in sorted(ckpts.keys()):
        d = ckpts[lbl][-1]
        L = d["n_layers"]
        w1_entry = {}
        for view in ("raw", "trimmed", "zdim"):
            w1_entry[view] = {
                s: find_w1_bump([x["mlp"][view]["s_tok"] for x in d["suites"][s]["layers"]])
                for s in ("core_pref", "alt_pref", "rand_pref", "rand_pure")
            }
        # Track emergence step where core_pref zdim bump first crosses +0.05 (at final peak/trough layers)
        tr_l = w1_entry["zdim"]["core_pref"]["trough_layer"]
        pk_l = w1_entry["zdim"]["core_pref"]["peak2_layer"]
        onset_step, onset_tokB = None, None
        for ck in ckpts[lbl]:
            ly = ck["suites"]["core_pref"]["layers"]
            b = ly[pk_l]["mlp"]["zdim"]["s_tok"] - ly[tr_l]["mlp"]["zdim"]["s_tok"]
            if b >= 0.05:
                onset_step, onset_tokB = ck["_step"], ck["_tokB"]
                break
        w1_entry["onset_bump_ge005_step"] = onset_step
        w1_entry["onset_bump_ge005_tokB"] = onset_tokB
        w1_table[lbl] = w1_entry

        # W2: final interior & Lend across all 4 suites + flip step (where mid median first < -0.02)
        flip_step, flip_tokB, flip_gain = None, None, None
        for ck in ckpts[lbl]:
            ly = ck["suites"]["core_pref"]["layers"]
            med = float(np.median([ly[l]["coupling"]["trimmed"]["cos_all"] for l in range(1, L - 1)]))
            if med <= -0.02 and ck["_step"] > 0:
                flip_step, flip_tokB = ck["_step"], ck["_tokB"]
                flip_gain = ck["behavioral_anchor"]["gain_1_to_64"]
                break
        w2_entry = {"flip_neg_step": flip_step, "flip_neg_tokB": flip_tokB, "flip_gain_1_to_64": flip_gain}
        for s in ("core_pref", "alt_pref", "rand_pref", "rand_pure"):
            ly = d["suites"][s]["layers"]
            mid = [ly[l]["coupling"]["trimmed"]["cos_all"] for l in range(1, L - 1)]
            w2_entry[s] = {
                "mid_med": round(float(np.median(mid)), 4),
                "mid_neg_count": f"{sum(1 for v in mid if v < 0)}/{len(mid)}",
                "Lend_cos": round(ly[-1]["coupling"]["trimmed"]["cos_all"], 4),
                "Lend_cos_const": round(ly[-1]["coupling"]["trimmed"]["cos_const"], 4),
                "Lend_cos_ctx": round(ly[-1]["coupling"]["trimmed"]["cos_ctx"], 4),
            }
        w2_table[lbl] = w2_entry

    scorecard = {
        "spec_version": "v3_sensor2_write_decomp_v0.1",
        "ic_summary": ic_summary,
        "candidate_W1_late_mid_mlp_stok_resurgence": w1_table,
        "candidate_W2_interior_neg_Lend_pos_attn_mlp_flip": w2_table,
    }
    sc_path = OUT_DIR / "write_decomp_scorecard.json"
    with open(sc_path, "w") as f:
        json.dump(scorecard, f, indent=2)
    print(f"Wrote {sc_path}")

    print("\n=== IC SUMMARY ===")
    print(json.dumps(ic_summary, indent=2))

    print("\n=== CANDIDATE W1 SUMMARY (ALL 15 MODELS, zdim, final ckpt + onset >= +0.05) ===")
    for lbl in sorted(w1_table.keys()):
        e = w1_table[lbl]
        zc = e["zdim"]["core_pref"]; za = e["zdim"]["alt_pref"]
        zr = e["zdim"]["rand_pref"]; zp = e["zdim"]["rand_pure"]
        rc = e["raw"]["core_pref"]; tc = e["trimmed"]["core_pref"]
        print(
            f"  {lbl:18s} | core_zd: L{zc['trough_layer']}({zc['trough_val']:.2f})->L{zc['peak2_layer']}({100*zc['peak2_rel_depth']:2.0f}%)={zc['peak2_val']:.2f} "
            f"[bump: raw={rc['bump']:+.2f}, trim={tc['bump']:+.2f}, zdim={zc['bump']:+.2f}] | "
            f"alt={za['bump']:+.2f} rpre={zr['bump']:+.2f} rpur={zp['bump']:+.2f} | "
            f"onset(+0.05)={e['onset_bump_ge005_step']}({e['onset_bump_ge005_tokB']}B)"
        )

    print("\n=== CANDIDATE W2 SUMMARY (ALL 15 MODELS, trimmed) ===")
    for lbl in sorted(w2_table.keys()):
        e = w2_table[lbl]
        c = e["core_pref"]; a = e["alt_pref"]; r = e["rand_pref"]; p = e["rand_pure"]
        print(
            f"  {lbl:18s} | flip<=-0.02 @ step={str(e['flip_neg_step']):>6s}({str(e['flip_neg_tokB']):>5s}B, gain64={e['flip_gain_1_to_64']}) | "
            f"mid: c={c['mid_med']:+.2f}({c['mid_neg_count']}) a={a['mid_med']:+.2f} r={r['mid_med']:+.2f} | "
            f"Lend: c={c['Lend_cos']:+.2f} a={a['Lend_cos']:+.2f} r={r['Lend_cos']:+.2f} p={p['Lend_cos']:+.2f}"
        )


if __name__ == "__main__":
    main()
