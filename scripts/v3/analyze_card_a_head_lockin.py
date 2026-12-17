#!/usr/bin/env python3
"""Analyze and plot Tycho Survey v3 Card A: Attention-Head Role Lock-In & Hand-Off.

Reads the 314 per-checkpoint JSONs produced by `scripts/v3/scan_card_a_head_lockin.py`
(and optionally merges Sensor #1 `H_per_head` from `docs/results/v3_stage1_handle/checkpoints/`).

Outputs under `docs/results/v3_card_a/`:
  - `card_a_summary_314.csv`      (per-checkpoint flat metrics across L0, L1, Lmid, Ldeep)
  - `card_a_transitions.csv`      (adjacent-step & to-final Hungarian matching + swap audit)
  - `card_a_model_scorecard.json` (per-model summary, lock-in steps, verified swaps, null controls)
  - `fig_v3_card_a_lockin.png`    (4-panel summary comparing L0 vs deep layers & non-positional nulls)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
HANDLE_DIR = ROOT / "docs" / "results" / "v3_stage1_handle" / "checkpoints"
LN2 = math.log(2.0)


def parse_step_and_tokens(model_id: str, rev: str) -> tuple[int, float]:
    ms = re.search(r"step(\d+)", rev)
    mt = re.search(r"tokens(\d+)B", rev)
    step = int(ms.group(1)) if ms else -1
    if mt:
        tok_b = float(mt.group(1))
    elif "pythia" in model_id.lower():
        tok_b = round(step * 2097152 / 1e9, 4) if step >= 0 else -1.0
    else:
        tok_b = -1.0
    return step, tok_b


def jsd_matrix_bits(P: np.ndarray, Q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Pairwise Jensen-Shannon divergence in bits (in [0, 1]) between rows of P (H, K) and Q (H, K)."""
    P = np.clip(P.astype(np.float64), 0.0, None)
    Q = np.clip(Q.astype(np.float64), 0.0, None)
    P = P / np.maximum(P.sum(axis=-1, keepdims=True), eps)
    Q = Q / np.maximum(Q.sum(axis=-1, keepdims=True), eps)
    # Broadcast (H, 1, K) vs (1, H, K)
    M = 0.5 * (P[:, None, :] + Q[None, :, :])
    kl_pm = np.sum(np.where(P[:, None, :] > eps, P[:, None, :] * np.log(np.maximum(P[:, None, :], eps) / np.maximum(M, eps)), 0.0), axis=-1)
    kl_qm = np.sum(np.where(Q[None, :, :] > eps, Q[None, :, :] * np.log(np.maximum(Q[None, :, :], eps) / np.maximum(M, eps)), 0.0), axis=-1)
    return np.clip(0.5 * (kl_pm + kl_qm) / LN2, 0.0, 1.0)


def renorm_nonbos(P: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Drop bin 0 (BOS) and renormalize; if a head puts ~100% mass on BOS, fall back to uniform."""
    sub = np.clip(P[..., 1:].astype(np.float64), 0.0, None)
    s = sub.sum(axis=-1, keepdims=True)
    unif = np.full_like(sub, 1.0 / sub.shape[-1])
    return np.where(s > eps, sub / np.maximum(s, eps), unif)


def hungarian_match_stats(
    P1_core: np.ndarray,
    P2_core: np.ndarray,
    P1_alt: np.ndarray | None = None,
    P2_alt: np.ndarray | None = None,
    gain_thresh: float = 0.02,
) -> dict[str, Any]:
    """Compute optimal 1-to-1 Hungarian head matching minimizing mean JSD (bits)."""
    H = P1_core.shape[0]
    D = jsd_matrix_bits(P1_core, P2_core)
    r_ind, c_ind = linear_sum_assignment(D)
    diag = np.diag(D)
    matched = D[r_ind, c_ind]
    frac_id = float(np.mean(c_ind == np.arange(H)))
    mean_self = float(diag.mean())
    mean_match = float(matched.mean())
    swap_gain = mean_self - mean_match

    # Individual heads with meaningful off-diagonal improvement (> gain_thresh bits)
    gains = diag - matched
    swapped_core = [int(h) for h in range(H) if c_ind[h] != h and gains[h] > gain_thresh]

    verified_swaps = []
    alt_frac_id = None
    if P1_alt is not None and P2_alt is not None:
        Da = jsd_matrix_bits(P1_alt, P2_alt)
        _, ca = linear_sum_assignment(Da)
        alt_frac_id = float(np.mean(ca == np.arange(H)))
        for h in swapped_core:
            tgt = int(c_ind[h])
            alt_gain = float(Da[h, h] - Da[h, tgt])
            if ca[h] == tgt and alt_gain > gain_thresh:
                verified_swaps.append({
                    "head": h,
                    "matched_to": tgt,
                    "core_self_jsd": round(float(D[h, h]), 4),
                    "core_match_jsd": round(float(D[h, tgt]), 4),
                    "core_gain": round(float(gains[h]), 4),
                    "alt_gain": round(alt_gain, 4),
                })

    return {
        "frac_id": round(frac_id, 5),
        "alt_frac_id": None if alt_frac_id is None else round(alt_frac_id, 5),
        "mean_self_jsd": round(mean_self, 5),
        "mean_match_jsd": round(mean_match, 5),
        "swap_gain": round(swap_gain, 5),
        "max_head_gain": round(float(gains.max()), 5),
        "n_swapped_core_gt002": len(swapped_core),
        "n_verified_swaps": len(verified_swaps),
        "verified_swaps": verified_swaps,
        "perm": [int(x) for x in c_ind],
    }


def safe_spearman(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if np.std(aa) < 1e-12 or np.std(bb) < 1e-12:
        return 0.0
    val = float(spearmanr(aa, bb).statistic)
    return 0.0 if math.isnan(val) else val


def load_handle_H() -> dict[tuple[str, str], list[float]]:
    out = {}
    if not HANDLE_DIR.exists():
        return out
    for p in HANDLE_DIR.glob("*/*.json"):
        d = json.load(open(p))
        out[(d["model_id"], d["revision"])] = d["batches"]["D_core_bos"]["qk_and_attn"]["H_per_head"]
    return out


def family_group(model_id: str) -> str:
    if model_id == "EleutherAI/pythia-410m-seed3":
        return "pythia_reset"
    if "pythia" in model_id.lower():
        return "pythia"
    if "OLMo-1B" in model_id:
        return "olmo1"
    if "OLMo-2" in model_id:
        return "olmo2"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "work" / "v3_card_a" / "checkpoints")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "results" / "v3_card_a")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    handle_H = load_handle_H()
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    files = sorted(args.ckpt_dir.glob("*/*.json"))
    print(f"Loading {len(files)} Card A checkpoint JSONs from {args.ckpt_dir}...")
    for p in files:
        d = json.load(open(p))
        st, tb = parse_step_and_tokens(d["model_id"], d["revision"])
        d["_step"] = st
        d["_tokens_B"] = tb
        by_model[d["model_id"]].append(d)

    for m in by_model:
        by_model[m].sort(key=lambda r: r["_step"])

    # Audit IC & duplicate fingerprints
    ic_ok = 0
    dups = []
    for m, lst in sorted(by_model.items()):
        seen = {}
        for d in lst:
            if d["ic"]["all_pass"]:
                ic_ok += 1
            key = (d["batches"]["D_core_bos"]["loss_ce"], tuple(d["batches"]["D_core_bos"]["p_lag"][0][0][:6]))
            if key in seen:
                dups.append((m, d["revision"], seen[key]))
            seen[key] = d["revision"]
    print(f"IC ALL PASS: {ic_ok}/{len(files)} | Duplicate fingerprints: {len(dups)} {dups[:10]}")

    summary_rows = []
    trans_rows = []
    scorecard: dict[str, Any] = {
        "n_checkpoints": len(files),
        "ic_all_pass": ic_ok,
        "duplicates": dups,
        "models": {},
    }

    scalar_names = ("ent_norm", "ent_nonbos_norm", "content_mad", "copy_self", "ind_score", "out_write_rms")
    wnorm_names = ("w_qk_fro", "w_ov_fro", "w_o_fro")

    for m, lst in sorted(by_model.items()):
        L = lst[0]["n_layers"]
        H = lst[0]["n_heads"]
        l_mid = L // 2
        l_deep = int(round(0.75 * (L - 1)))
        key_layers = {"L0": 0, "L1": min(1, L - 1), "Lmid": l_mid, "Ldeep": l_deep}
        fin = lst[-1]

        # Sensor #1 t50(H) if available
        t50_step = None
        H_seq = [handle_H.get((m, d["revision"])) for d in lst]
        if all(x is not None for x in H_seq):
            tots = [sum(x) for x in H_seq]  # type: ignore[arg-type]
            mx = max(tots)
            t50_step = next(lst[i]["_step"] for i in range(len(lst)) if tots[i] >= 0.5 * mx)

        # Evaluate per-checkpoint to-final matching + scalar Spearman
        model_to_fin = []
        for idx, d in enumerate(lst):
            st, tb = d["_step"], d["_tokens_B"]
            row: dict[str, Any] = {
                "model_id": m,
                "family": family_group(m),
                "n_layers": L,
                "n_heads": H,
                "revision": d["revision"],
                "step": st,
                "tokens_B": tb,
                "loss_core": d["batches"]["D_core_bos"]["loss_ce"],
                "loss_alt": d["batches"]["D_alt_bos"]["loss_ce"],
            }
            for tag, l in key_layers.items():
                P1c = np.array(d["batches"]["D_core_bos"]["p_lag"][l])
                P2c = np.array(fin["batches"]["D_core_bos"]["p_lag"][l])
                P1a = np.array(d["batches"]["D_alt_bos"]["p_lag"][l])
                P2a = np.array(fin["batches"]["D_alt_bos"]["p_lag"][l])
                P1r = np.array(d["batches"]["D_rand_bos"]["p_lag"][l])
                P2r = np.array(fin["batches"]["D_rand_bos"]["p_lag"][l])

                ms_lag = hungarian_match_stats(P1c, P2c, P1a, P2a)
                ms_nb = hungarian_match_stats(renorm_nonbos(P1c), renorm_nonbos(P2c), renorm_nonbos(P1a), renorm_nonbos(P2a))
                ms_rnd = hungarian_match_stats(P1r, P2r)

                row[f"{tag}_lag_fid"] = ms_lag["frac_id"]
                row[f"{tag}_lag_jsd"] = ms_lag["mean_self_jsd"]
                row[f"{tag}_lag_sg"] = ms_lag["swap_gain"]
                row[f"{tag}_lag_vsw"] = ms_lag["n_verified_swaps"]
                row[f"{tag}_nb_fid"] = ms_nb["frac_id"]
                row[f"{tag}_nb_vsw"] = ms_nb["n_verified_swaps"]
                row[f"{tag}_nb_sg"] = ms_nb["swap_gain"]
                row[f"{tag}_rnd_fid"] = ms_rnd["frac_id"]
                row[f"{tag}_rnd_sg"] = ms_rnd["swap_gain"]

                # Position-agnostic content-category simplex (7-bin non-BOS)
                C1c = renorm_nonbos(np.array(d["batches"]["D_core_bos"]["p_cat"][l]))
                C2c = renorm_nonbos(np.array(fin["batches"]["D_core_bos"]["p_cat"][l]))
                C1a = renorm_nonbos(np.array(d["batches"]["D_alt_bos"]["p_cat"][l]))
                C2a = renorm_nonbos(np.array(fin["batches"]["D_alt_bos"]["p_cat"][l]))
                ms_cat = hungarian_match_stats(C1c, C2c, C1a, C2a, gain_thresh=0.01)
                row[f"{tag}_cat_fid"] = ms_cat["frac_id"]
                row[f"{tag}_cat_jsd"] = ms_cat["mean_self_jsd"]
                row[f"{tag}_cat_sg"] = ms_cat["swap_gain"]

                # Scalars Spearman vs final
                for sn in scalar_names:
                    row[f"{tag}_rho_{sn}"] = round(safe_spearman(
                        d["batches"]["D_core_bos"]["scalars"][sn][l],
                        fin["batches"]["D_core_bos"]["scalars"][sn][l],
                    ), 4)
                for wn in wnorm_names:
                    row[f"{tag}_rho_{wn}"] = round(safe_spearman(
                        d["weight_norms"][wn][l],
                        fin["weight_norms"][wn][l],
                    ), 4)
                # Also BOS mass & prev1 mass rank Spearman
                row[f"{tag}_rho_bos"] = round(safe_spearman(P1c[:, 0], P2c[:, 0]), 4)
                row[f"{tag}_rho_prev1"] = round(safe_spearman(P1c[:, 2], P2c[:, 2]), 4)

            if H_seq[idx] is not None and H_seq[-1] is not None:
                row["L0_rho_H"] = round(safe_spearman(H_seq[idx], H_seq[-1]), 4)  # type: ignore[arg-type]
            else:
                row["L0_rho_H"] = None

            summary_rows.append(row)
            model_to_fin.append(row)

        # Adjacent-step transitions (t -> t+1) across L0, L1, Lmid, Ldeep
        adj_l0_swaps = []
        adj_l0_max_sg_after_8k = 0.0
        adj_l0_max_sg_step = None
        adj_l0_total_vsw_after_8k = 0
        adj_l0_total_vsw_nb_after_8k = 0
        for i in range(len(lst) - 1):
            d1, d2 = lst[i], lst[i + 1]
            s1, s2 = d1["_step"], d2["_step"]
            tr: dict[str, Any] = {
                "model_id": m,
                "family": family_group(m),
                "step1": s1,
                "step2": s2,
                "tok1_B": d1["_tokens_B"],
                "tok2_B": d2["_tokens_B"],
                "d_loss": round(d2["batches"]["D_core_bos"]["loss_ce"] - d1["batches"]["D_core_bos"]["loss_ce"], 5),
            }
            for tag, l in key_layers.items():
                P1c = np.array(d1["batches"]["D_core_bos"]["p_lag"][l])
                P2c = np.array(d2["batches"]["D_core_bos"]["p_lag"][l])
                P1a = np.array(d1["batches"]["D_alt_bos"]["p_lag"][l])
                P2a = np.array(d2["batches"]["D_alt_bos"]["p_lag"][l])
                ms = hungarian_match_stats(P1c, P2c, P1a, P2a)
                ms_nb = hungarian_match_stats(renorm_nonbos(P1c), renorm_nonbos(P2c), renorm_nonbos(P1a), renorm_nonbos(P2a))
                tr[f"{tag}_lag_fid"] = ms["frac_id"]
                tr[f"{tag}_lag_sg"] = ms["swap_gain"]
                tr[f"{tag}_lag_jsd"] = ms["mean_self_jsd"]
                tr[f"{tag}_lag_vsw"] = ms["n_verified_swaps"]
                tr[f"{tag}_nb_vsw"] = ms_nb["n_verified_swaps"]
                tr[f"{tag}_nb_sg"] = ms_nb["swap_gain"]
                if tag == "L0" and s1 >= 8000:
                    adj_l0_total_vsw_after_8k += ms["n_verified_swaps"]
                    adj_l0_total_vsw_nb_after_8k += ms_nb["n_verified_swaps"]
                    if ms["swap_gain"] > adj_l0_max_sg_after_8k:
                        adj_l0_max_sg_after_8k = ms["swap_gain"]
                        adj_l0_max_sg_step = f"{s1}->{s2}"
                    if ms["n_verified_swaps"] > 0:
                        adj_l0_swaps.append({"from": s1, "to": s2, "swaps": ms["verified_swaps"]})
            trans_rows.append(tr)

        # Earliest step from which to-final has 0 verified swaps through the end (for each key layer)
        lock_steps = {}
        for tag in key_layers:
            lk = None
            for i in range(len(model_to_fin)):
                if all(model_to_fin[j][f"{tag}_lag_vsw"] == 0 for j in range(i, len(model_to_fin))):
                    lk = model_to_fin[i]["step"]
                    break
            lock_steps[f"{tag}_lock_step_vsw0"] = lk

        # All-layer depth profile at step closest to 8k (or 10k for OLMo-2) vs final
        ref_target = 10000 if "OLMo-2" in m else 8000
        ref_d = min(lst, key=lambda r: abs(r["_step"] - ref_target))
        depth_prof_8k = []
        for l in range(L):
            P1c = np.array(ref_d["batches"]["D_core_bos"]["p_lag"][l])
            P2c = np.array(fin["batches"]["D_core_bos"]["p_lag"][l])
            P1a = np.array(ref_d["batches"]["D_alt_bos"]["p_lag"][l])
            P2a = np.array(fin["batches"]["D_alt_bos"]["p_lag"][l])
            ms = hungarian_match_stats(P1c, P2c, P1a, P2a)
            depth_prof_8k.append({
                "layer": l,
                "rel": round(l / (L - 1), 4),
                "fid": ms["frac_id"],
                "sg": ms["swap_gain"],
                "jsd": ms["mean_self_jsd"],
                "vsw": ms["n_verified_swaps"],
            })

        # Also snapshot at ref_d (8k/10k) and at ~50% tokens (64k for Pythia, 300k/500k for OLMo)
        row_8k = next(r for r in model_to_fin if r["step"] == ref_d["_step"])
        scorecard["models"][m] = {
            "family": family_group(m),
            "n_layers": L,
            "n_heads": H,
            "n_ckpts": len(lst),
            "t50_H_step": t50_step,
            "ref_8k_step": ref_d["_step"],
            "lock_steps": lock_steps,
            "adj_L0_vsw_sum_ge8k": adj_l0_total_vsw_after_8k,
            "adj_L0_nb_vsw_sum_ge8k": adj_l0_total_vsw_nb_after_8k,
            "adj_L0_max_sg_ge8k": round(adj_l0_max_sg_after_8k, 5),
            "adj_L0_max_sg_pair_ge8k": adj_l0_max_sg_step,
            "adj_L0_verified_swap_events_ge8k": adj_l0_swaps[:15],
            "at_ref_8k": row_8k,
            "depth_profile_8k_to_final": depth_prof_8k,
        }

    # Write CSVs & JSON
    csv_sum = args.out_dir / "card_a_summary_314.csv"
    with open(csv_sum, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    csv_tr = args.out_dir / "card_a_transitions.csv"
    with open(csv_tr, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trans_rows[0].keys()))
        w.writeheader()
        w.writerows(trans_rows)
    sc_path = args.out_dir / "card_a_model_scorecard.json"
    with open(sc_path, "w") as f:
        json.dump(scorecard, f, indent=2)
    print(f"Wrote {csv_sum}, {csv_tr}, {sc_path}")

    # Console table
    print("\n=== CARD A SCORECARD (L0 vs Lmid vs Ldeep, ref=8k/10k -> final, and adj swaps >= 8k) ===")
    print(f"{'Model':30s} {'H':>2s} {'t50':>7s} | {'Lock(L0/L1/Lm/Ld)':>24s} | {'@8k L0 fid/vsw/sg':>18s} | {'@8k Lm fid/vsw':>14s} | {'@8k Ld fid/vsw':>14s} | {'adj>=8k L0 vsw(nb) maxSG':>24s}")
    for m, info in sorted(scorecard["models"].items()):
        lk = info["lock_steps"]
        lk_s = f"{lk['L0_lock_step_vsw0']}/{lk['L1_lock_step_vsw0']}/{lk['Lmid_lock_step_vsw0']}/{lk['Ldeep_lock_step_vsw0']}"
        r8 = info["at_ref_8k"]
        print(
            f"{m:30s} {info['n_heads']:2d} {str(info['t50_H_step']):>7s} | {lk_s:>24s} | "
            f"{r8['L0_lag_fid']:.2f} / {r8['L0_lag_vsw']:2d} / {r8['L0_lag_sg']:.4f} | "
            f"{r8['Lmid_lag_fid']:.2f} / {r8['Lmid_lag_vsw']:2d}      | "
            f"{r8['Ldeep_lag_fid']:.2f} / {r8['Ldeep_lag_vsw']:2d}      | "
            f"{info['adj_L0_vsw_sum_ge8k']:2d} ({info['adj_L0_nb_vsw_sum_ge8k']:2d}) {info['adj_L0_max_sg_ge8k']:.4f} {info['adj_L0_max_sg_pair_ge8k']}"
        )

    # Also print Pythia-intact median vs OLMo-1B vs OLMo-2-1B non-positional scalar Spearman at 8k
    print("\n=== NULL CONTROL: L0 Spearman rho(8k/10k, final) — Positional vs Non-Positional ===")
    cols = ["L0_rho_H", "L0_rho_bos", "L0_rho_prev1", "L0_rho_ent_norm", "L0_rho_content_mad", "L0_rho_ind_score", "L0_rho_out_write_rms", "L0_rho_w_qk_fro", "L0_rho_w_ov_fro"]
    py_intact = [info["at_ref_8k"] for m, info in scorecard["models"].items() if info["family"] == "pythia"]
    print(f"{'Metric':22s} | {'Pythia12 med (IQR)':>22s} | {'Pythia-1B':>9s} | {'OLMo-1B':>9s} | {'OLMo-2-1B':>9s}")
    for c in cols:
        vs = [r[c] for r in py_intact if r[c] is not None]
        med = np.median(vs)
        q25, q75 = np.percentile(vs, [25, 75])
        p1 = scorecard["models"]["EleutherAI/pythia-1b"]["at_ref_8k"][c]
        o1 = scorecard["models"]["allenai/OLMo-1B-0724-hf"]["at_ref_8k"][c]
        o2 = scorecard["models"]["allenai/OLMo-2-0425-1B"]["at_ref_8k"][c]
        print(f"{c:22s} | {med:+.3f} [{q25:+.2f}, {q75:+.2f}]   | {p1:+9.3f} | {o1:+9.3f} | {o2:+9.3f}")

    # --- 4-Panel Publication Figure ---
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=180)
    plt.subplots_adjust(left=0.065, right=0.975, top=0.925, bottom=0.075, wspace=0.23, hspace=0.31)
    fig.suptitle("Tycho Survey v3 — Card A: Layer-0 Head Role Lock-In vs Deep-Layer & Non-Positional Nulls", fontsize=12.5, fontweight="bold", y=0.97)

    # Panel A: L0 vs Lmid/Ldeep frac_id(t -> final) vs tokens_B for flagship 1B + Pythia-160M/410M
    ax = axes[0, 0]
    plot_specs = [
        ("EleutherAI/pythia-1b", "#08519c", "-", 2.2, "Pythia-1B L0"),
        ("EleutherAI/pythia-410m", "#3182bd", "-", 1.9, "Pythia-410M L0"),
        ("EleutherAI/pythia-160m", "#6baed6", "-", 1.7, "Pythia-160M L0"),
        ("allenai/OLMo-1B-0724-hf", "#e6550d", "-", 2.3, "OLMo-1B L0"),
        ("allenai/OLMo-2-0425-1B", "#a50f15", "-", 2.3, "OLMo-2-1B L0"),
    ]
    for m_id, col, ls, lw, lbl in plot_specs:
        rs = [r for r in summary_rows if r["model_id"] == m_id and r["tokens_B"] >= 0.5]
        ax.plot([r["tokens_B"] for r in rs], [r["L0_lag_vsw"] for r in rs], color=col, ls=ls, lw=lw, marker="o", ms=3.5, label=lbl)
    ax.axvline(8000 * 2097152 / 1e9, color="#444444", ls="--", lw=0.9, alpha=0.7, label="Pythia 8k (~16.8B tok)")
    ax.set_xscale("log")
    ax.set_title("A. L0 Verified Role Swaps vs Final (core & alt JSD gain > 0.02b)")
    ax.set_xlabel("Training tokens (Billions, log scale)")
    ax.set_ylabel("# verified off-diagonal head swaps (t → final)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Layer-by-layer depth profile of frac_id(8k/10k -> final) across all 12 intact Pythia vs OLMo-1B vs OLMo-2-1B
    ax = axes[0, 1]
    for m_id, info in sorted(scorecard["models"].items()):
        dp = info["depth_profile_8k_to_final"]
        xs = [x["rel"] for x in dp]
        ys = [x["fid"] for x in dp]
        if info["family"] == "pythia":
            ax.plot(xs, ys, color="#6baed6", lw=1.0, alpha=0.45)
        elif info["family"] == "olmo1":
            ax.plot(xs, ys, color="#e6550d", lw=2.3, marker="o", ms=4, label="OLMo-1B (8k→3T)")
        elif info["family"] == "olmo2":
            ax.plot(xs, ys, color="#a50f15", lw=2.3, marker="s", ms=4, label="OLMo-2-1B (10k→4T)")
        elif info["family"] == "pythia_reset":
            ax.plot(xs, ys, color="#756bb1", lw=1.4, ls="--", alpha=0.8, label="Pythia-410M-s3 (reset)")
    # Pythia-12 mean on relative depth grid
    grid = np.linspace(0, 1, 13)
    interp_py = []
    for m_id, info in scorecard["models"].items():
        if info["family"] == "pythia":
            dp = info["depth_profile_8k_to_final"]
            interp_py.append(np.interp(grid, [x["rel"] for x in dp], [x["fid"] for x in dp]))
    ax.plot(grid, np.median(interp_py, axis=0), color="#08519c", lw=2.6, label="Pythia-12 intact median")
    ax.set_title("B. Depth Null Control: Hungarian Identity-Match (8k/10k → final)")
    ax.set_xlabel("Relative depth l / (L − 1)")
    ax.set_ylabel("Fraction of heads keeping identity π*(h) = h")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel C: Adjacent-step L0 swap_gain (positive control Pythia-410M-s3 reset vs Pythia-1B vs OLMo-1B vs OLMo-2-1B)
    ax = axes[1, 0]
    for m_id, col, lw, lbl in [
        ("EleutherAI/pythia-410m-seed3", "#756bb1", 2.2, "Pythia-410M-s3 (75k reset)"),
        ("EleutherAI/pythia-410m", "#3182bd", 1.8, "Pythia-410M (intact)"),
        ("EleutherAI/pythia-1b", "#08519c", 1.9, "Pythia-1B"),
        ("allenai/OLMo-1B-0724-hf", "#e6550d", 2.2, "OLMo-1B"),
        ("allenai/OLMo-2-0425-1B", "#a50f15", 2.0, "OLMo-2-1B"),
    ]:
        rs = [r for r in trans_rows if r["model_id"] == m_id and r["step1"] >= 2000]
        ax.plot([r["tok2_B"] for r in rs], [r["L0_lag_sg"] for r in rs], color=col, lw=lw, marker="o", ms=3.5, label=lbl)
    ax.set_xscale("log")
    ax.set_title("C. Adjacent-Step L0 Swap Gain (t → t+1, positive ctrl = reset)")
    ax.set_xlabel("Training tokens at t+1 (Billions, log scale)")
    ax.set_ylabel("Mean Hungarian swap gain ΔJSD (bits)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: Bar chart comparing L0 positional vs non-positional scalar Spearman rho(8k/10k, final)
    ax = axes[1, 1]
    short_labels = ["H\n(handle)", "BOS\nmass", "prev1\nmass", "ent\nnorm", "content\nMAD", "ind\nscore", "out\nRMS", "||W_QK||", "||W_OV||"]
    x = np.arange(len(cols))
    w = 0.25
    py_meds = [float(np.median([r[c] for r in py_intact if r[c] is not None])) for c in cols]
    o1_vals = [float(scorecard["models"]["allenai/OLMo-1B-0724-hf"]["at_ref_8k"][c]) for c in cols]
    o2_vals = [float(scorecard["models"]["allenai/OLMo-2-0425-1B"]["at_ref_8k"][c]) for c in cols]
    ax.bar(x - w, py_meds, width=w, color="#08519c", label="Pythia-12 intact med (8k)")
    ax.bar(x, o1_vals, width=w, color="#e6550d", label="OLMo-1B (8k)")
    ax.bar(x + w, o2_vals, width=w, color="#a50f15", label="OLMo-2-1B (10k)")
    ax.axhline(0.8, color="#222222", ls="--", lw=0.9, alpha=0.7)
    ax.axhline(0.0, color="#888888", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.0)
    ax.set_ylim(-0.4, 1.1)
    ax.set_title("D. Non-Positional Null: L0 Spearman ρ(8k/10k, final)")
    ax.set_ylabel("Rank correlation ρ with final checkpoint")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    png_path = args.out_dir / "fig_v3_card_a_lockin.png"
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
