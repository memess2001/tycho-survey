#!/usr/bin/env python3
"""Tycho Survey v3 — Card D Test 1B analysis, scorecard, and 4-panel figure.

Reads:
  - docs/results/v3_card_d/rms_only/rms__*.json  (4 blind Test 1A runs, commit f004e54)
  - docs/results/v3_card_d/ablate/abl__*.json    (9 Test 1B runs: 4 unseen + 5 Card C)
  - docs/results/v3_card_c/card_c_summary.csv    (cross-check zM0 & d_keepM0 on 5 existing)

Writes:
  - docs/results/v3_card_d/card_d_summary_9.csv
  - docs/results/v3_card_d/card_d_scorecard.json
  - docs/results/v3_card_d/fig_v3_card_d_l0_scale.png
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RMS_DIR = REPO / "docs/results/v3_card_d/rms_only"
ABL_DIR = REPO / "docs/results/v3_card_d/ablate"
CARD_C_CSV = REPO / "docs/results/v3_card_c/card_c_summary.csv"
OUT_DIR = REPO / "docs/results/v3_card_d"

MODEL_META: dict[str, dict[str, Any]] = {
    "ibm-granite/granite-3.1-2b-base": {
        "short": "Granite-3.1-2B",
        "split": "unseen",
        "stage": "base",
        "norm": "Pre-RMSNorm+μP",
        "tied": True,
        "bias_qkv": False,
        "params_b": 2.5,
    },
    "allenai/OLMo-2-1124-7B": {
        "short": "OLMo-2-7B",
        "split": "card_c",
        "stage": "base",
        "norm": "Post-RMSNorm+QK",
        "tied": False,
        "bias_qkv": False,
        "params_b": 7.3,
    },
    "allenai/OLMo-2-0425-1B": {
        "short": "OLMo-2-1B",
        "split": "card_c",
        "stage": "base",
        "norm": "Post-RMSNorm+QK",
        "tied": False,
        "bias_qkv": False,
        "params_b": 1.5,
    },
    "LGAI-EXAONE/EXAONE-4.0-1.2B": {
        "short": "EXAONE-4.0-1.2B*",
        "split": "unseen",
        "stage": "post-trained",
        "norm": "Post-RMSNorm+QK",
        "tied": True,
        "bias_qkv": False,
        "params_b": 1.3,
    },
    "allenai/OLMo-1B-0724-hf": {
        "short": "OLMo-1B",
        "split": "card_c",
        "stage": "base",
        "norm": "Pre-LN(np)",
        "tied": False,
        "bias_qkv": False,
        "params_b": 1.2,
    },
    "HuggingFaceTB/SmolLM2-1.7B": {
        "short": "SmolLM2-1.7B",
        "split": "unseen",
        "stage": "base",
        "norm": "Pre-RMSNorm",
        "tied": True,
        "bias_qkv": False,
        "params_b": 1.7,
    },
    "Qwen/Qwen2.5-1.5B": {
        "short": "Qwen2.5-1.5B",
        "split": "unseen",
        "stage": "base",
        "norm": "Pre-RMSNorm+bias",
        "tied": True,
        "bias_qkv": True,
        "params_b": 1.5,
    },
    "EleutherAI/pythia-1b": {
        "short": "Pythia-1B",
        "split": "card_c",
        "stage": "base",
        "norm": "Pre-LN(par)+bias",
        "tied": False,
        "bias_qkv": True,
        "params_b": 1.0,
    },
    "EleutherAI/pythia-2.8b": {
        "short": "Pythia-2.8B",
        "split": "card_c",
        "stage": "base",
        "norm": "Pre-LN(par)+bias",
        "tied": False,
        "bias_qkv": True,
        "params_b": 2.8,
    },
}


def avg_ranks(vals: list[float]) -> np.ndarray:
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=np.float64)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


_PERM_CACHE: dict[int, np.ndarray] = {}


def spearman_exact(x: list[float], y: list[float]) -> tuple[float, float]:
    """Return (Spearman rho, exact two-sided permutation p-value for n <= 9)."""
    rx = avg_ranks(x)
    ry = avg_ranks(y)
    cx = rx - rx.mean()
    cy = ry - ry.mean()
    den = math.sqrt(float((cx * cx).sum() * (cy * cy).sum()))
    if den < 1e-15:
        return 0.0, 1.0
    rho = float((cx * cy).sum() / den)
    n = len(x)
    if n not in _PERM_CACHE:
        _PERM_CACHE[n] = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    perms = _PERM_CACHE[n]
    # Note: for n=9 with no ties, exact null is independent of values; cy[perms] @ cx handles ties too
    dots = np.abs(cy[perms] @ cx)
    obs = abs(float((cx * cy).sum())) - 1e-12
    return rho, float(np.mean(dots >= obs))


def main() -> None:
    abl_files = sorted(ABL_DIR.glob("abl__*.json"))
    assert len(abl_files) == 9, f"Expected 9 ablation JSONs in {ABL_DIR}, found {len(abl_files)}"

    rms_map: dict[str, dict[str, Any]] = {}
    for f in sorted(RMS_DIR.glob("rms__*.json")):
        d = json.load(open(f))
        rms_map[d["model_id"]] = d

    card_c_map: dict[str, dict[str, str]] = {}
    if CARD_C_CSV.exists():
        with open(CARD_C_CSV, newline="") as f:
            for r in csv.DictReader(f):
                card_c_map[r["model_id"]] = r

    rows: list[dict[str, Any]] = []
    for f in abl_files:
        d = json.load(open(f))
        mid = d["model_id"]
        meta = MODEL_META[mid]
        lr = d["layer0_rms"]
        r0 = float(lr["rms0"])
        r1 = float(lr["rms1"])
        ratio = float(lr["rms1_over_rms0"])
        rd = float(lr["rms_dh0_over_rms0"])
        rda = float(lr["rms_da0_over_rms0"])
        rdm = float(lr["rms_dm0_over_rms0"])

        # Exact law of cosines from global RMS norms: h1 = h0 + dh0
        cos_h0_dh0 = (ratio * ratio - 1.0 - rd * rd) / max(2.0 * rd, 1e-12)
        cos_h0_h1 = (1.0 + ratio * ratio - rd * rd) / max(2.0 * ratio, 1e-12)
        cos_h0_h1_c = max(-1.0, min(1.0, cos_h0_h1))
        angle_deg = math.degrees(math.acos(cos_h0_h1_c))

        # Relative-to-h1 write ratios (RMS of delta / RMS of h1)
        rda_over_r1 = rda / max(ratio, 1e-12)
        rdm_over_r1 = rdm / max(ratio, 1e-12)

        ic_d0 = float(d["ic_d0_closure_rel_err"])
        ic_d1 = float(d["ic_d1_empty_ce_err"])
        tol0 = 1e-4 if d["dtype"] == "fp32" else 2e-2
        tol1 = 1e-3 if d["dtype"] == "fp32" else 5e-2
        assert ic_d0 < tol0, f"IC-D0 fail on {mid}: {ic_d0}"
        assert ic_d1 < tol1, f"IC-D1 fail on {mid}: {ic_d1}"

        # Reproducibility check vs Test 1A (s82 fp32)
        rms1a_diff = None
        if mid in rms_map:
            rms1a_diff = round(abs(ratio - float(rms_map[mid]["layer0_rms"]["rms1_over_rms0"])), 6)

        # Cross-check vs Card C
        cc_zm0_diff = None
        cc_dkm0_diff = None
        if mid in card_c_map:
            cc_zm0 = float(card_c_map[mid]["ablM0_dCE"])
            cc_dkm0 = float(card_c_map[mid]["keepM0_pr"]) - float(card_c_map[mid]["empty_pr"])
            cc_zm0_diff = round(d["zero_ablate_mlp0"]["delta_ce"] - cc_zm0, 5)
            cc_dkm0_diff = round(d["keep_only_mlp0"]["delta_pr"] - cc_dkm0, 5)

        zA0 = float(d["zero_ablate_attn0"]["delta_ce"])
        zM0 = float(d["zero_ablate_mlp0"]["delta_ce"])
        zB0 = float(d["zero_ablate_block0"]["delta_ce"])
        mA0 = float(d["mean_ablate_attn0"]["delta_ce"])
        mM0 = float(d["mean_ablate_mlp0"]["delta_ce"])
        mB0 = float(d["mean_ablate_block0"]["delta_ce"])
        zM1 = float(d["zero_ablate_mlp1"]["delta_ce"])

        rows.append({
            "model_id": mid,
            "short": meta["short"],
            "revision": d["revision"],
            "split": meta["split"],
            "stage": meta["stage"],
            "norm": meta["norm"],
            "is_post_norm": int(meta["norm"].startswith("Post")),
            "tied": int(meta["tied"]),
            "bias_qkv": int(meta["bias_qkv"]),
            "dtype": d["dtype"],
            "n_layers": d["n_layers"],
            "d_model": d["d_model"],
            "ic_d0": ic_d0,
            "ic_d1": ic_d1,
            "rms1a_ratio_diff": rms1a_diff,
            "cc_zm0_diff": cc_zm0_diff,
            "cc_dkm0_diff": cc_dkm0_diff,
            "rms0": r0,
            "rms1": r1,
            "rms1_over_rms0": ratio,
            "dh0_over_r0": rd,
            "da0_over_r0": rda,
            "dm0_over_r0": rdm,
            "max_sub_over_r0": max(rda, rdm),
            "da0_over_r1": round(rda_over_r1, 4),
            "dm0_over_r1": round(rdm_over_r1, 4),
            "cos_h0_dh0": round(cos_h0_dh0, 4),
            "angle_h0_h1_deg": round(angle_deg, 2),
            "full_ce": float(d["full"]["ce"]),
            "empty_ce": float(d["empty"]["ce"]),
            "full_pr": float(d["full"]["partial_r"]),
            "empty_pr": float(d["empty"]["partial_r"]),
            "zA0": zA0,
            "zM0": zM0,
            "max_z0": max(zA0, zM0),
            "zB0": zB0,
            "mA0": mA0,
            "mM0": mM0,
            "max_m0": max(mA0, mM0),
            "mB0": mB0,
            "zM1": zM1,
            "d_zA0_pr": float(d["zero_ablate_attn0"]["delta_pr"]),
            "d_zM0_pr": float(d["zero_ablate_mlp0"]["delta_pr"]),
            "d_zB0_pr": float(d["zero_ablate_block0"]["delta_pr"]),
            "d_keepM0_pr": float(d["keep_only_mlp0"]["delta_pr"]),
            "d_keepA0_pr": float(d["keep_only_attn0"]["delta_pr"]),
            "d_keepB0_pr": float(d["keep_only_block0"]["delta_pr"]),
        })

    rows.sort(key=lambda r: r["rms1_over_rms0"])

    # Write CSV
    csv_path = OUT_DIR / "card_d_summary_9.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Binary pre-registered rules on the 3 threshold-bearing unseen models
    by_id = {r["model_id"]: r for r in rows}
    binary_metrics = ["max_z0", "max_m0", "zM0", "mM0", "zB0", "mB0"]
    binary_checks: dict[str, Any] = {}
    for m in binary_metrics:
        qv = by_id["Qwen/Qwen2.5-1.5B"][m]
        ev = by_id["LGAI-EXAONE/EXAONE-4.0-1.2B"][m]
        gv = by_id["ibm-granite/granite-3.1-2b-base"][m]
        binary_checks[m] = {
            "qwen25_ge_2": {"val": round(qv, 4), "pass": bool(qv >= 2.0)},
            "exaone4_le_1": {"val": round(ev, 4), "pass": bool(ev <= 1.0)},
            "granite_le_1": {"val": round(gv, 4), "pass": bool(gv <= 1.0)},
            "granite_falsif_ge_2": {"val": round(gv, 4), "triggered": bool(gv >= 2.0)},
            "passed": int(qv >= 2.0) + int(ev <= 1.0) + int(gv <= 1.0),
            "total": 3,
        }

    # Exact Spearman correlations
    def corr_block(subset: list[dict[str, Any]], pred: str, targets: list[str]) -> dict[str, Any]:
        out = {}
        xv = [r[pred] for r in subset]
        for t in targets:
            yv = [r[t] for r in subset]
            rho, p = spearman_exact(xv, yv)
            out[t] = {"rho": round(rho, 4), "p_exact": round(p, 5)}
        return out

    base8 = [r for r in rows if r["stage"] == "base"]
    unseen4 = [r for r in rows if r["split"] == "unseen"]
    cardc5 = [r for r in rows if r["split"] == "card_c"]
    targets = ["max_z0", "max_m0", "zM0", "mM0", "zA0", "mA0", "zB0", "mB0", "d_keepM0_pr", "d_keepB0_pr", "d_zM0_pr"]

    scorecard = {
        "n_total": len(rows),
        "n_unseen": len(unseen4),
        "n_card_c": len(cardc5),
        "verdict": "FAIL — ARCHIVE CARD D (do not run Test 2 retraining or Test 3)",
        "ic_all_pass": True,
        "test1a_vs_1b_ratio_max_diff": max(r["rms1a_ratio_diff"] for r in unseen4),
        "binary_rules_unseen": binary_checks,
        "spearman_rms1_over_rms0": {
            "all_9": corr_block(rows, "rms1_over_rms0", targets),
            "base_only_8_excl_exaone": corr_block(base8, "rms1_over_rms0", targets),
            "unseen_4": corr_block(unseen4, "rms1_over_rms0", ["max_z0", "max_m0", "zM0", "mM0", "zA0", "mA0"]),
            "card_c_5": corr_block(cardc5, "rms1_over_rms0", ["max_z0", "max_m0", "zM0", "mM0", "zA0", "mA0"]),
        },
        "posthoc_predictors_all_9": {
            "dh0_over_r0": corr_block(rows, "dh0_over_r0", ["max_z0", "max_m0", "zB0", "mB0"]),
            "angle_h0_h1_deg": corr_block(rows, "angle_h0_h1_deg", ["max_z0", "max_m0", "zB0", "mB0"]),
            "dm0_over_r0": corr_block(rows, "dm0_over_r0", ["zM0", "mM0", "d_keepM0_pr"]),
            "da0_over_r0": corr_block(rows, "da0_over_r0", ["zA0", "mA0", "d_keepA0_pr"]),
            "dm0_over_r1": corr_block(rows, "dm0_over_r1", ["zM0", "mM0"]),
            "da0_over_r1": corr_block(rows, "da0_over_r1", ["zA0", "mA0"]),
        },
        "existing_le_2_check": {
            r["short"]: {
                "ratio": r["rms1_over_rms0"],
                "max_z0": round(r["max_z0"], 4),
                "max_m0": round(r["max_m0"], 4),
                "zM0": round(r["zM0"], 4),
                "zA0": round(r["zA0"], 4),
            }
            for r in cardc5 if r["rms1_over_rms0"] <= 2.0
        },
    }

    sc_path = OUT_DIR / "card_d_scorecard.json"
    sc_path.write_text(json.dumps(scorecard, indent=2) + "\n")

    # Print crisp console summary
    print("=== CARD D TEST 1B (n = 9, sorted by rms1/rms0) ===")
    hdr = f"{'Model':18s} {'Sp':3s} {'Norm':16s} {'r1/r0':>6s} {'dh0/r0':>6s} {'ang°':>5s} {'CE':>5s} | {'zA0':>6s} {'zM0':>6s} {'maxZ':>6s} {'mA0':>6s} {'mM0':>6s} {'maxM':>6s} {'zM1':>5s} | {'dKM0':>6s} {'dKA0':>6s} {'dZM0p':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        sp = "NEW" if r["split"] == "unseen" else "old"
        print(
            f"{r['short']:18s} {sp:3s} {r['norm']:16s} {r['rms1_over_rms0']:6.2f} {r['dh0_over_r0']:6.2f} {r['angle_h0_h1_deg']:5.1f} {r['full_ce']:5.2f} | "
            f"{r['zA0']:6.2f} {r['zM0']:6.2f} {r['max_z0']:6.2f} {r['mA0']:6.2f} {r['mM0']:6.2f} {r['max_m0']:6.2f} {r['zM1']:5.2f} | "
            f"{r['d_keepM0_pr']:+6.3f} {r['d_keepA0_pr']:+6.3f} {r['d_zM0_pr']:+6.3f}"
        )
    print("\n=== BINARY RULES (unseen 3 threshold models) ===")
    for m, bc in binary_checks.items():
        print(f"  {m:7s}: {bc['passed']}/3 | Qwen={bc['qwen25_ge_2']['val']:.2f} ({'P' if bc['qwen25_ge_2']['pass'] else 'F'}), "
              f"EXAONE={bc['exaone4_le_1']['val']:.2f} ({'P' if bc['exaone4_le_1']['pass'] else 'F'}), "
              f"Granite={bc['granite_le_1']['val']:.2f} ({'P' if bc['granite_le_1']['pass'] else 'F'})")
    print("\n=== SPEARMAN rho(rms1/rms0, metric) ===")
    for grp, d in scorecard["spearman_rms1_over_rms0"].items():
        items = ", ".join(f"{k}={v['rho']:+.3f}(p={v['p_exact']:.4f})" for k, v in d.items() if k in ("max_z0", "max_m0", "zM0", "mM0", "zA0", "mA0", "zB0", "mB0", "d_keepM0_pr"))
        print(f"  {grp:24s}: {items}")
    print("\n=== POST-HOC PREDICTORS (n=9) ===")
    for pred, d in scorecard["posthoc_predictors_all_9"].items():
        items = ", ".join(f"{k}={v['rho']:+.3f}(p={v['p_exact']:.4f})" for k, v in d.items())
        print(f"  {pred:16s}: {items}")
    print("\n=== REPRO CHECKS ===")
    for r in rows:
        if r["rms1a_ratio_diff"] is not None:
            print(f"  Test1A vs 1B {r['short']:18s}: |Δratio| = {r['rms1a_ratio_diff']:.6f}")
        if r["cc_zm0_diff"] is not None:
            print(f"  CardC  vs 1B {r['short']:18s}: ΔzM0 = {r['cc_zm0_diff']:+.5f}, Δd_keepM0 = {r['cc_dkm0_diff']:+.5f}")

    # ── 4-panel publication-grade figure ──
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FAF9F6",
        "axes.facecolor": "#FAF9F6",
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=200)
    fig.suptitle(
        "Card D — Blind Test 1B: Layer-0 Ablation Cost vs. Embedding-to-Block-0 Scale Ratio (n = 9, WT-103 256×128, fp32)",
        fontsize=12.5, fontweight="bold", y=0.985, color="#1A1A1A",
    )

    norm_color = {
        "Post-RMSNorm+QK": "#2B6CB0",
        "Pre-RMSNorm+μP": "#C53030",
        "Pre-RMSNorm": "#D97706",
        "Pre-RMSNorm+bias": "#9B2C2C",
        "Pre-LN(np)": "#2F855A",
        "Pre-LN(par)+bias": "#553C9A",
    }

    # Panel A: Primary pre-registered scatter (rms1/rms0 vs max(zA0, zM0))
    ax = axes[0, 0]
    ax.add_patch(patches.Rectangle((0.6, -0.3), 1.4, 1.3, facecolor="#C6F6D5", alpha=0.45, zorder=0, label="Predicted pass zone"))
    ax.add_patch(patches.Rectangle((10.0, 2.0), 45.0, 10.8, facecolor="#C6F6D5", alpha=0.45, zorder=0))
    ax.axvline(2.0, color="#4A5568", ls="--", lw=1.0, zorder=1)
    ax.axvline(10.0, color="#4A5568", ls="--", lw=1.0, zorder=1)
    ax.axhline(1.0, color="#4A5568", ls=":", lw=1.0, zorder=1)
    ax.axhline(2.0, color="#4A5568", ls=":", lw=1.0, zorder=1)

    offsets_a = {
        "Granite-3.1-2B": (6, 4),
        "OLMo-2-7B": (7, 1),
        "OLMo-2-1B": (-8, 9),
        "EXAONE-4.0-1.2B*": (6, -24),
        "OLMo-1B": (7, 2),
        "SmolLM2-1.7B": (-58, 7),
        "Qwen2.5-1.5B": (-52, 6),
        "Pythia-1B": (-46, -14),
        "Pythia-2.8B": (-62, -12),
    }
    for r in rows:
        mk = "D" if r["split"] == "unseen" else "o"
        sz = 95 if r["split"] == "unseen" else 72
        ec = "#111111" if r["split"] == "unseen" else "#FFFFFF"
        lw = 1.4 if r["split"] == "unseen" else 0.9
        ax.scatter(r["rms1_over_rms0"], r["max_z0"], s=sz, marker=mk, color=norm_color[r["norm"]], edgecolor=ec, linewidth=lw, zorder=4)
        dx, dy = offsets_a.get(r["short"], (5, 4))
        wt = "bold" if r["split"] == "unseen" else "normal"
        ax.annotate(f"{r['short']}\n({r['rms1_over_rms0']:.2f}×, {r['max_z0']:.2f})", (r["rms1_over_rms0"], r["max_z0"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.6, fontweight=wt, color="#1A202C")

    ax.set_xscale("log")
    ax.set_xlim(0.65, 52.0)
    ax.set_ylim(-0.3, 12.6)
    ax.set_xlabel("rms₁ / rms₀  (log scale)")
    ax.set_ylabel("max(ΔCE_zero Attn₀, ΔCE_zero MLP₀)  [nats]")
    rho_a = scorecard["spearman_rms1_over_rms0"]["all_9"]["max_z0"]
    rho_a8 = scorecard["spearman_rms1_over_rms0"]["base_only_8_excl_exaone"]["max_z0"]
    ax.set_title(f"A. Primary Blind Test: 1/3 pass | ρ₉={rho_a['rho']:.3f} (p={rho_a['p_exact']:.3f}), ρ₈={rho_a8['rho']:.3f}")
    ax.grid(True, which="major", ls=":", alpha=0.4)
    # Custom marker legend
    h_new = plt.Line2D([], [], marker="D", color="none", markerfacecolor="#718096", markeredgecolor="#111", ms=7.5, label="Unseen (blind, n=4)")
    h_old = plt.Line2D([], [], marker="o", color="none", markerfacecolor="#718096", markeredgecolor="#fff", ms=7.0, label="Existing Card C (n=5)")
    h_zone = patches.Patch(facecolor="#C6F6D5", alpha=0.6, label="Predicted pass zone")
    ax.legend(handles=[h_new, h_old, h_zone], loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", framealpha=0.85)

    # Panel B: Mean-ablation scatter (rms1/rms0 vs max(mA0, mM0))
    ax = axes[0, 1]
    ax.add_patch(patches.Rectangle((0.6, -0.3), 1.4, 1.3, facecolor="#C6F6D5", alpha=0.45, zorder=0))
    ax.add_patch(patches.Rectangle((10.0, 2.0), 45.0, 8.8, facecolor="#C6F6D5", alpha=0.45, zorder=0))
    ax.axvline(2.0, color="#4A5568", ls="--", lw=1.0, zorder=1)
    ax.axvline(10.0, color="#4A5568", ls="--", lw=1.0, zorder=1)
    ax.axhline(1.0, color="#4A5568", ls=":", lw=1.0, zorder=1)
    ax.axhline(2.0, color="#4A5568", ls=":", lw=1.0, zorder=1)
    offsets_b = {
        "Granite-3.1-2B": (6, 4),
        "OLMo-2-7B": (7, 2),
        "OLMo-2-1B": (6, 5),
        "EXAONE-4.0-1.2B*": (6, 4),
        "OLMo-1B": (6, -8),
        "SmolLM2-1.7B": (-55, 6),
        "Qwen2.5-1.5B": (-55, 6),
        "Pythia-1B": (-48, -14),
        "Pythia-2.8B": (-62, 6),
    }
    for r in rows:
        mk = "D" if r["split"] == "unseen" else "o"
        sz = 95 if r["split"] == "unseen" else 72
        ec = "#111111" if r["split"] == "unseen" else "#FFFFFF"
        lw = 1.4 if r["split"] == "unseen" else 0.9
        ax.scatter(r["rms1_over_rms0"], r["max_m0"], s=sz, marker=mk, color=norm_color[r["norm"]], edgecolor=ec, linewidth=lw, zorder=4)
        dx, dy = offsets_b.get(r["short"], (5, 4))
        wt = "bold" if r["split"] == "unseen" else "normal"
        ax.annotate(f"{r['short']} ({r['max_m0']:.2f})", (r["rms1_over_rms0"], r["max_m0"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.6, fontweight=wt, color="#1A202C")
    ax.set_xscale("log")
    ax.set_xlim(0.65, 52.0)
    ax.set_ylim(-0.3, 10.6)
    ax.set_xlabel("rms₁ / rms₀  (log scale)")
    ax.set_ylabel("max(ΔCE_mean Attn₀, ΔCE_mean MLP₀)  [nats]")
    rho_b = scorecard["spearman_rms1_over_rms0"]["all_9"]["max_m0"]
    rho_zm = scorecard["spearman_rms1_over_rms0"]["all_9"]["zM0"]
    ax.set_title(f"B. Mean Ablation: 1/3 pass | ρ₉={rho_b['rho']:.3f} (zM0 ρ₉={rho_zm['rho']:.3f})")
    ax.grid(True, which="major", ls=":", alpha=0.4)
    # Norm-type legend
    leg_handles = [plt.Line2D([], [], marker="s", color="none", markerfacecolor=c, ms=7, label=k) for k, c in norm_color.items()]
    ax.legend(handles=leg_handles, loc="lower right", fontsize=7.5, frameon=True, facecolor="#FFFFFF", framealpha=0.85, ncol=2)

    # Panel C: Per-sublayer horizontal grouped bars sorted by rms1/rms0
    ax = axes[1, 0]
    y = np.arange(len(rows))
    h = 0.24
    ax.barh(y + h, [r["zA0"] for r in rows], height=h, color="#2B6CB0", label="Zero Attn₀")
    ax.barh(y,     [r["zM0"] for r in rows], height=h, color="#DD6B20", label="Zero MLP₀")
    ax.barh(y - h, [r["zM1"] for r in rows], height=h, color="#A0AEC0", label="Zero MLP₁ (ctrl)")
    ax.axvline(1.0, color="#4A5568", ls=":", lw=1.0)
    ax.axvline(2.0, color="#4A5568", ls="--", lw=1.0)
    ylabels = [f"{'★ ' if r['split']=='unseen' else ''}{r['short']} ({r['rms1_over_rms0']:.2f}×)" for r in rows]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=8.4)
    ax.set_xlabel("Zero-ablation ΔCE  [nats]")
    ax.set_title("C. Attn₀ vs. MLP₀ vs. MLP₁ (sorted by rms₁/rms₀; ★ = unseen)")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="#FFFFFF")
    ax.grid(True, axis="x", ls=":", alpha=0.4)

    # Panel D: Bigram specialization (keep-only Δpartial_r over empty model) & drop on ablating MLP₀
    ax = axes[1, 1]
    h2 = 0.26
    ax.barh(y + h2, [r["d_keepM0_pr"] for r in rows], height=h2, color="#DD6B20", label="Keep-only MLP₀ Δr")
    ax.barh(y,      [r["d_keepA0_pr"] for r in rows], height=h2, color="#2B6CB0", label="Keep-only Attn₀ Δr")
    ax.barh(y - h2, [r["d_keepB0_pr"] for r in rows], height=h2, color="#38A169", label="Keep-only Block₀ Δr")
    ax.axvline(0.0, color="#1A202C", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=8.4)
    ax.set_xlabel("Δ partial_r(bigram | unigram) vs. empty model")
    rho_km = scorecard["spearman_rms1_over_rms0"]["all_9"]["d_keepM0_pr"]
    ax.set_title(f"D. Keep-Only L0 Bigram Gain (MLP₀ ρ₉={rho_km['rho']:.3f}, p={rho_km['p_exact']:.3f})")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    ax.grid(True, axis="x", ls=":", alpha=0.4)

    max_ic0 = max(r["ic_d0"] for r in rows)
    max_ic1 = max(r["ic_d1"] for r in rows)
    fig.text(
        0.5, 0.006,
        "* EXAONE-4.0-1.2B is a post-trained hybrid-reasoning model (raw WT-103 full_ce = 6.37 without [BOS]; kept in primary scoring per f004e54).\n"
        f"All 4 unseen models have tied embeddings; all 5 existing Card C models are untied. All 9 fp32 runs passed (max IC-D0 = {max_ic0:.1e}, max IC-D1 = {max_ic1:.1e}).",
        fontsize=7.9, color="#4A5568", ha="center", va="bottom",
    )
    plt.tight_layout(rect=[0.01, 0.038, 0.99, 0.958])
    fig_path = OUT_DIR / "fig_v3_card_d_l0_scale.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight", pad_inches=0.18)
    print(f"\nWrote {csv_path}, {sc_path}, {fig_path}")


if __name__ == "__main__":
    main()
