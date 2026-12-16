#!/usr/bin/env python3
"""Analyze and plot Tycho Survey v3 Candidate W1 Dissection (19 GPU checkpoints, 1B-7B)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
W1_DIR = ROOT / "docs" / "results" / "v3_w1_dissection"
CKPT_DIR = W1_DIR / "checkpoints"
S2_CKPT_DIR = ROOT / "docs" / "results" / "v3_stage1_write_decomp" / "checkpoints"


def parse_progress(model_id: str, rev: str) -> tuple[int, float]:
    """Return (step, tokens_B) for sorting and plotting."""
    m_tok = re.search(r"tokens(\d+)B", rev)
    m_step = re.search(r"step(\d+)", rev)
    step = int(m_step.group(1)) if m_step else -1
    if m_tok:
        tok_b = float(m_tok.group(1))
    elif "pythia" in model_id.lower():
        # Pythia batch = 2,097,152 tokens/step (~0.002097152B tok/step)
        tok_b = round(step * 2097152 / 1e9, 2) if step >= 0 else -1.0
    else:
        tok_b = -1.0
    return step, tok_b


def load_all_w1() -> list[dict[str, Any]]:
    recs = []
    for p in sorted(CKPT_DIR.glob("*/*.json")):
        d = json.load(open(p))
        step, tok_b = parse_progress(d["model_id"], d["revision"])
        d["_step"] = step
        d["_tokens_B"] = tok_b
        d["_path"] = str(p.relative_to(ROOT))
        recs.append(d)
    recs.sort(key=lambda r: (r["model_id"], r["_step"]))
    return recs


def suite_w1_stats(d: dict[str, Any], sname: str, view: str = "zdim") -> dict[str, Any]:
    L = d["n_layers"]
    vals = [d["suites"][sname]["layers"][l]["mlp"][view]["s_tok"] for l in range(L)]
    tr = min(range(1, max(2, int(0.6 * L))), key=lambda l: vals[l])
    pk = max(range(tr + 1, L - 1), key=lambda l: vals[l]) if tr + 1 < L - 1 else L - 1
    return {
        "trough_l": tr,
        "trough_val": round(vals[tr], 5),
        "peak2_l": pk,
        "peak2_rel": round(pk / (L - 1), 4),
        "peak2_val": round(vals[pk], 5),
        "bump": round(vals[pk] - vals[tr], 5),
        "L0_val": round(vals[0], 5),
        "Lend_val": round(vals[-1], 5),
    }


def build_summary_rows(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for d in recs:
        L = d["n_layers"]
        w = d["w1_peak_summary"]
        pk = w["peak2_layer"]
        tr = w["trough_layer"]
        pc0 = d["projection_core_by_layer"][0]
        pcp = d["projection_core_by_layer"][pk]
        prp = d["projection_randpure_by_layer"][pk]
        ba = d["behavioral_anchor"]

        # Best bigram layer in second half (l >= L//2)
        bg_layers = [
            (l, d["projection_core_by_layer"][l]["direct_norm_centered"]["bigram_spearman_logfreq_med"])
            for l in range(L // 2, L)
        ]
        bg_best_l, bg_best_val = max(bg_layers, key=lambda x: x[1])
        bg_best_ex = d["projection_core_by_layer"][bg_best_l]["direct_norm_centered"]["bigram_spearman_logfreq_excess_med"]

        # Strongest self-suppression layer within W1 bump neighborhood [max(1, pk-3), min(L-2, pk+2)]
        lo_n, hi_n = max(1, pk - 3), min(L - 2, pk + 2)
        min_self_l = min(
            range(lo_n, hi_n + 1),
            key=lambda l: d["projection_core_by_layer"][l]["direct_norm_centered"]["self_pct_med"],
        )
        min_self_val = d["projection_core_by_layer"][min_self_l]["direct_norm_centered"]["self_pct_med"]

        # Strongest emb re-injection layer in interior [1, L-2]
        max_emb_l = max(
            range(1, L - 1),
            key=lambda l: d["projection_core_by_layer"][l]["reinject_emb"]["cos_emb_z_med"],
        )
        max_emb_z = d["projection_core_by_layer"][max_emb_l]["reinject_emb"]["cos_emb_z_med"]
        max_emb_cos = d["projection_core_by_layer"][max_emb_l]["reinject_emb"]["cos_emb_self_med"]

        alt_st = suite_w1_stats(d, "alt_pref", "zdim")
        rp_st = suite_w1_stats(d, "rand_pure", "zdim")
        tr_st = suite_w1_stats(d, "core_pref", "trimmed")

        # Raw E_tok fold ratio at core peak
        e_pk = d["suites"]["core_pref"]["layers"][pk]["mlp"]["raw"]["E_tot"] * d["suites"]["core_pref"]["layers"][pk]["mlp"]["raw"]["s_tok"]
        e_tr = d["suites"]["core_pref"]["layers"][tr]["mlp"]["raw"]["E_tot"] * d["suites"]["core_pref"]["layers"][tr]["mlp"]["raw"]["s_tok"]
        e_ratio = round(e_pk / max(e_tr, 1e-12), 3)

        # Pre-committed 3-readout flags at exact peak2 layer (using direct_norm & direct_norm_centered)
        r1_bg_direct = pcp["direct_norm"]["bigram_spearman_logfreq_med"] >= 0.30
        r1_bg_ctr = pcp["direct_norm_centered"]["bigram_spearman_logfreq_med"] >= 0.30
        r2_self_direct = pcp["direct_norm"]["self_pct_med"] <= 0.01
        r2_self_ctr = pcp["direct_norm_centered"]["self_pct_med"] <= 0.01
        r2_self_lin = pcp["linear_wu"]["self_pct_med"] <= 0.01
        r3_reinject = (pcp["reinject_emb"]["cos_emb_z_med"] >= 3.0) and (pcp["reinject_emb"]["cos_emb_vocab_pct_med"] >= 0.99)

        rows.append({
            "model_id": d["model_id"],
            "model_type": d["model_type"],
            "n_layers": L,
            "d_model": d["d_model"],
            "revision": d["revision"],
            "step": d["_step"],
            "tokens_B": d["_tokens_B"],
            "all_ic_pass": d["ic"]["all_pass"],
            "ic_w1_rel": round(d["ic"]["IC_W1"]["max_rel_err"], 8),
            "ic_p1_rel": round(d["ic"]["IC_P1_head_rel_err"], 8),
            "loss_k1": ba["loss_k1"],
            "loss_k8": ba["loss_k8"],
            "loss_k64": ba["loss_k64"],
            "L0_s_tok_zd": w["L0_s_tok_zdim"],
            "trough_l": tr,
            "trough_s_tok_zd": w["trough_s_tok_zdim"],
            "peak2_l": pk,
            "peak2_rel_depth": w["peak2_rel_depth_l_over_Lm1"],
            "peak2_s_tok_zd": w["peak2_s_tok_zdim"],
            "bump_zd_core": w["bump_zdim"],
            "bump_tr_core": tr_st["bump"],
            "bump_zd_alt": alt_st["bump"],
            "bump_zd_randpure": rp_st["bump"],
            "peak2_E_tok_fold_raw": e_ratio,
            # L0 control readouts
            "L0_dir_bg": pc0["direct_norm"]["bigram_spearman_logfreq_med"],
            "L0_ctr_bg": pc0["direct_norm_centered"]["bigram_spearman_logfreq_med"],
            "L0_ctr_bg_ex": pc0["direct_norm_centered"]["bigram_spearman_logfreq_excess_med"],
            "L0_ctr_self_pct": pc0["direct_norm_centered"]["self_pct_med"],
            "L0_emb_cos": pc0["reinject_emb"]["cos_emb_self_med"],
            "L0_emb_z": pc0["reinject_emb"]["cos_emb_z_med"],
            # Peak2 readouts
            "pk_dir_bg": pcp["direct_norm"]["bigram_spearman_logfreq_med"],
            "pk_dir_bg_ex": pcp["direct_norm"]["bigram_spearman_logfreq_excess_med"],
            "pk_ctr_bg": pcp["direct_norm_centered"]["bigram_spearman_logfreq_med"],
            "pk_ctr_bg_ex": pcp["direct_norm_centered"]["bigram_spearman_logfreq_excess_med"],
            "pk_ctr_pmi": pcp["direct_norm_centered"]["bigram_spearman_pmi_med"],
            "pk_dif_bg": pcp["diff_norm"]["bigram_spearman_logfreq_med"],
            "pk_dir_self_pct": pcp["direct_norm"]["self_pct_med"],
            "pk_ctr_self_pct": pcp["direct_norm_centered"]["self_pct_med"],
            "pk_lin_self_pct": pcp["linear_wu"]["self_pct_med"],
            "pk_ctr_self_le001_frac": pcp["direct_norm_centered"]["self_pct_le001_frac"],
            "pk_emb_cos": pcp["reinject_emb"]["cos_emb_self_med"],
            "pk_emb_z": pcp["reinject_emb"]["cos_emb_z_med"],
            "pk_emb_vocab_pct": pcp["reinject_emb"]["cos_emb_vocab_pct_med"],
            "pk_emb_top1_acc": pcp["reinject_emb"]["cos_emb_top1_of_V_acc"],
            "pk_cos_with_L0": pcp["cos_with_L0_alpha_med"],
            # rand_pure at peak2
            "pk_rp_ctr_self_pct": prp["direct_norm_centered"]["self_pct_med"],
            "pk_rp_emb_cos": prp["reinject_emb"]["cos_emb_self_med"],
            "pk_rp_emb_z": prp["reinject_emb"]["cos_emb_z_med"],
            # Neighborhood & late-layer peaks
            "late_max_bg_l": bg_best_l,
            "late_max_bg_rel": round(bg_best_l / (L - 1), 4),
            "late_max_bg_ctr": bg_best_val,
            "late_max_bg_ex": bg_best_ex,
            "near_pk_min_self_l": min_self_l,
            "near_pk_min_self_pct": min_self_val,
            "int_max_emb_l": max_emb_l,
            "int_max_emb_rel": round(max_emb_l / (L - 1), 4),
            "int_max_emb_cos": max_emb_cos,
            "int_max_emb_z": max_emb_z,
            # Flags at exact peak2
            "flag_R1_bigram_direct": r1_bg_direct,
            "flag_R1_bigram_ctr": r1_bg_ctr,
            "flag_R2_selfsupp_any": (r2_self_direct or r2_self_ctr or r2_self_lin),
            "flag_R3_reinject": r3_reinject,
            "we_wu_self_cos_med": d.get("we_wu_self_cos_med", None),
        })
    return rows


def load_sensor2_small_finals() -> dict[str, dict[str, Any]]:
    """Load Pythia-70M, 160M, 410M base finals from Sensor #2 for the full 70M->7B scale curve."""
    targets = {
        "Pythia-70M": S2_CKPT_DIR / "EleutherAI__pythia-70m" / "EleutherAI__pythia-70m__step143000.json",
        "Pythia-160M": S2_CKPT_DIR / "EleutherAI__pythia-160m" / "EleutherAI__pythia-160m__step143000.json",
        "Pythia-410M": S2_CKPT_DIR / "EleutherAI__pythia-410m" / "EleutherAI__pythia-410m__step143000.json",
    }
    out = {}
    for label, p in targets.items():
        if p.exists():
            out[label] = json.load(open(p))
    return out


def make_figure(recs: list[dict[str, Any]], rows: list[dict[str, Any]]) -> Path:
    """Create 2x2 publication figure summarizing W1 scale & 3-readout dissection."""
    # Final checkpoints per model_id
    finals: dict[str, dict[str, Any]] = {}
    by_model: dict[str, list[dict[str, Any]]] = {}
    for d in recs:
        by_model.setdefault(d["model_id"], []).append(d)
    for m, lst in by_model.items():
        finals[m] = max(lst, key=lambda r: r["_step"])

    s2_small = load_sensor2_small_finals()

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=180)
    plt.subplots_adjust(left=0.065, right=0.975, top=0.925, bottom=0.075, wspace=0.23, hspace=0.31)
    fig.suptitle(
        "Tycho Survey v3 — Candidate W1 Dissection (1B–7B GPU Scale & 3-Readout Projection Audit)",
        fontsize=12.5, fontweight="bold", y=0.97,
    )

    # Color palette: Pythia in cool blues/teals, OLMo in warm ambers/reds
    style_map = {
        "Pythia-160M": ("#9ecae1", "--", 1.3, "Pythia-160M (L=12)"),
        "Pythia-410M": ("#6baed6", "--", 1.5, "Pythia-410M (L=24)"),
        "EleutherAI/pythia-1b": ("#3182bd", "-", 2.0, "Pythia-1B (L=16)"),
        "EleutherAI/pythia-1.4b": ("#08519c", "-", 2.0, "Pythia-1.4B (L=24)"),
        "EleutherAI/pythia-2.8b": ("#008080", "-", 2.1, "Pythia-2.8B (L=32)"),
        "EleutherAI/pythia-6.9b": ("#00441b", "-", 2.3, "Pythia-6.9B (L=32)"),
        "allenai/OLMo-1B-0724-hf": ("#fdae6b", "-", 2.1, "OLMo-1B (L=16)"),
        "allenai/OLMo-2-0425-1B": ("#e6550d", "-", 2.3, "OLMo-2-1B (L=16)"),
        "allenai/OLMo-2-1124-7B": ("#a50f15", "-", 2.6, "OLMo-2-7B (L=32)"),
    }

    # --- Panel A: MLP s_tok (zdim) vs Relative Depth across 160M -> 7B ---
    ax = axes[0, 0]
    ax.axvspan(0.60, 0.75, color="#f0f0f0", alpha=0.8, zorder=0, label="~60–75% target zone")
    # Plot small Sensor #2 models (interior l >= 1 so L0=0.88 doesn't crush the y-axis)
    for key in ("Pythia-160M", "Pythia-410M"):
        if key in s2_small:
            d = s2_small[key]
            L = d["n_layers"]
            xs = [l / (L - 1) for l in range(1, L)]
            ys = [d["suites"]["core_pref"]["layers"][l]["mlp"]["zdim"]["s_tok"] for l in range(1, L)]
            c, ls, lw, lbl = style_map[key]
            ax.plot(xs, ys, color=c, linestyle=ls, linewidth=lw, alpha=0.85, label=lbl)
    for m in (
        "EleutherAI/pythia-1b",
        "EleutherAI/pythia-1.4b",
        "EleutherAI/pythia-2.8b",
        "EleutherAI/pythia-6.9b",
        "allenai/OLMo-1B-0724-hf",
        "allenai/OLMo-2-0425-1B",
        "allenai/OLMo-2-1124-7B",
    ):
        if m not in finals:
            continue
        d = finals[m]
        L = d["n_layers"]
        xs = [l / (L - 1) for l in range(1, L)]
        ys = [d["suites"]["core_pref"]["layers"][l]["mlp"]["zdim"]["s_tok"] for l in range(1, L)]
        c, ls, lw, lbl = style_map[m]
        pk = d["w1_peak_summary"]["peak2_layer"]
        ax.plot(xs, ys, color=c, linestyle=ls, linewidth=lw, label=lbl)
        ax.scatter([pk / (L - 1)], [ys[pk - 1]], color=c, s=36, zorder=5, edgecolors="white", linewidth=0.6)
    ax.set_title("A. Interior MLP Token Share s_tok (zdim, l ≥ 1): Scale Divergence")
    ax.set_xlabel("Relative depth l / (L − 1)")
    ax.set_ylabel("MLP s_tok (zdim, core_pref)")
    ax.set_xlim(0.02, 1.02)
    ax.set_ylim(0.0, 0.58)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, loc="upper right", frameon=True, framealpha=0.92)

    # --- Panel B: Readout 3 (Input-Embedding Re-injection z-score) vs Depth ---
    ax = axes[0, 1]
    ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
    ax.axhline(3.0, color="#cc3333", lw=1.0, ls="--", alpha=0.7, label="z = +3.0 re-injection threshold")
    for m in (
        "EleutherAI/pythia-1b",
        "EleutherAI/pythia-1.4b",
        "EleutherAI/pythia-2.8b",
        "EleutherAI/pythia-6.9b",
        "allenai/OLMo-1B-0724-hf",
        "allenai/OLMo-2-0425-1B",
        "allenai/OLMo-2-1124-7B",
    ):
        if m not in finals:
            continue
        d = finals[m]
        L = d["n_layers"]
        xs = [l / (L - 1) for l in range(L)]
        ys = [d["projection_core_by_layer"][l]["reinject_emb"]["cos_emb_z_med"] for l in range(L)]
        c, ls, lw, lbl = style_map[m]
        pk = d["w1_peak_summary"]["peak2_layer"]
        ax.plot(xs, ys, color=c, linestyle=ls, linewidth=lw, label=lbl)
        ax.scatter([pk / (L - 1)], [ys[pk]], color=c, s=38, zorder=5, edgecolors="white", linewidth=0.6)
    ax.set_title("B. Readout 3: Input-Embedding Re-Injection cos(α_v, E[x]) z-score")
    ax.set_xlabel("Relative depth l / (L − 1)  (dots = W1 peak layer)")
    ax.set_ylabel("Median z-score vs 512 random vocab embeddings")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-4.5, 16.5)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel C: Readout 1 (Bigram Spearman) & Readout 2 (Self-Suppression Rank) ---
    ax = axes[1, 0]
    ax.axhline(0.30, color="#222222", lw=1.0, ls="--", alpha=0.75, label="Bigram Spearman ≥ 0.30 threshold")
    ax.axhline(0.0, color="#888888", lw=0.7, ls=":")
    for m in (
        "EleutherAI/pythia-1b",
        "EleutherAI/pythia-1.4b",
        "EleutherAI/pythia-2.8b",
        "EleutherAI/pythia-6.9b",
        "allenai/OLMo-1B-0724-hf",
        "allenai/OLMo-2-0425-1B",
        "allenai/OLMo-2-1124-7B",
    ):
        if m not in finals:
            continue
        d = finals[m]
        L = d["n_layers"]
        xs = [l / (L - 1) for l in range(L)]
        ys = [d["projection_core_by_layer"][l]["direct_norm_centered"]["bigram_spearman_logfreq_med"] for l in range(L)]
        c, ls, lw, lbl = style_map[m]
        pk = d["w1_peak_summary"]["peak2_layer"]
        ax.plot(xs, ys, color=c, linestyle=ls, linewidth=lw, label=lbl)
        ax.scatter([pk / (L - 1)], [ys[pk]], color=c, s=38, zorder=5, edgecolors="white", linewidth=0.6)
    ax.set_title("C. Readout 1: De-Biased Bigram Spearman (Top-1,000 Corpus Tokens)")
    ax.set_xlabel("Relative depth l / (L − 1)  (dots = W1 peak layer)")
    ax.set_ylabel("Median Spearman(logits_ctr, log(C(x→y)+1))")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.10, 0.48)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel D: 3-Readout Summary Matrix at Exact W1 Peak + Self-Suppression (Log-Pct) ---
    ax = axes[1, 1]
    ax.axhline(0.01, color="#cc3333", lw=1.1, ls="--", alpha=0.8, label="Self-suppression ≤ 1% threshold")
    ax.axhline(0.50, color="#888888", lw=0.7, ls=":", label="Random vocab rank (50%)")
    for m in (
        "EleutherAI/pythia-1b",
        "EleutherAI/pythia-1.4b",
        "EleutherAI/pythia-2.8b",
        "EleutherAI/pythia-6.9b",
        "allenai/OLMo-1B-0724-hf",
        "allenai/OLMo-2-0425-1B",
        "allenai/OLMo-2-1124-7B",
    ):
        if m not in finals:
            continue
        d = finals[m]
        L = d["n_layers"]
        xs = [l / (L - 1) for l in range(L)]
        # Clip at 2e-5 so exact 0.0000 plots cleanly on log scale
        ys = [max(d["projection_core_by_layer"][l]["direct_norm_centered"]["self_pct_med"], 2e-5) for l in range(L)]
        c, ls, lw, lbl = style_map[m]
        pk = d["w1_peak_summary"]["peak2_layer"]
        ax.plot(xs, ys, color=c, linestyle=ls, linewidth=lw, label=lbl, alpha=0.88)
        ax.scatter([pk / (L - 1)], [ys[pk]], color=c, s=44, zorder=6, edgecolors="white", linewidth=0.7)
    ax.set_yscale("log")
    ax.set_title("D. Readout 2: Self-Suppression Vocab Rank of Token x (Log Scale)")
    ax.set_xlabel("Relative depth l / (L − 1)  (dots = W1 peak layer)")
    ax.set_ylabel("Median vocab percentile of x (lower = stronger suppression)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(4e-6, 1.6)
    ax.grid(alpha=0.25, which="both")
    ax.legend(ncol=2, loc="lower left", frameon=True, framealpha=0.92)

    out_png = W1_DIR / "fig_v3_w1_dissection.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def make_trajectory_figure(recs: list[dict[str, Any]]) -> Path:
    """Create 1x3 training-trajectory figure for the 4 scale models (1.4B, 2.8B, 6.9B, OLMo-2-7B)."""
    scale_models = [
        ("EleutherAI/pythia-1.4b", "#08519c", "Pythia-1.4B (L=24)"),
        ("EleutherAI/pythia-2.8b", "#008080", "Pythia-2.8B (L=32)"),
        ("EleutherAI/pythia-6.9b", "#00441b", "Pythia-6.9B (L=32)"),
        ("allenai/OLMo-2-1124-7B", "#a50f15", "OLMo-2-7B (L=32)"),
    ]
    by_m: dict[str, list[dict[str, Any]]] = {}
    for d in recs:
        by_m.setdefault(d["model_id"], []).append(d)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=180)
    plt.subplots_adjust(left=0.055, right=0.98, top=0.84, bottom=0.15, wspace=0.24)
    fig.suptitle(
        "W1 Training Dynamics at 1.4B–7B Scale: Amplitude, Depth Migration, and Embedding Re-Injection",
        fontsize=12.0, fontweight="bold", y=0.96,
    )

    for m_id, col, lbl in scale_models:
        lst = sorted(by_m.get(m_id, []), key=lambda r: r["_tokens_B"])
        if not lst:
            continue
        xs = [r["_tokens_B"] for r in lst]
        bumps = [r["w1_peak_summary"]["bump_zdim"] for r in lst]
        depths = [100.0 * r["w1_peak_summary"]["peak2_rel_depth_l_over_Lm1"] for r in lst]
        emb_zs = [
            r["projection_core_by_layer"][r["w1_peak_summary"]["peak2_layer"]]["reinject_emb"]["cos_emb_z_med"]
            for r in lst
        ]
        axes[0].plot(xs, bumps, "-o", color=col, lw=2.1, ms=5.5, label=lbl)
        axes[1].plot(xs, depths, "-o", color=col, lw=2.1, ms=5.5, label=lbl)
        axes[2].plot(xs, emb_zs, "-o", color=col, lw=2.1, ms=5.5, label=lbl)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Training tokens (Billions, log scale)")
        ax.grid(alpha=0.25)

    axes[0].set_title("A. W1 Bump Amplitude Δs_tok (zdim)")
    axes[0].set_ylabel("peak2 − trough s_tok (zdim)")
    axes[0].axhline(0.05, color="#888888", ls=":", lw=0.9)
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.9)

    axes[1].set_title("B. W1 Peak Relative Depth l / (L − 1)")
    axes[1].set_ylabel("Peak relative depth (%)")
    axes[1].axhspan(60, 75, color="#f0f0f0", alpha=0.85, zorder=0)
    axes[1].set_ylim(30, 80)

    axes[2].set_title("C. Embedding Re-Injection z-score at Peak")
    axes[2].set_ylabel("cos(α_v, E[x]) z-score")
    axes[2].axhline(3.0, color="#cc3333", ls="--", lw=1.0, alpha=0.75)

    out_png = W1_DIR / "fig_v3_w1_trajectories.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def main() -> None:
    recs = load_all_w1()
    print(f"Loaded {len(recs)} W1 dissection checkpoints.")
    rows = build_summary_rows(recs)

    # Check IC & duplicates
    ic_ok = sum(1 for r in rows if r["all_ic_pass"])
    seen_loss: dict[tuple[str, float, float], str] = {}
    dups = []
    for r in rows:
        k = (r["model_id"], r["loss_k64"], r["peak2_s_tok_zd"])
        if k in seen_loss:
            dups.append((r["model_id"], r["revision"], seen_loss[k]))
        seen_loss[k] = r["revision"]
    print(f"IC ALL PASS: {ic_ok}/{len(rows)} | Duplicate checkpoints: {len(dups)} {dups}")

    # Write flat CSV
    csv_path = W1_DIR / "w1_dissection_summary_19.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path} ({len(rows)} rows)")

    # Write structured scorecard JSON
    scorecard = {
        "n_checkpoints": len(rows),
        "ic_all_pass": ic_ok,
        "duplicate_checkpoints": dups,
        "rows": rows,
    }
    sc_path = W1_DIR / "w1_dissection_scorecard.json"
    with open(sc_path, "w") as f:
        json.dump(scorecard, f, indent=2)
    print(f"Wrote {sc_path}")

    p1 = make_figure(recs, rows)
    p2 = make_trajectory_figure(recs)
    print(f"Wrote {p1} and {p2}")

    # Compact console summary of final checkpoints
    print("\n=== FINAL CHECKPOINTS SUMMARY ===")
    finals = {}
    for r in rows:
        finals[r["model_id"]] = r
    for m, r in sorted(finals.items()):
        print(
            f"{m:25s} {r['revision']:32s} | L={r['n_layers']:2d} | "
            f"W1=L{r['peak2_l']:2d}({100*r['peak2_rel_depth']:2.0f}%) Δ={r['bump_zd_core']:+.3f} (alt={r['bump_zd_alt']:+.3f},rp={r['bump_zd_randpure']:+.3f}) E={r['peak2_E_tok_fold_raw']:4.1f}x | "
            f"R1:bg={r['pk_ctr_bg']:+.2f}(lateL{r['late_max_bg_l']}={r['late_max_bg_ctr']:+.2f}) "
            f"R2:slf={r['pk_ctr_self_pct']:.4f}(lin={r['pk_lin_self_pct']:.4f}) "
            f"R3:emb={r['pk_emb_cos']:+.3f}(z={r['pk_emb_z']:+.1f},top1={r['pk_emb_top1_acc']:.2f})"
        )


if __name__ == "__main__":
    main()
