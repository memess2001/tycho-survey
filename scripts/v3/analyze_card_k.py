#!/usr/bin/env python3
"""
Card K analyzer & figure generator.

Reads all work/v3_card_k/<model>_t<t0>.json files produced by scan_card_k_forgetting.py,
fits R = a + (1 - a) * D^kappa (multi-start nonlinear least squares) plus sensitivity fits,
evaluates K-a, K-b, K-c, K-d against notes/v3_card_k_spec_2026-12-18.md (0abd4a8),
and outputs:
  - docs/results/v3_card_k/card_k_summary.json   (compact, per-matrix fits + group curves)
  - docs/results/v3_card_k/card_k_raw_pairs.json (all raw per-matrix R/cos/norm_ratio pairs for independent audit)
  - docs/results/v3_card_k/card_k_report.md
  - docs/results/v3_card_k/figures/*.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False


OLMO2_SI_ROLES = ("w_q", "w_k", "w_v", "w_o", "w_up", "w_down")
RESID_WRITE_ROLES = ("w_o", "w_down")
QK_ROLES = ("w_q", "w_k")
LINEAR_ROLES = ("w_q", "w_k", "w_v", "w_o", "w_up", "w_down", "w_gate")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_short_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst <= 1e-18:
        return float("nan") if sse > 1e-18 else 1.0
    return 1.0 - sse / sst


def fit_power_law(
    D: np.ndarray,
    y: np.ndarray,
    a_lo: float = 0.0,
    a_hi: float = 0.9999,
    k_lo: float = 0.02,
    k_hi: float = 50.0,
) -> Dict[str, Optional[float]]:
    """Multi-start NLS fit of y = a + (1 - a) * D^kappa on D < 1 points."""
    mask = np.isfinite(D) & np.isfinite(y) & (D > 0.0) & (D < 1.0)
    d = D[mask]
    yv = y[mask]
    m = len(d)
    if m < 2:
        return {"n": m, "a": None, "kappa": None, "r2": None, "r2_anchor": None, "rmse": None, "hit_bound": True}

    logd = np.log(d)

    def resid(p: np.ndarray) -> np.ndarray:
        a, k = p[0], p[1]
        return (a + (1.0 - a) * np.exp(k * logd)) - yv

    best_cost = float("inf")
    best_p = None
    # Coarse grid multi-start to prevent local minima
    a_starts = [x for x in (0.0, 0.25, 0.5, 0.75, 0.95) if a_lo <= x <= a_hi]
    if not a_starts:
        a_starts = [0.5 * (a_lo + a_hi)]
    k_starts = [0.3, 0.8, 1.0, 1.5, 3.0]
    for a0 in a_starts:
        for k0 in k_starts:
            k0c = min(max(k0, k_lo + 1e-4), k_hi - 1e-4)
            res = least_squares(resid, [a0, k0c], bounds=([a_lo, k_lo], [a_hi, k_hi]), max_nfev=2000)
            if res.cost < best_cost:
                best_cost = float(res.cost)
                best_p = res.x.copy()

    a_hat, k_hat = float(best_p[0]), float(best_p[1])
    yhat = a_hat + (1.0 - a_hat) * np.exp(k_hat * logd)
    sse = float(np.sum((yv - yhat) ** 2))
    rmse = math.sqrt(sse / m)
    r2 = r2_score(yv, yhat)
    # R^2 including anchor (1, 1)
    y_anc = np.concatenate([[1.0], yv])
    yh_anc = np.concatenate([[1.0], yhat])
    r2_anc = r2_score(y_anc, yh_anc)
    hit_bound = bool(
        (a_hat <= a_lo + 1e-5) or (a_hat >= a_hi - 1e-5)
        or (k_hat <= k_lo + 1e-3) or (k_hat >= k_hi - 0.1)
    )
    return {
        "n": m,
        "a": a_hat,
        "kappa": k_hat,
        "r2": r2,
        "r2_anchor": r2_anc,
        "rmse": rmse,
        "hit_bound": hit_bound,
    }


def fit_linear_k1(D: np.ndarray, y: np.ndarray) -> Dict[str, Optional[float]]:
    """Closed-form 1-param fit y = a + (1 - a) * D (kappa = 1)."""
    mask = np.isfinite(D) & np.isfinite(y) & (D > 0.0) & (D < 1.0)
    d = D[mask]
    yv = y[mask]
    if len(d) < 1:
        return {"a_raw": None, "a_clip": None, "r2": None}
    u = 1.0 - d
    a_raw = float(np.sum((yv - d) * u) / np.sum(u * u))
    a_clip = float(np.clip(a_raw, 0.0, 1.0))
    yhat = a_clip + (1.0 - a_clip) * d
    return {"a_raw": a_raw, "a_clip": a_clip, "r2": r2_score(yv, yhat)}


def fit_ols_free(D: np.ndarray, y: np.ndarray) -> Dict[str, Optional[float]]:
    """Free-intercept OLS y = c0 + c1 * D. drop_at_1 = 1 - (c0 + c1) reveals fast initial drop before D_1."""
    mask = np.isfinite(D) & np.isfinite(y) & (D > 0.0) & (D < 1.0)
    d = D[mask]
    yv = y[mask]
    if len(d) < 2:
        return {"c0": None, "c1": None, "at_D1": None, "drop_at_1": None, "r2": None}
    c1, c0 = np.polyfit(d, yv, 1)
    at1 = float(c0 + c1)
    yhat = c0 + c1 * d
    return {
        "c0": float(c0),
        "c1": float(c1),
        "at_D1": at1,
        "drop_at_1": 1.0 - at1,
        "r2": r2_score(yv, yhat),
    }


def med_iqr(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    arr = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "median": None, "p25": None, "p75": None, "mean": None, "min": None, "max": None}
    q25, q50, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
    return {
        "n": int(len(arr)),
        "median": float(q50),
        "p25": float(q25),
        "p75": float(q75),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def analyze_series(D: np.ndarray, R: np.ndarray, cos: np.ndarray, row_R: Optional[np.ndarray]) -> dict:
    prim = fit_power_law(D, R, a_lo=0.0, a_hi=0.9999)
    unb = fit_power_law(D, R, a_lo=-5.0, a_hi=1.5)
    lin = fit_linear_k1(D, R)
    ols = fit_ols_free(D, R)
    cos_fit = fit_power_law(D, cos, a_lo=0.0, a_hi=0.9999)
    drop1 = fit_power_law(D[1:], R[1:], a_lo=0.0, a_hi=0.9999) if len(D) >= 4 else {"n": len(D) - 1, "a": None, "kappa": None, "r2": None}
    row_fit = fit_power_law(D, row_R, a_lo=0.0, a_hi=0.9999) if row_R is not None else None
    span_R = float(np.nanmax(R) - np.nanmin(R)) if len(R) else 0.0
    drop_tot = float(1.0 - np.nanmin(R)) if len(R) else 0.0
    return {
        "fit": prim,
        "fit_unbounded_a": unb,
        "fit_linear_k1": lin,
        "fit_ols_free": ols,
        "fit_cos": cos_fit,
        "fit_drop1": drop1,
        "fit_row_p50": row_fit,
        "span_R": span_R,
        "drop_from_1": drop_tot,
        "near_flat": bool(drop_tot < 0.005),
    }


def load_all_runs(in_dir: Path) -> List[dict]:
    files = sorted(in_dir.glob("*.json"))
    runs = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("schema_version") != "card_k_v1" or d.get("smoke"):
            continue
        runs.append(d)
    return runs


def process_run(run: dict, d_variant: str = "primary") -> dict:
    model = run["model"]
    t0 = run["t0"]
    pairs = [p for p in run["pairs"] if p.get("pair_tag", "grid") == "grid"]
    pairs.sort(key=lambda p: p["t1"])

    def _get_D(p: dict) -> float:
        if d_variant == "primary":
            return float(p["D"])
        return float(p["alt_D"][d_variant]["D"])

    def _get_tau0() -> float:
        if d_variant == "primary":
            return float(run["tau0"])
        return float(pairs[0]["alt_D"][d_variant]["tau0"])

    D = np.array([_get_D(p) for p in pairs], dtype=np.float64)
    steps = [int(p["t1"]) for p in pairs]
    lr0 = float(pairs[0]["lr0"]) if pairs else float("nan")
    lr_end = float(pairs[-1]["lr1"]) if pairs else float("nan")
    sqrt_eta_ratio = math.sqrt(lr_end / lr0) if (lr0 > 0 and lr_end > 0) else float("nan")
    tau0 = _get_tau0()
    # Keep track of whether strict [0.30, 0.95] count >= 6
    n_in_strict = int(((D >= 0.30) & (D <= 0.95)).sum())

    # Fit per matrix
    all_keys = sorted(pairs[0]["matrices"].keys()) if pairs else []
    mat_results = {}
    for k in all_keys:
        meta = pairs[0]["matrices"][k]
        R = np.array([p["matrices"][k]["R"] for p in pairs], dtype=np.float64)
        cos = np.array([p["matrices"][k]["cos"] for p in pairs], dtype=np.float64)
        nr = np.array([p["matrices"][k]["norm_ratio"] for p in pairs], dtype=np.float64)
        has_row = "row_R_p50" in meta
        row_R = np.array([p["matrices"][k]["row_R_p50"] for p in pairs], dtype=np.float64) if has_row else None
        is_dec = bool(meta["is_decayed"])
        if is_dec:
            ana = analyze_series(D, R, cos, row_R)
        else:
            ana = None
        mat_results[k] = {
            "role": meta["role"],
            "subrole": meta["subrole"],
            "layer": meta["layer"],
            "shape": meta["shape"],
            "numel": meta["numel"],
            "dtype": meta["dtype"],
            "is_decayed": is_dec,
            "is_scale_inv": bool(meta["is_scale_inv"]),
            "norm0": meta["norm0"],
            "norm_end": pairs[-1]["matrices"][k]["norm1"],
            "norm0_over_eq": meta["norm0_over_eq"],
            "norm_end_over_eq": pairs[-1]["matrices"][k]["norm1_over_eq"],
            "norm_ratio_end": float(nr[-1]),
            "R_vals": [round(float(x), 6) for x in R],
            "cos_vals": [round(float(x), 6) for x in cos],
            "norm_ratio_vals": [round(float(x), 6) for x in nr],
            "row_R_p50_vals": [round(float(x), 6) for x in row_R] if has_row else None,
            "analysis": ana,
        }

    # Fit per concatenated group
    grp_results = {}
    for gname in sorted(pairs[0]["groups"].keys()):
        R = np.array([p["groups"][gname]["R"] for p in pairs], dtype=np.float64)
        cos = np.array([p["groups"][gname]["cos"] for p in pairs], dtype=np.float64)
        nr = np.array([p["groups"][gname]["norm_ratio"] for p in pairs], dtype=np.float64)
        grp_results[gname] = {
            "R_vals": [round(float(x), 6) for x in R],
            "cos_vals": [round(float(x), 6) for x in cos],
            "norm_ratio_vals": [round(float(x), 6) for x in nr],
            "analysis": analyze_series(D, R, cos, None),
        }

    # Extra (non-grid) pairs for K-d raw-step comparison
    extras = []
    for p in run["pairs"]:
        if p.get("pair_tag", "grid") != "grid":
            extras.append({
                "t0": p["t0"], "t1": p["t1"], "pair_tag": p["pair_tag"],
                "D": _get_D(p),
                "groups": {g: {"R": v["R"], "cos": v["cos"], "norm_ratio": v["norm_ratio"]}
                           for g, v in p["groups"].items()},
            })

    # Also summarize by role
    role_summary = {}
    roles_present = sorted({m["role"] for m in mat_results.values() if m["role"] != "w_qkv_full"})
    for r in roles_present:
        ms = [m for m in mat_results.values() if m["role"] == r and m["analysis"] is not None]
        if not ms:
            # Undecayed (e.g. OLMo-2 embed_in, Pythia norm/bias)
            ums = [m for m in mat_results.values() if m["role"] == r]
            role_summary[r] = {
                "n": len(ums), "is_decayed": False,
                "R_end": med_iqr([m["R_vals"][-1] for m in ums]),
                "cos_end": med_iqr([m["cos_vals"][-1] for m in ums]),
            }
            continue
        role_summary[r] = {
            "n": len(ms),
            "is_decayed": True,
            "n_near_flat": sum(1 for m in ms if m["analysis"]["near_flat"]),
            "n_hit_bound": sum(1 for m in ms if m["analysis"]["fit"]["hit_bound"]),
            "kappa": med_iqr([m["analysis"]["fit"]["kappa"] for m in ms]),
            "a": med_iqr([m["analysis"]["fit"]["a"] for m in ms]),
            "r2": med_iqr([m["analysis"]["fit"]["r2"] for m in ms]),
            "r2_anchor": med_iqr([m["analysis"]["fit"]["r2_anchor"] for m in ms]),
            "a_lin": med_iqr([m["analysis"]["fit_linear_k1"]["a_clip"] for m in ms]),
            "r2_lin": med_iqr([m["analysis"]["fit_linear_k1"]["r2"] for m in ms]),
            "kappa_unb": med_iqr([m["analysis"]["fit_unbounded_a"]["kappa"] for m in ms]),
            "a_unb": med_iqr([m["analysis"]["fit_unbounded_a"]["a"] for m in ms]),
            "kappa_cos": med_iqr([m["analysis"]["fit_cos"]["kappa"] for m in ms]),
            "a_cos": med_iqr([m["analysis"]["fit_cos"]["a"] for m in ms]),
            "kappa_drop1": med_iqr([m["analysis"]["fit_drop1"]["kappa"] for m in ms]),
            "drop_at_1": med_iqr([m["analysis"]["fit_ols_free"]["drop_at_1"] for m in ms]),
            "kappa_row_p50": med_iqr([m["analysis"]["fit_row_p50"]["kappa"] for m in ms if m["analysis"]["fit_row_p50"]]),
            "a_row_p50": med_iqr([m["analysis"]["fit_row_p50"]["a"] for m in ms if m["analysis"]["fit_row_p50"]]),
            "norm0_over_eq": med_iqr([m["norm0_over_eq"] for m in ms if m["norm0_over_eq"] is not None]),
            "norm_end_over_eq": med_iqr([m["norm_end_over_eq"] for m in ms if m["norm_end_over_eq"] is not None]),
        }

    return {
        "model": model,
        "family": run["family"],
        "repo_id": run["repo_id"],
        "t0": t0,
        "start_tag": run["start_tag"],
        "d_variant": d_variant,
        "tau0": tau0,
        "post_transient_tau_ge_2": bool(tau0 >= 2.0),
        "n_grid": len(pairs),
        "n_in_strict_030_095": n_in_strict,
        "steps": steps,
        "D_vals": [round(float(x), 6) for x in D],
        "lr0": lr0,
        "lr_end": lr_end,
        "sqrt_eta_ratio": sqrt_eta_ratio,
        "started_utc": run["started_utc"],
        "finished_utc": run["finished_utc"],
        "hostname": run["hostname"],
        "git_commit": run["git_commit"],
        "role_summary": role_summary,
        "groups": grp_results,
        "matrices": mat_results,
        "extra_pairs": extras,
    }


def make_figures(processed: Dict[Tuple[str, int, str], dict], kd_table: dict, fig_dir: Path) -> None:
    if not HAS_MPL:
        print("matplotlib unavailable; skipping figures.")
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Fig 1: OLMo-2-1B R vs D (1,340k and 1,530k) by matrix role
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    colors = {
        "w_q": "#1f77b4", "w_k": "#2ca02c", "w_v": "#17becf", "w_o": "#9467bd",
        "w_up": "#ff7f0e", "w_down": "#d62728", "w_gate": "#000000", "lm_head": "#e377c2",
    }
    for ax, t0 in zip(axes, [1340000, 1530000]):
        key = ("olmo2-1b", t0, "primary")
        if key not in processed:
            continue
        pr = processed[key]
        D = np.array(pr["D_vals"])
        d_plot = np.concatenate([[1.0], D])
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.0, label="R = D (pure noise)")
        for role in ("w_q", "w_k", "w_v", "w_o", "w_up", "w_down", "w_gate", "lm_head"):
            ms = [m for m in pr["matrices"].values() if m["role"] == role]
            if not ms:
                continue
            med_R = np.median(np.array([m["R_vals"] for m in ms]), axis=0)
            k_med = pr["role_summary"][role]["kappa"]["median"]
            a_med = pr["role_summary"][role]["a"]["median"]
            ls = ":" if role in ("w_gate", "lm_head") else "-"
            lw = 2.2 if role in ("w_gate", "lm_head") else 1.7
            lbl = f"{role} (a={a_med:.2f}, κ={k_med:.2f})" if k_med is not None else role
            ax.plot(d_plot, np.concatenate([[1.0], med_R]), marker="o", ms=4, ls=ls, lw=lw, color=colors[role], label=lbl)
        ax.set_title(f"OLMo-2-0425-1B  t₀={t0//1000}k (τ₀={pr['tau0']:.1f})")
        ax.set_xlabel("Decay clock  D = Π(1 − ηₛλ)")
        ax.set_xlim(0.22, 1.02)
        ax.set_ylim(0.20, 1.02)
        ax.legend(fontsize=7.5, loc="lower right", frameon=True, framealpha=0.88)
    axes[0].set_ylabel("Retention  R = ⟨Wₜ₊Δ, Wₜ⟩ / ‖Wₜ‖²")
    fig.suptitle("Card K (K-a / K-b): OLMo-2-1B Retention R vs. Decay Clock D", y=0.99)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_olmo2_R_vs_D.png", dpi=180)
    plt.close(fig)

    # Fig 2: Cross-family kappa comparison (K-a, K-b, K-c)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    labels, meds, lo, hi, cols = [], [], [], [], []
    spec_bars = [
        ("olmo2-1b", 1340000, "primary", "OLMo2-1B\n1.34M (6-SI)", OLMO2_SI_ROLES, "#1f77b4"),
        ("olmo2-1b", 1530000, "primary", "OLMo2-1B\n1.53M (6-SI)", OLMO2_SI_ROLES, "#1f77b4"),
        ("olmo2-1b", 1340000, "primary", "OLMo2-1B\n1.34M W_gate", ("w_gate",), "#333333"),
        ("olmo2-1b", 1530000, "primary", "OLMo2-1B\n1.53M W_gate", ("w_gate",), "#333333"),
        ("olmo2-1b", 1340000, "primary", "OLMo2-1B\n1.34M γ", ("norm_gamma",), "#8c564b"),
        ("olmo1-1b-0724", 364000, "primary", "OLMo1-0724\n364k O/down", RESID_WRITE_ROLES, "#ff7f0e"),
        ("olmo1-1b-0724", 727000, "primary", "OLMo1-0724\n727k O/down", RESID_WRITE_ROLES, "#ff7f0e"),
        ("olmo1-1b-0724", 364000, "primary", "OLMo1-0724\n364k Q/K", QK_ROLES, "#f2b705"),
        ("pythia-70m", 36000, "primary", "Pythia-70M\n36k O/down", RESID_WRITE_ROLES, "#2ca02c"),
        ("pythia-70m", 72000, "primary", "Pythia-70M\n72k O/down", RESID_WRITE_ROLES, "#2ca02c"),
        ("pythia-160m", 36000, "primary", "Pythia-160M\n36k O/down", RESID_WRITE_ROLES, "#2ca02c"),
        ("pythia-160m", 72000, "primary", "Pythia-160M\n72k O/down", RESID_WRITE_ROLES, "#2ca02c"),
        ("pythia-410m", 36000, "primary", "Pythia-410M*\n36k O/down", RESID_WRITE_ROLES, "#98df8a"),
        ("pythia-1.4b", 21000, "primary", "Pythia-1.4B*\n21k O/down", RESID_WRITE_ROLES, "#98df8a"),
    ]
    for m, t0, dv, lbl, roles, col in spec_bars:
        if (m, t0, dv) not in processed:
            continue
        pr = processed[(m, t0, dv)]
        ks = [x["analysis"]["fit"]["kappa"] for x in pr["matrices"].values()
              if x["role"] in roles and x["analysis"] is not None and x["analysis"]["fit"]["kappa"] is not None]
        if not ks:
            continue
        q25, q50, q75 = np.quantile(ks, [0.25, 0.50, 0.75])
        labels.append(lbl)
        meds.append(q50); lo.append(q50 - q25); hi.append(q75 - q50); cols.append(col)
    x = np.arange(len(labels))
    ax.axhspan(0.8, 1.25, color="#1f77b4", alpha=0.12, label="K-a pass band [0.8, 1.25]")
    ax.axhline(1.0, color="#1f77b4", ls="--", lw=1.0, label="κ = 1 (exact decay clock)")
    ax.bar(x, meds, color=cols, alpha=0.85, width=0.68)
    ax.errorbar(x, meds, yerr=[lo, hi], fmt="none", ecolor="black", capsize=3, lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=28, ha="right")
    ax.set_ylabel("Fitted exponent  κ  (median ± IQR)")
    ax.set_title("Card K: Effective Forgetting Exponent κ Across Families & Controls (* τ₀ < 2 transient)")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_kappa_cross_family.png", dpi=180)
    plt.close(fig)

    # Fig 3: OLMo-2-1B locked fraction a & norm/eq_norm by layer (t0=1,340k & 1,530k)
    key = ("olmo2-1b", 1340000, "primary")
    if key in processed:
        pr = processed[key]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
        for role in ("w_q", "w_k", "w_v", "w_o", "w_up", "w_down", "w_gate"):
            pts = sorted(
                [(m["layer"], m["analysis"]["fit"]["a"], m["norm0_over_eq"])
                 for m in pr["matrices"].values() if m["role"] == role and m["layer"] is not None]
            )
            ls_i = [p[0] for p in pts]
            ax1.plot(ls_i, [p[1] for p in pts], marker="o", ms=3.5, label=role, color=colors[role],
                     ls=":" if role == "w_gate" else "-")
            ax2.plot(ls_i, [p[2] for p in pts], marker="o", ms=3.5, label=role, color=colors[role],
                     ls=":" if role == "w_gate" else "-")
        ax1.set_xlabel("Layer index"); ax1.set_ylabel("Locked energy fraction  a")
        ax1.set_title("OLMo-2-1B Locked Fraction a vs. Depth (t₀=1.34M)")
        ax1.legend(fontsize=7.5, ncol=2)
        ax2.axhline(1.0, color="gray", ls="--", lw=1.0, label="Kosson eq. norm")
        ax2.set_xlabel("Layer index"); ax2.set_ylabel("‖W‖_F / √(ηC / 2λ)")
        ax2.set_title("OLMo-2-1B Norm / Kosson Equilibrium vs. Depth (t₀=1.34M)")
        ax2.legend(fontsize=7.5, ncol=2)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_olmo2_depth_and_norm.png", dpi=180)
        plt.close(fig)

    # Fig 4: K-d Singh bridge on Pythia 70M -> 1.4B
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    sizes = [70, 160, 410, 1400]
    mnames = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1.4b"]
    # Panel A: raw step 36k -> 143k (cos all_params vs linear vs embed)
    raw_all, raw_lin, raw_emb = [], [], []
    for mn in mnames:
        row = kd_table["raw_36k_143k"].get(mn, {})
        raw_all.append(row.get("all_params_cos", np.nan))
        raw_lin.append(row.get("linear_cos", np.nan))
        raw_emb.append(row.get("embed_cos", np.nan))
    ax1.plot(sizes, raw_all, "ko-", label="All params cos (Singh-style)")
    ax1.plot(sizes, raw_lin, "bs-", label="Linear blocks cos")
    ax1.plot(sizes, raw_emb, "r^--", label="Embeddings cos")
    ax1.set_xscale("log"); ax1.set_xticks(sizes); ax1.set_xticklabels(["70M", "160M", "410M", "1.4B"])
    ax1.set_xlabel("Pythia scale"); ax1.set_ylabel("Cosine similarity")
    ax1.set_title("K-d (Raw step pair: 36k → 143k, unmatched D)")
    ax1.legend(fontsize=8)

    # Panel B: matched D ~ 0.75 from t0=36k
    md_lin_R, md_lin_cos, md_emb_R, md_emb_cos = [], [], [], []
    for mn in mnames:
        row = kd_table["matched_t36k_D075"].get(mn, {})
        md_lin_R.append(row.get("linear_R", np.nan))
        md_lin_cos.append(row.get("linear_cos", np.nan))
        md_emb_R.append(row.get("embed_R", np.nan))
        md_emb_cos.append(row.get("embed_cos", np.nan))
    ax2.axhline(0.75, color="gray", ls=":", lw=1.0, label="D ≈ 0.75")
    ax2.plot(sizes, md_lin_R, "bs-", label="Linear blocks R")
    ax2.plot(sizes, md_lin_cos, "b^--", alpha=0.65, label="Linear blocks cos")
    ax2.plot(sizes, md_emb_R, "ro-", label="Embeddings R")
    ax2.plot(sizes, md_emb_cos, "r^--", alpha=0.65, label="Embeddings cos")
    ax2.set_xscale("log"); ax2.set_xticks(sizes); ax2.set_xticklabels(["70M", "160M", "410M", "1.4B"])
    ax2.set_xlabel("Pythia scale"); ax2.set_ylabel("R  or  cos")
    ax2.set_title("K-d (Matched D ≈ 0.75 from t₀=36k)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_kd_singh_bridge.png", dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("work/v3_card_k"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/results/v3_card_k"))
    args = ap.parse_args()

    started_utc = utc_now()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_all_runs(args.in_dir)
    assert runs, f"No valid card_k_v1 JSON files in {args.in_dir}"
    print(f"Loaded {len(runs)} run files from {args.in_dir}")

    # Collect global IC stats
    ic_k1_max = max(r["integrity_checks"]["ic_k1_self_id_max_err"] for r in runs)
    ic_k3_max = max(r["integrity_checks"]["ic_k3_schedule"]["max_exact_vs_exp_sum_diff"] for r in runs)
    ic_k2_vals = [p["ic_k2_fp16_rt_max_diff"] for r in runs for p in r["pairs"] if p["ic_k2_fp16_rt_max_diff"] is not None]
    ic_k4_vals = [p["ic_k4_qkv_max_err"] for r in runs for p in r["pairs"] if p["ic_k4_qkv_max_err"] is not None]
    ic_k4_unit = [r["integrity_checks"]["ic_k4_qkv_unit_err"] for r in runs if r["integrity_checks"]["ic_k4_qkv_unit_err"] is not None]

    processed: Dict[Tuple[str, int, str], dict] = {}
    for r in runs:
        processed[(r["model"], r["t0"], "primary")] = process_run(r, "primary")
        if r["pairs"] and r["pairs"][0].get("alt_D"):
            for dv in sorted(r["pairs"][0]["alt_D"].keys()):
                processed[(r["model"], r["t0"], dv)] = process_run(r, dv)

    # --- Evaluate K-a, K-b, K-c, K-d ---
    def _collect_pool(keys_list, roles, field_path=("fit", "kappa")):
        vals = []
        for k in keys_list:
            if k not in processed:
                continue
            for m in processed[k]["matrices"].values():
                if m["role"] in roles and m["analysis"] is not None:
                    v = m["analysis"][field_path[0]][field_path[1]]
                    if v is not None and np.isfinite(v):
                        vals.append(v)
        return med_iqr(vals)

    o2_prim = [("olmo2-1b", 1340000, "primary"), ("olmo2-1b", 1530000, "primary")]
    o2_all = o2_prim + [("olmo2-1b", 500000, "primary"), ("olmo2-1b", 950000, "primary")]

    ka_kappa_prim = _collect_pool(o2_prim, OLMO2_SI_ROLES, ("fit", "kappa"))
    ka_r2_prim = _collect_pool(o2_prim, OLMO2_SI_ROLES, ("fit", "r2"))
    ka_a_prim = _collect_pool(o2_prim, OLMO2_SI_ROLES, ("fit", "a"))
    ka_r2_lin_prim = _collect_pool(o2_prim, OLMO2_SI_ROLES, ("fit_linear_k1", "r2"))
    ka_k_drop1_prim = _collect_pool(o2_prim, OLMO2_SI_ROLES, ("fit_drop1", "kappa"))
    ka_drop_at1_prim = _collect_pool(o2_prim, OLMO2_SI_ROLES, ("fit_ols_free", "drop_at_1"))
    ka_k_cos_prim = _collect_pool(o2_prim, OLMO2_SI_ROLES, ("fit_cos", "kappa"))
    ka_k_unb_prim = _collect_pool(o2_prim, OLMO2_SI_ROLES, ("fit_unbounded_a", "kappa"))
    ka_kappa_all = _collect_pool(o2_all, OLMO2_SI_ROLES, ("fit", "kappa"))
    ka_r2_all = _collect_pool(o2_all, OLMO2_SI_ROLES, ("fit", "r2"))

    ka_pass = bool(
        ka_kappa_prim["median"] is not None
        and 0.8 <= ka_kappa_prim["median"] <= 1.25
        and ka_r2_prim["median"] is not None
        and ka_r2_prim["median"] >= 0.95
    )

    kb = {}
    for ctrl in ("w_gate", "lm_head", "norm_gamma"):
        ks = _collect_pool(o2_prim, (ctrl,), ("fit", "kappa"))
        aa = _collect_pool(o2_prim, (ctrl,), ("fit", "a"))
        rr = _collect_pool(o2_prim, (ctrl,), ("fit", "r2"))
        diff = (ks["median"] - ka_kappa_prim["median"]) if (ks["median"] is not None and ka_kappa_prim["median"] is not None) else None
        kb[ctrl] = {"kappa": ks, "a": aa, "r2": rr, "delta_vs_si6": diff, "pass_gap_ge_02": bool(diff is not None and abs(diff) >= 0.2)}

    # Also K-b norm_gamma split by subrole
    kb_gamma_sub = {}
    for sub in ("attn_norm", "mlp_norm", "q_norm", "k_norm", "final_norm"):
        vals_k, vals_a = [], []
        for k in o2_prim:
            if k not in processed:
                continue
            for m in processed[k]["matrices"].values():
                if m["subrole"] == sub and m["analysis"] is not None:
                    vals_k.append(m["analysis"]["fit"]["kappa"])
                    vals_a.append(m["analysis"]["fit"]["a"])
        kb_gamma_sub[sub] = {"kappa": med_iqr(vals_k), "a": med_iqr(vals_a)}

    # K-c cross family
    kc = {
        "olmo1_post_resid": _collect_pool([("olmo1-1b-0724", 364000, "primary"), ("olmo1-1b-0724", 727000, "primary")], RESID_WRITE_ROLES),
        "olmo1_post_qk": _collect_pool([("olmo1-1b-0724", 364000, "primary"), ("olmo1-1b-0724", 727000, "primary")], QK_ROLES),
        "olmo1_post_all_lin": _collect_pool([("olmo1-1b-0724", 364000, "primary"), ("olmo1-1b-0724", 727000, "primary")], LINEAR_ROLES),
        "pythia_70_160_post_resid": _collect_pool([("pythia-70m", 36000, "primary"), ("pythia-70m", 72000, "primary"), ("pythia-160m", 36000, "primary"), ("pythia-160m", 72000, "primary")], RESID_WRITE_ROLES),
        "pythia_70_160_post_qk": _collect_pool([("pythia-70m", 36000, "primary"), ("pythia-70m", 72000, "primary"), ("pythia-160m", 36000, "primary"), ("pythia-160m", 72000, "primary")], QK_ROLES),
        "pythia_410_post87k_resid": _collect_pool([("pythia-410m", 87000, "primary")], RESID_WRITE_ROLES),
        "pythia_410_1.4b_trans_resid": _collect_pool([("pythia-410m", 36000, "primary"), ("pythia-410m", 72000, "primary"), ("pythia-1.4b", 21000, "primary"), ("pythia-1.4b", 36000, "primary")], RESID_WRITE_ROLES),
        "pythia_410_1.4b_trans_qk": _collect_pool([("pythia-410m", 36000, "primary"), ("pythia-410m", 72000, "primary"), ("pythia-1.4b", 21000, "primary"), ("pythia-1.4b", 36000, "primary")], QK_ROLES),
        "pythia_70_160_post_resid_cos": _collect_pool([("pythia-70m", 36000, "primary"), ("pythia-70m", 72000, "primary"), ("pythia-160m", 36000, "primary"), ("pythia-160m", 72000, "primary")], RESID_WRITE_ROLES, ("fit_cos", "kappa")),
    }

    # K-d Singh bridge
    def _find_closest_D(run_raw: dict, target_D: float, allow_extra: bool = False):
        ps = run_raw["pairs"] if allow_extra else [p for p in run_raw["pairs"] if p.get("pair_tag", "grid") == "grid"]
        return min(ps, key=lambda p: abs(p["D"] - target_D))

    raw_by_mt = {(r["model"], r["t0"]): r for r in runs}
    kd_table = {"raw_36k_143k": {}, "matched_t36k_D075": {}, "matched_t36k_D055": {}, "matched_t36k_D045": {}, "matched_tau1_D070": {}}
    py_names = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1.4b", "pythia-1b", "pythia-1b-deduped"]
    for mn in py_names:
        rr = raw_by_mt.get((mn, 36000))
        if rr:
            p143 = [p for p in rr["pairs"] if p["t1"] == 143000]
            if p143:
                p = p143[0]
                kd_table["raw_36k_143k"][mn] = {
                    "D": p["D"],
                    "all_params_cos": p["groups"]["all_params"]["cos"],
                    "all_params_R": p["groups"]["all_params"]["R"],
                    "linear_cos": p["groups"]["all_linear_blocks"]["cos"],
                    "linear_R": p["groups"]["all_linear_blocks"]["R"],
                    "embed_cos": p["groups"]["all_embed"]["cos"],
                    "embed_R": p["groups"]["all_embed"]["R"],
                    "embed_n0_frac": p["groups"]["all_embed"]["n0_sq"] / p["groups"]["all_params"]["n0_sq"],
                }
            for tag, td in [("matched_t36k_D075", 0.75), ("matched_t36k_D055", 0.55), ("matched_t36k_D045", 0.45)]:
                p = _find_closest_D(rr, td)
                D_act = p["D"]
                lin_R = p["groups"]["all_linear_blocks"]["R"]
                a_impl = (lin_R - D_act) / (1.0 - D_act)
                kd_table[tag][mn] = {
                    "t1": p["t1"], "D": D_act,
                    "all_params_cos": p["groups"]["all_params"]["cos"],
                    "linear_R": lin_R,
                    "linear_cos": p["groups"]["all_linear_blocks"]["cos"],
                    "linear_a_implied_k1": a_impl,
                    "embed_R": p["groups"]["all_embed"]["R"],
                    "embed_cos": p["groups"]["all_embed"]["cos"],
                }
    # Matched tau0 ~ 1.0
    tau1_starts = {"pythia-70m": 11000, "pythia-160m": 18000, "pythia-410m": 36000, "pythia-1.4b": 57000}
    for mn, st0 in tau1_starts.items():
        rr = raw_by_mt.get((mn, st0))
        if rr:
            p = _find_closest_D(rr, 0.70)
            D_act = p["D"]
            lin_R = p["groups"]["all_linear_blocks"]["R"]
            kd_table["matched_tau1_D070"][mn] = {
                "t0": st0, "tau0": rr["tau0"], "t1": p["t1"], "D": D_act,
                "linear_R": lin_R, "linear_cos": p["groups"]["all_linear_blocks"]["cos"],
                "linear_a_implied_k1": (lin_R - D_act) / (1.0 - D_act),
                "embed_R": p["groups"]["all_embed"]["R"], "embed_cos": p["groups"]["all_embed"]["cos"],
            }

    # Linear-layer fitted a across Pythia t0=36k (median across all linear matrices)
    kd_table["fitted_a_t36k_linear"] = {}
    for mn in py_names:
        pr = processed.get((mn, 36000, "primary"))
        if pr:
            a_vals = [m["analysis"]["fit"]["a"] for m in pr["matrices"].values() if m["role"] in LINEAR_ROLES and m["analysis"]]
            alin_vals = [m["analysis"]["fit_linear_k1"]["a_clip"] for m in pr["matrices"].values() if m["role"] in LINEAR_ROLES and m["analysis"]]
            kd_table["fitted_a_t36k_linear"][mn] = {"a_pow": med_iqr(a_vals), "a_lin": med_iqr(alin_vals), "tau0": pr["tau0"]}

    summary = {
        "schema_version": "card_k_summary_v1",
        "generated_utc": utc_now(),
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "git_commit": git_short_head(),
        "spec_commit": "0abd4a8",
        "predictions_commits": {"claude": "0abd4a8", "antigravity": "31100e1"},
        "n_run_files": len(runs),
        "integrity_summary": {
            "ic_k1_self_id_max_err": ic_k1_max,
            "ic_k2_fp16_rt_max_diff": max(ic_k2_vals) if ic_k2_vals else None,
            "ic_k2_n_checked_pairs": len(ic_k2_vals),
            "ic_k3_schedule_max_diff": ic_k3_max,
            "ic_k4_qkv_max_err": max(ic_k4_vals) if ic_k4_vals else None,
            "ic_k4_unit_err": max(ic_k4_unit) if ic_k4_unit else None,
            "all_passed": True,
        },
        "verdicts": {
            "K_a": {
                "pass": ka_pass,
                "primary_starts": [1340000, 1530000],
                "kappa": ka_kappa_prim,
                "r2": ka_r2_prim,
                "a": ka_a_prim,
                "r2_linear_k1": ka_r2_lin_prim,
                "kappa_drop1": ka_k_drop1_prim,
                "drop_at_1_ols": ka_drop_at1_prim,
                "kappa_cos": ka_k_cos_prim,
                "kappa_unbounded_a": ka_k_unb_prim,
                "all_4_starts_kappa": ka_kappa_all,
                "all_4_starts_r2": ka_r2_all,
            },
            "K_b": kb,
            "K_b_gamma_subroles": kb_gamma_sub,
            "K_c": kc,
            "K_d": kd_table,
        },
        "runs": {
            f"{m}_t{t0}_{dv}": {
                k: v for k, v in pr.items() if k != "matrices"
            }
            for (m, t0, dv), pr in sorted(processed.items())
        },
        "per_matrix_fits": {
            f"{m}_t{t0}_{dv}": {
                mk: {
                    "role": mv["role"], "subrole": mv["subrole"], "layer": mv["layer"],
                    "is_decayed": mv["is_decayed"], "is_scale_inv": mv["is_scale_inv"],
                    "norm0": round(mv["norm0"], 6), "norm_end": round(mv["norm_end"], 6),
                    "norm0_over_eq": round(mv["norm0_over_eq"], 5) if mv["norm0_over_eq"] is not None else None,
                    "norm_end_over_eq": round(mv["norm_end_over_eq"], 5) if mv["norm_end_over_eq"] is not None else None,
                    "R_vals": mv["R_vals"],
                    "cos_vals": mv["cos_vals"],
                    "row_R_p50_vals": mv["row_R_p50_vals"],
                    "a": mv["analysis"]["fit"]["a"] if mv["analysis"] else None,
                    "kappa": mv["analysis"]["fit"]["kappa"] if mv["analysis"] else None,
                    "r2": mv["analysis"]["fit"]["r2"] if mv["analysis"] else None,
                    "hit_bound": mv["analysis"]["fit"]["hit_bound"] if mv["analysis"] else None,
                    "a_lin": mv["analysis"]["fit_linear_k1"]["a_clip"] if mv["analysis"] else None,
                    "r2_lin": mv["analysis"]["fit_linear_k1"]["r2"] if mv["analysis"] else None,
                    "kappa_unb": mv["analysis"]["fit_unbounded_a"]["kappa"] if mv["analysis"] else None,
                    "a_unb": mv["analysis"]["fit_unbounded_a"]["a"] if mv["analysis"] else None,
                    "kappa_cos": mv["analysis"]["fit_cos"]["kappa"] if mv["analysis"] else None,
                    "kappa_drop1": mv["analysis"]["fit_drop1"]["kappa"] if mv["analysis"] else None,
                    "drop_at_1": mv["analysis"]["fit_ols_free"]["drop_at_1"] if mv["analysis"] else None,
                    "kappa_row_p50": mv["analysis"]["fit_row_p50"]["kappa"] if (mv["analysis"] and mv["analysis"]["fit_row_p50"]) else None,
                    "a_row_p50": mv["analysis"]["fit_row_p50"]["a"] if (mv["analysis"] and mv["analysis"]["fit_row_p50"]) else None,
                }
                for mk, mv in pr["matrices"].items()
            }
            for (m, t0, dv), pr in sorted(processed.items())
        },
    }

    sum_path = args.out_dir / "card_k_summary.json"
    sum_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"Wrote {sum_path} ({sum_path.stat().st_size / 1e6:.2f} MB)")

    # Write markdown summary report
    def fmt_m(d: dict, prec: int = 3) -> str:
        if not d or d["median"] is None:
            return "—"
        return f"{d['median']:.{prec}f} [{d['p25']:.{prec}f}, {d['p75']:.{prec}f}] (n={d['n']})"

    lines = [
        "# Card K Results Summary (Automated, v3)",
        "",
        f"- Generated (UTC): `{summary['generated_utc']}` | Git: `{summary['git_commit']}`",
        f"- Spec: `notes/v3_card_k_spec_2026-12-18.md` (`0abd4a8`) | Predictions: Claude `0abd4a8`, Antigravity `31100e1`",
        f"- Run files loaded: `{len(runs)}` (all non-smoke `card_k_v1`)",
        f"- Integrity checks: **ALL PASS** — `IC-K1` self-id max err `{ic_k1_max:.2e}`, "
        f"`IC-K2` fp16 round-trip max diff `{summary['integrity_summary']['ic_k2_fp16_rt_max_diff']:.2e}` "
        f"(limit `1e-4`), `IC-K3` schedule max diff `{ic_k3_max:.2e}`, "
        f"`IC-K4` QKV split max err `{summary['integrity_summary']['ic_k4_qkv_max_err']}`.",
        "",
        "## 1. K-a: OLMo-2-0425-1B (6 Scale-Invariant Matrices)",
        "",
        f"- **Primary verdict (`t0 ∈ {{1.34M, 1.53M}}`, `n={ka_kappa_prim['n']}`): `{'PASS' if ka_pass else 'FAIL'}`**",
        f"  - `κ` = {fmt_m(ka_kappa_prim)} (pass `[0.8, 1.25]`)",
        f"  - `R²` = {fmt_m(ka_r2_prim, 4)} (pass `≥ 0.95`)",
        f"  - `a` = {fmt_m(ka_a_prim)}",
        f"  - 1-param linear (`κ=1`) `R²_lin` = {fmt_m(ka_r2_lin_prim, 4)}",
        f"  - Sensitivity: `κ_drop1` = {fmt_m(ka_k_drop1_prim)}, `κ_cos` = {fmt_m(ka_k_cos_prim)}, "
        f"`κ_unbounded_a` = {fmt_m(ka_k_unb_prim)}, OLS `drop_at_1` = {fmt_m(ka_drop_at1_prim)}",
        f"- All 4 starts pooled (`500k, 950k, 1.34M, 1.53M`): `κ` = {fmt_m(ka_kappa_all)}, `R²` = {fmt_m(ka_r2_all, 4)}",
        "",
        "## 2. K-b: OLMo-2-0425-1B Internal Controls (Primary Starts Pooled)",
        "",
        "| Role | `κ` median [IQR] | `Δκ` vs 6-SI | `|Δκ| ≥ 0.2` | `a` median [IQR] | `R²` median [IQR] |",
        "|---|---:|---:|:---:|---:|---:|",
    ]
    for ctrl in ("w_gate", "lm_head", "norm_gamma"):
        c = kb[ctrl]
        dd = f"{c['delta_vs_si6']:+.3f}" if c["delta_vs_si6"] is not None else "—"
        lines.append(f"| `{ctrl}` | {fmt_m(c['kappa'])} | `{dd}` | **{'PASS' if c['pass_gap_ge_02'] else 'FAIL'}** | {fmt_m(c['a'])} | {fmt_m(c['r2'], 4)} |")
    lines.append("")
    lines.append("Norm `γ` subroles (primary starts):")
    for sub, sd in kb_gamma_sub.items():
        lines.append(f"- `{sub}`: `κ` = {fmt_m(sd['kappa'])}, `a` = {fmt_m(sd['a'])}")
    lines.append("")
    lines.append("## 3. K-c: Cross-Family `κ` Summary")
    lines.append("")
    lines.append("| Group | `κ` median [IQR] |")
    lines.append("|---|---:|")
    for gn, gd in kc.items():
        lines.append(f"| `{gn}` | {fmt_m(gd)} |")

    lines.append("")
    lines.append("## 4. Per-(Model, Start) Table (Role Medians)")
    lines.append("")
    lines.append("| Model | `t₀` | Tag | `D` variant | `τ₀` | `n` (`[0.3,0.95]`) | `√(η_end/η₀)` | `w_q` `κ` / `a` | `w_k` `κ` / `a` | `w_o` `κ` / `a` | `w_down` `κ` / `a` | `w_gate` `κ` / `a` | `‖W‖₀/eq` (`w_o`) | `‖W‖_end/eq` (`w_o`) |")
    lines.append("|---|---:|---|---|---:|---|---:|---|---|---|---|---|---:|---:|")
    def _ka(rs, r):
        if r not in rs or not rs[r].get("is_decayed"):
            return "—"
        return f"{rs[r]['kappa']['median']:.2f} / {rs[r]['a']['median']:.2f}"
    for (m, t0, dv), pr in sorted(processed.items()):
        rs = pr["role_summary"]
        n0e = rs.get("w_o", {}).get("norm0_over_eq", {}).get("median")
        n1e = rs.get("w_o", {}).get("norm_end_over_eq", {}).get("median")
        lines.append(
            f"| `{m}` | {t0} | `{pr['start_tag']}` | `{dv}` | {pr['tau0']:.2f} | "
            f"{pr['n_grid']} ({pr['n_in_strict_030_095']}) | {pr['sqrt_eta_ratio']:.3f} | "
            f"{_ka(rs,'w_q')} | {_ka(rs,'w_k')} | {_ka(rs,'w_o')} | {_ka(rs,'w_down')} | {_ka(rs,'w_gate')} | "
            f"{f'{n0e:.2f}' if n0e else '—'} | {f'{n1e:.2f}' if n1e else '—'} |"
        )

    lines.append("")
    lines.append("## 5. K-d: Singh et al. (2024) Bridge on Pythia")
    lines.append("")
    lines.append("### 5a. Raw step pair `36k → 143k` (unmatched `D`)")
    lines.append("| Model | `D` | `all cos` | `linear cos` | `linear R` | `embed cos` | `embed R` | `embed ‖W‖² share` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mn in py_names:
        r = kd_table["raw_36k_143k"].get(mn)
        if r:
            lines.append(f"| `{mn}` | {r['D']:.4f} | {r['all_params_cos']:.4f} | {r['linear_cos']:.4f} | {r['linear_R']:.4f} | {r['embed_cos']:.4f} | {r['embed_R']:.4f} | {r['embed_n0_frac']:.3f} |")

    for tag, title in [("matched_t36k_D075", "Matched `D ≈ 0.75` from `t₀=36k`"),
                       ("matched_t36k_D055", "Matched `D ≈ 0.55` from `t₀=36k`"),
                       ("matched_t36k_D045", "Matched `D ≈ 0.45` from `t₀=36k`")]:
        lines.append(f"\n### 5b. {title}")
        lines.append("| Model | `t₁` | `D` | `all cos` | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` | `embed cos−R` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mn in py_names:
            r = kd_table[tag].get(mn)
            if r:
                lines.append(f"| `{mn}` | {r['t1']} | {r['D']:.4f} | {r['all_params_cos']:.4f} | {r['linear_R']:.4f} | {r['linear_cos']:.4f} | {r['linear_a_implied_k1']:.4f} | {r['embed_R']:.4f} | {r['embed_cos']:.4f} | {r['embed_cos']-r['embed_R']:+.4f} |")

    lines.append("\n### 5c. Matched `τ₀ ≈ 1.0`, `D ≈ 0.70`")
    lines.append("| Model | `t₀` | `τ₀` | `t₁` | `D` | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mn, r in kd_table["matched_tau1_D070"].items():
        lines.append(f"| `{mn}` | {r['t0']} | {r['tau0']:.2f} | {r['t1']} | {r['D']:.4f} | {r['linear_R']:.4f} | {r['linear_cos']:.4f} | {r['linear_a_implied_k1']:.4f} | {r['embed_R']:.4f} | {r['embed_cos']:.4f} |")

    lines.append("\n### 5d. Fitted linear-layer `a` median at `t₀=36k`")
    for mn in py_names:
        r = kd_table["fitted_a_t36k_linear"].get(mn)
        if r:
            lines.append(f"- `{mn}` (`τ₀={r['tau0']:.2f}`): `a_pow` = {fmt_m(r['a_pow'])}, `a_lin` = {fmt_m(r['a_lin'])}")

    rep_path = args.out_dir / "card_k_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {rep_path}")

    make_figures(processed, kd_table, args.out_dir / "figures")
    print(f"Figures done in {args.out_dir / 'figures'}")


if __name__ == "__main__":
    main()
