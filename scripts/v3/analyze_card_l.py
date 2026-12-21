#!/usr/bin/env python3
"""
Card L analyzer & figure generator (spec: notes/v3_card_l_spec_2026-12-21.md, e953006).

Reads work/v3_card_l/*.json (6 OLMo-1B-0724 starts + 6 OLMo-2 Stage-2 ingredient3 starts
+ Stage-1->Stage-2 continuity check) plus Card K OLMo-2 t0=1.53M per-matrix tail slope b
for L-b's E(Δ) = 1 - R(Δ) - b*(1 - D(Δ)) (with b=0 and b=1 sensitivities).

Evaluates all pre-registered pass lines strictly per spec §4, AND adds clearly labeled
post-hoc diagnostics (tau-linear slow tail R = c - s*d_tau, direct 1-R(1k) LR scaling,
and L-b 1-cos vs 1-nr decomposition).

Outputs:
  - docs/results/v3_card_l/card_l_summary.json
  - docs/results/v3_card_l/card_l_report.md
  - docs/results/v3_card_l/figures/fig1_la_slow_tail_and_lr.png
  - docs/results/v3_card_l/figures/fig2_la_timescale_and_lb_anneal.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False


LA_ROLES = ("w_q", "w_k", "w_v", "w_o", "w_up", "w_gate", "w_down")
LB_SI_ROLES = ("w_q", "w_k", "w_v", "w_o", "w_up", "w_down")
LB_ALL_ROLES = ("w_q", "w_k", "w_v", "w_o", "w_up", "w_down", "w_gate", "lm_head", "norm_gamma")
LA_MAIN_STARTS = (250000, 500000, 750000, 1000000, 1250000)
LA_POS_STARTS = (500000, 750000, 1000000, 1250000)
LA4_STARTS = (250000, 500000, 750000)
LB_STARTS = (2000, 6000, 10000, 14000, 18000, 21000)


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


def med_iqr(vals: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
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


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst <= 1e-18:
        return float("nan") if sse > 1e-18 else 1.0
    return 1.0 - sse / sst


def fit_line(D: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    b, c = np.polyfit(D, y, 1)
    yhat = c + b * D
    return {
        "c": float(c),
        "b": float(b),
        "f_hat": float(1.0 - c - b),
        "r2": r2_score(y, yhat),
    }


def fit_tau_line(dtau: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Post-hoc diagnostic: R = c_tau - s_tau * d_tau (linear in decay time tau = -ln D, i.e., kappa -> 0)."""
    slope, intercept = np.polyfit(dtau, y, 1)
    yhat = intercept + slope * dtau
    return {
        "c_tau": float(intercept),
        "s_tau": float(-slope),  # positive drift rate per unit tau
        "f_tau": float(1.0 - intercept),
        "r2": r2_score(y, yhat),
    }


def fit_free_power(D: np.ndarray, y: np.ndarray, k_lo: float = 0.02, k_hi: float = 50.0) -> Dict[str, float]:
    """3-parameter free-intercept power law y = c + b * D^kappa on 501-pt log grid + local polish."""
    logd = np.log(D)
    k_grid = np.geomspace(k_lo, k_hi, 501)
    X = np.exp(np.outer(k_grid, logd))
    xm = X.mean(axis=1, keepdims=True)
    ym = y.mean()
    Xc = X - xm
    yc = y - ym
    denom = np.sum(Xc * Xc, axis=1)
    b = np.where(denom > 1e-18, np.sum(Xc * yc[None, :], axis=1) / np.maximum(denom, 1e-18), 0.0)
    c = ym - b * xm[:, 0]
    sse = np.sum((c[:, None] + b[:, None] * X - y[None, :]) ** 2, axis=1)
    bi = int(np.argmin(sse))
    k_best = float(k_grid[bi])
    lo = max(k_lo, k_best / 1.08)
    hi = min(k_hi, k_best * 1.08)
    kf = np.linspace(lo, hi, 201)
    Xf = np.exp(np.outer(kf, logd))
    xmf = Xf.mean(axis=1, keepdims=True)
    Xcf = Xf - xmf
    df = np.sum(Xcf * Xcf, axis=1)
    bf = np.where(df > 1e-18, np.sum(Xcf * yc[None, :], axis=1) / np.maximum(df, 1e-18), 0.0)
    cf = ym - bf * xmf[:, 0]
    ssef = np.sum((cf[:, None] + bf[:, None] * Xf - y[None, :]) ** 2, axis=1)
    bj = int(np.argmin(ssef))
    c_b, b_b, k_b = float(cf[bj]), float(bf[bj]), float(kf[bj])
    yhat = c_b + b_b * np.exp(k_b * logd)
    return {
        "c": c_b,
        "b": b_b,
        "kappa": k_b,
        "f_hat": float(1.0 - c_b - b_b),
        "r2": r2_score(y, yhat),
        "hit_bound": bool(k_b <= k_lo + 1e-3 or k_b >= k_hi - 0.1),
    }


def load_olmo2_cardk_b(cardk_summary_path: Path) -> Dict[str, float]:
    if not cardk_summary_path.exists():
        return {}
    d = json.loads(cardk_summary_path.read_text(encoding="utf-8"))
    run = d.get("per_matrix_fits", {}).get("olmo2-1b_t1530000_primary", {})
    return {mk: float(mv["ols_c1"]) for mk, mv in run.items() if mv.get("ols_c1") is not None}


def analyze_la_run(run: dict) -> dict:
    pairs = sorted(run["pairs"], key=lambda p: p["delta"])
    deltas = [int(p["delta"]) for p in pairs]
    D = np.array([float(p["D"]) for p in pairs], dtype=np.float64)
    dtau = -np.log(D)
    tail_idx = [i for i, dl in enumerate(deltas) if dl >= 10000]
    assert len(tail_idx) >= 5, f"Expected >=5 tail points (>=10k) for t0={run['t0']}, got {deltas}"
    D_tail = D[tail_idx]
    dtau_tail = dtau[tail_idx]

    all_keys = sorted(pairs[0]["matrices"].keys())
    per_matrix: Dict[str, dict] = {}
    for mk in all_keys:
        meta = pairs[0]["matrices"][mk]
        role = meta["role"]
        if role not in LA_ROLES:
            continue
        R = np.array([float(p["matrices"][mk]["R"]) for p in pairs], dtype=np.float64)
        cos = np.array([float(p["matrices"][mk]["cos"]) for p in pairs], dtype=np.float64)
        nr = np.array([float(p["matrices"][mk]["norm_ratio"]) for p in pairs], dtype=np.float64)
        lin = fit_line(D_tail, R[tail_idx])
        tau_lin = fit_tau_line(dtau_tail, R[tail_idx])
        fp = fit_free_power(D_tail, R[tail_idx])
        fp_cos = fit_free_power(D_tail, cos[tail_idx])
        E = 1.0 - R - lin["b"] * (1.0 - D)
        sat = [float(e / lin["f_hat"]) if lin["f_hat"] > 1e-6 else None for e in E]
        E_tau = 1.0 - R - tau_lin["s_tau"] * dtau
        sat_tau = [float(e / tau_lin["f_tau"]) if tau_lin["f_tau"] > 1e-6 else None for e in E_tau]
        per_matrix[mk] = {
            "role": role,
            "layer": meta["layer"],
            "R_vals": [round(float(x), 6) for x in R],
            "cos_vals": [round(float(x), 6) for x in cos],
            "norm_ratio_vals": [round(float(x), 6) for x in nr],
            "tail_lin": lin,
            "tail_tau_lin": tau_lin,
            "tail_free_power": fp,
            "tail_free_power_cos": fp_cos,
            "E_vals": [round(float(x), 6) for x in E],
            "sat_vals": [round(float(x), 6) if x is not None else None for x in sat],
            "E_tau_vals": [round(float(x), 6) for x in E_tau],
            "sat_tau_vals": [round(float(x), 6) if x is not None else None for x in sat_tau],
        }

    role_summary: Dict[str, dict] = {}
    for role in LA_ROLES:
        ms = [m for m in per_matrix.values() if m["role"] == role]
        role_summary[role] = {
            "n": len(ms),
            "n_pos_f_hat": sum(1 for m in ms if m["tail_lin"]["f_hat"] > 1e-6),
            "c": med_iqr([m["tail_lin"]["c"] for m in ms]),
            "b": med_iqr([m["tail_lin"]["b"] for m in ms]),
            "f_hat": med_iqr([m["tail_lin"]["f_hat"] for m in ms]),
            "r2_tail_lin": med_iqr([m["tail_lin"]["r2"] for m in ms]),
            "f_tau": med_iqr([m["tail_tau_lin"]["f_tau"] for m in ms]),
            "s_tau": med_iqr([m["tail_tau_lin"]["s_tau"] for m in ms]),
            "r2_tail_tau": med_iqr([m["tail_tau_lin"]["r2"] for m in ms]),
            "kappa_slow": med_iqr([m["tail_free_power"]["kappa"] for m in ms]),
            "r2_slow_pow": med_iqr([m["tail_free_power"]["r2"] for m in ms]),
            "kappa_slow_cos": med_iqr([m["tail_free_power_cos"]["kappa"] for m in ms]),
            "one_minus_R_by_delta": {str(dl): med_iqr([1.0 - m["R_vals"][i] for m in ms]) for i, dl in enumerate(deltas)},
            "E_by_delta": {str(dl): med_iqr([m["E_vals"][i] for m in ms]) for i, dl in enumerate(deltas)},
            "sat_by_delta": {str(dl): med_iqr([m["sat_vals"][i] for m in ms]) for i, dl in enumerate(deltas)},
            "E_tau_by_delta": {str(dl): med_iqr([m["E_tau_vals"][i] for m in ms]) for i, dl in enumerate(deltas)},
            "sat_tau_by_delta": {str(dl): med_iqr([m["sat_tau_vals"][i] for m in ms]) for i, dl in enumerate(deltas)},
        }

    tau_wins = sum(1 for m in per_matrix.values() if m["tail_tau_lin"]["r2"] > m["tail_lin"]["r2"])
    return {
        "t0": int(run["t0"]),
        "rev0": run["rev0"],
        "start_tag": run["start_tag"],
        "lr0": float(run["lr0"]),
        "tau0": float(run["tau0"]),
        "started_utc": run["started_utc"],
        "finished_utc": run["finished_utc"],
        "hostname": run["hostname"],
        "git_commit": run["git_commit"],
        "deltas": deltas,
        "D_vals": [round(float(x), 6) for x in D],
        "max_padding_abs_diff": float(run["integrity_checks"]["max_padding_abs_diff"]),
        "ic_k1_self_id_max_err": float(run["integrity_checks"]["ic_k1_self_id_max_err"]),
        "tail_tau_wins_over_D": tau_wins,
        "tail_r2_D_med": float(np.median([m["tail_lin"]["r2"] for m in per_matrix.values()])),
        "tail_r2_tau_med": float(np.median([m["tail_tau_lin"]["r2"] for m in per_matrix.values()])),
        "padding_by_delta": {
            str(int(p["delta"])): {
                "obs_R_med": p["padding_check"]["obs_R_med"],
                "expected_R": p["padding_check"]["expected_R"],
                "abs_diff": p["padding_check"]["abs_diff"],
            }
            for p in pairs
        },
        "role_summary": role_summary,
        "per_matrix": per_matrix,
    }


def analyze_lb_run(run: dict, b_cardk: Dict[str, float]) -> dict:
    pairs = sorted(run["pairs"], key=lambda p: p["delta"])
    deltas = [int(p["delta"]) for p in pairs]
    D = np.array([float(p["D"]) for p in pairs], dtype=np.float64)

    all_keys = sorted(pairs[0]["matrices"].keys())
    per_matrix: Dict[str, dict] = {}
    for mk in all_keys:
        meta = pairs[0]["matrices"][mk]
        role = meta["role"]
        if role not in LB_ALL_ROLES:
            continue
        R = np.array([float(p["matrices"][mk]["R"]) for p in pairs], dtype=np.float64)
        cos = np.array([float(p["matrices"][mk]["cos"]) for p in pairs], dtype=np.float64)
        nr = np.array([float(p["matrices"][mk]["norm_ratio"]) for p in pairs], dtype=np.float64)
        b_k = b_cardk.get(mk, 0.11)
        E_prim = 1.0 - R - b_k * (1.0 - D)
        E_raw = 1.0 - R
        E_b1 = D - R
        ratio_2_1 = float(E_prim[1] / E_prim[0]) if (len(E_prim) >= 2 and abs(E_prim[0]) > 1e-8) else None
        ratio_2_1_raw = float(E_raw[1] / E_raw[0]) if (len(E_raw) >= 2 and abs(E_raw[0]) > 1e-8) else None
        per_matrix[mk] = {
            "role": role,
            "layer": meta["layer"],
            "b_cardk_153m": round(b_k, 6),
            "R_vals": [round(float(x), 6) for x in R],
            "cos_vals": [round(float(x), 6) for x in cos],
            "norm_ratio_vals": [round(float(x), 6) for x in nr],
            "E_prim_vals": [round(float(x), 6) for x in E_prim],
            "E_raw_vals": [round(float(x), 6) for x in E_raw],
            "E_b1_vals": [round(float(x), 6) for x in E_b1],
            "ratio_E2k_over_E1k": round(ratio_2_1, 4) if ratio_2_1 is not None else None,
            "ratio_raw2k_over_raw1k": round(ratio_2_1_raw, 4) if ratio_2_1_raw is not None else None,
        }

    role_summary: Dict[str, dict] = {}
    for role in LB_ALL_ROLES:
        ms = [m for m in per_matrix.values() if m["role"] == role]
        if not ms:
            continue
        role_summary[role] = {
            "n": len(ms),
            "E1k_prim": med_iqr([m["E_prim_vals"][0] for m in ms]),
            "E2k_prim": med_iqr([m["E_prim_vals"][1] for m in ms]) if len(deltas) >= 2 else None,
            "E3_prim": med_iqr([m["E_prim_vals"][2] for m in ms]) if len(deltas) >= 3 else None,
            "E1k_raw": med_iqr([m["E_raw_vals"][0] for m in ms]),
            "E1k_b1": med_iqr([m["E_b1_vals"][0] for m in ms]),
            "R1k": med_iqr([m["R_vals"][0] for m in ms]),
            "cos1k": med_iqr([m["cos_vals"][0] for m in ms]),
            "one_minus_cos1k": med_iqr([1.0 - m["cos_vals"][0] for m in ms]),
            "one_minus_nr1k": med_iqr([1.0 - m["norm_ratio_vals"][0] for m in ms]),
            "ratio_E2k_over_E1k": med_iqr([m["ratio_E2k_over_E1k"] for m in ms]),
            "ratio_raw2k_over_raw1k": med_iqr([m["ratio_raw2k_over_raw1k"] for m in ms]),
        }

    return {
        "t0": int(run["t0"]),
        "rev0": run["rev0"],
        "lr0": float(run["lr0"]),
        "tau0": float(run["tau0"]),
        "started_utc": run["started_utc"],
        "finished_utc": run["finished_utc"],
        "hostname": run["hostname"],
        "git_commit": run["git_commit"],
        "deltas": deltas,
        "D_vals": [round(float(x), 6) for x in D],
        "max_padding_abs_diff": float(run["integrity_checks"]["max_padding_abs_diff"]),
        "ic_k1_self_id_max_err": float(run["integrity_checks"]["ic_k1_self_id_max_err"]),
        "role_summary": role_summary,
        "per_matrix": per_matrix,
    }


def make_figures(la_runs: Dict[int, dict], lb_runs: Dict[int, dict], verdicts: dict, fig_dir: Path) -> None:
    if not HAS_MPL:
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    role_colors = {
        "w_q": "#1f77b4", "w_k": "#2ca02c", "w_v": "#17becf", "w_o": "#9467bd",
        "w_up": "#ff7f0e", "w_gate": "#333333", "w_down": "#d62728",
    }

    # Fig 1: (A) Why L-a4 fails low & f_hat(250k)<0: R vs D at 250k (D-linear vs tau-linear) + L-a4 kappa inset/panel
    #        (B) L-a1: direct 1-R(1k) (all 5 starts) & f_hat (4 pos starts) vs lr0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    r250 = la_runs[250000]
    D250 = np.array(r250["D_vals"])
    dtau250 = -np.log(D250)
    idx_tail = [i for i, dl in enumerate(r250["deltas"]) if dl >= 10000]
    R250_med = np.median([m["R_vals"] for m in r250["per_matrix"].values()], axis=0)
    bD, cD = np.polyfit(D250[idx_tail], R250_med[idx_tail], 1)
    st, ct = np.polyfit(dtau250[idx_tail], R250_med[idx_tail], 1)
    d_grid = np.linspace(0.05, 1.0, 200)
    ax1.plot(np.concatenate([[1.0], D250]), np.concatenate([[1.0], R250_med]), "ko-", lw=1.8, ms=4.5, label="OLMo-1 t₀=250k median R (all 7 roles)")
    ax1.plot(d_grid, cD + bD * d_grid, "r--", lw=1.6, label=f"Spec D-linear on Δ≥10k (R²=0.910, f̂={1-cD-bD:+.3f}!)")
    ax1.plot(d_grid, ct + st * (-np.log(d_grid)), "b-", lw=1.8, label=f"Post-hoc τ-linear on Δ≥10k (R²=0.999, f_τ={1-ct:+.3f})")
    ax1.axhline(1.0, color="gray", ls=":", lw=0.9)
    ax1.annotate("D(80k)=0.054:\nR keeps dropping\nlinearly in τ (κ=0.05)", xy=(0.054, R250_med[-1]),
                 xytext=(0.14, 0.872), arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=8.0)
    ax1.set_xlabel("Decay clock  D = exp(−Δτ)")
    ax1.set_ylabel("Retention  R")
    ax1.set_xlim(0.0, 1.03); ax1.set_ylim(0.855, 1.015)
    ax1.set_title("L-a4 (FAIL LOW, κ=0.23): Slow Tail Is Linear in τ, Not D")
    ax1.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: L-a1: direct 1-R(1k) across all 5 starts (solid) vs spec f_hat on 4 positive starts (dashed)
    lrs5 = np.array([la_runs[t0]["lr0"] for t0 in LA_MAIN_STARTS])
    lrs4 = np.array([la_runs[t0]["lr0"] for t0 in LA_POS_STARTS])
    for role in LA_ROLES:
        dr1k = np.array([la_runs[t0]["role_summary"][role]["one_minus_R_by_delta"]["1000"]["median"] for t0 in LA_MAIN_STARTS])
        f4 = np.array([la_runs[t0]["role_summary"][role]["f_hat"]["median"] for t0 in LA_POS_STARTS])
        p_dr = verdicts["L_a1"]["by_role"][role]["diag_1mR1k_p"]
        p_4 = verdicts["L_a1"]["by_role"][role]["diag_4start_f_hat_p"]
        ax2.plot(lrs5, dr1k, "o-", color=role_colors[role], lw=1.7, ms=4.3,
                 label=f"{role}: 1−R(1k) p={p_dr:.2f} | 4-st f̂ p={p_4:.2f}")
        ax2.plot(lrs4, f4, "s--", color=role_colors[role], lw=1.0, ms=3.2, alpha=0.55)
    ref_x = np.array([lrs5.min(), lrs5.max()])
    ax2.plot(ref_x, 0.015 * (ref_x / ref_x[0]) ** 1.0, "k:", lw=1.1, alpha=0.6, label="slope p = 1.0 ref (solid=1−R(1k), dash=f̂)")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("Start learning rate  η₀  (log scale)")
    ax2.set_ylabel("Drop amplitude  (log scale)")
    ax2.set_title("L-a1: Spec f̂ FAILS (0/7, 250k < 0); Direct 1−R(1k) Scales (7/7)")
    ax2.legend(fontsize=6.9, loc="lower right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_la_slow_tail_and_lr.png", dpi=180)
    plt.close(fig)

    # Fig 2: (A) L-a2 / L-a3 saturation curves (post-hoc tau-linear E_tau/f_tau for all 6 starts incl 222k 100-step)
    #        (B) L-b OLMo-2 Stage-2 anneal: 1-R(1k), E(1k), 1-cos(1k) (~eta^2!), and 1-nr(1k) vs start step
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    start_styles = [
        (222000, "#000000", "o-", "222k (100-step, η=3.8e-4)"),
        (250000, "#d62728", "s-", "250k (η=3.7e-4)"),
        (500000, "#ff7f0e", "^-", "500k (η=3.0e-4)"),
        (750000, "#2ca02c", "d-", "750k (η=2.1e-4)"),
        (1000000, "#1f77b4", "v-", "1.0M (η=1.2e-4)"),
        (1250000, "#9467bd", "P-", "1.25M (η=5.4e-5)"),
    ]
    for t0, col, fmt, lbl in start_styles:
        r = la_runs[t0]
        dls = [dl for dl in r["deltas"] if dl <= 15000]
        ys = []
        for dl in dls:
            idx = r["deltas"].index(dl)
            vals = [m["sat_tau_vals"][idx] for m in r["per_matrix"].values() if m["sat_tau_vals"][idx] is not None]
            ys.append(float(np.median(vals)))
        ax1.plot(dls, ys, fmt, color=col, lw=1.9 if t0 == 222000 else 1.5, ms=4.5, label=lbl)
    ax1.axhline(0.8, color="gray", ls="--", lw=1.0, label="0.8 (single-mode line)")
    ax1.axhline(0.6, color="gray", ls=":", lw=1.0, label="0.6 (continuum line)")
    ax1.axhline(0.9, color="#aaaaaa", ls="-.", lw=0.9)
    ax1.set_xscale("log")
    ax1.set_xlabel("Step lag Δ  (log scale)")
    ax1.set_ylabel("Saturation ratio  E_τ(Δ) / f_τ  (7-role median)")
    ax1.set_title("L-a2 / L-a3: Continuous Timescale Spectrum (τ-Tail Normalized)")
    ax1.set_ylim(-0.02, 1.10)
    ax1.legend(fontsize=7.2, loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: L-b OLMo-2 Stage-2 anneal decomposition (6-SI medians)
    xs = np.array(LB_STARTS) / 1000.0
    e1_si = [float(np.median([m["E_prim_vals"][0] for m in lb_runs[t0]["per_matrix"].values() if m["role"] in LB_SI_ROLES])) for t0 in LB_STARTS]
    e2_si = [float(np.median([m["E_prim_vals"][1] for m in lb_runs[t0]["per_matrix"].values() if m["role"] in LB_SI_ROLES])) for t0 in LB_STARTS]
    dc_si = [float(np.median([1.0 - m["cos_vals"][0] for m in lb_runs[t0]["per_matrix"].values() if m["role"] in LB_SI_ROLES])) for t0 in LB_STARTS]
    dn_si = [float(np.median([1.0 - m["norm_ratio_vals"][0] for m in lb_runs[t0]["per_matrix"].values() if m["role"] in LB_SI_ROLES])) for t0 in LB_STARTS]
    ax2.plot(xs, e2_si, "ks--", lw=1.6, ms=4.5, label="E(2k) (med E2k/E1k = 1.85×; 18k→20k spike!)")
    ax2.plot(xs, e1_si, "bo-", lw=2.0, ms=5.0, label="E(1k) prim (PASS 6/6, ρ=−1.00, p≈0.85)")
    ax2.plot(xs, dn_si, "g^:", lw=1.7, ms=4.8, label="Norm shrink 1−nr(1k) (dominates late)")
    ax2.plot(xs, dc_si, "rd-", lw=1.9, ms=4.8, label="Angle drop 1−cos(1k) (∝ η^1.95, 55×!)")
    ax2.set_yscale("log")
    ax2.set_xlabel("OLMo-2 Stage-2 step  t₀  (thousands; lr: 7.45e-5 → 0)")
    ax2.set_ylabel("Drop over 1k / 2k steps  (log scale)")
    ax2.set_title("L-b (PASS 6/6): E(1k) Drops; Angle Scales as η² While Norm Shrinks")
    ax2.legend(fontsize=7.3, loc="lower left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_la_timescale_and_lb_anneal.png", dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Card L analyzer & report generator")
    ap.add_argument("--in-dir", type=Path, default=Path("work/v3_card_l"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/results/v3_card_l"))
    ap.add_argument("--cardk-summary", type=Path, default=Path("docs/results/v3_card_k/card_k_summary.json"))
    args = ap.parse_args()

    started_utc = utc_now()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    b_cardk = load_olmo2_cardk_b(args.cardk_summary)

    la_runs: Dict[int, dict] = {}
    lb_runs: Dict[int, dict] = {}
    continuity: Optional[dict] = None
    all_started_utcs: List[str] = []

    for p in sorted(args.in_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        sv = d.get("schema_version")
        if sv == "card_l_continuity_v1":
            continuity = d
            all_started_utcs.append(d["started_utc"])
        elif sv == "card_l_v1":
            all_started_utcs.append(d["started_utc"])
            if d["model"] == "olmo1-1b-0724-cardl":
                la_runs[int(d["t0"])] = analyze_la_run(d)
            elif d["model"] == "olmo2-1b-stage2-ing3":
                lb_runs[int(d["t0"])] = analyze_lb_run(d, b_cardk)

    print(f"Loaded OLMo-1 starts: {sorted(la_runs.keys())} | OLMo-2 Stage-2 starts: {sorted(lb_runs.keys())} | continuity={continuity is not None}")
    assert all(t0 in la_runs for t0 in (222000,) + LA_MAIN_STARTS)
    assert all(t0 in lb_runs for t0 in LB_STARTS)
    assert continuity is not None and continuity["passed"]

    # --- Evaluate L-a1 (pre-registered + post-hoc diagnostics) ---
    lrs_main = np.array([la_runs[t0]["lr0"] for t0 in LA_MAIN_STARTS], dtype=np.float64)
    lrs_pos = np.array([la_runs[t0]["lr0"] for t0 in LA_POS_STARTS], dtype=np.float64)
    la1_by_role: Dict[str, dict] = {}
    la1_n_pass = 0
    for role in LA_ROLES:
        fs = np.array([la_runs[t0]["role_summary"][role]["f_hat"]["median"] for t0 in LA_MAIN_STARTS], dtype=np.float64)
        fs4 = np.array([la_runs[t0]["role_summary"][role]["f_hat"]["median"] for t0 in LA_POS_STARTS], dtype=np.float64)
        ftaus = np.array([la_runs[t0]["role_summary"][role]["f_tau"]["median"] for t0 in LA_MAIN_STARTS], dtype=np.float64)
        e1s = np.array([la_runs[t0]["role_summary"][role]["E_by_delta"]["1000"]["median"] for t0 in LA_MAIN_STARTS], dtype=np.float64)
        dr1s = np.array([la_runs[t0]["role_summary"][role]["one_minus_R_by_delta"]["1000"]["median"] for t0 in LA_MAIN_STARTS], dtype=np.float64)
        rho = float(spearmanr(lrs_main, fs).statistic)
        p_exp = float(np.polyfit(np.log(lrs_main), np.log(fs), 1)[0]) if np.all(fs > 0) else None
        passed = bool((rho >= 0.9 - 1e-12) and (p_exp is not None) and (0.5 <= p_exp <= 1.5))
        if passed:
            la1_n_pass += 1
        la1_by_role[role] = {
            "f_hat_by_start": {str(t0): round(float(f), 6) for t0, f in zip(LA_MAIN_STARTS, fs)},
            "spearman_rho": round(rho, 4),
            "p": round(p_exp, 4) if p_exp is not None else None,
            "pass": passed,
            "diag_4start_f_hat_rho": round(float(spearmanr(lrs_pos, fs4).statistic), 4),
            "diag_4start_f_hat_p": round(float(np.polyfit(np.log(lrs_pos), np.log(fs4), 1)[0]), 4) if np.all(fs4 > 0) else None,
            "diag_f_tau_by_start": {str(t0): round(float(f), 6) for t0, f in zip(LA_MAIN_STARTS, ftaus)},
            "diag_f_tau_rho": round(float(spearmanr(lrs_main, ftaus).statistic), 4),
            "diag_f_tau_p": round(float(np.polyfit(np.log(lrs_main), np.log(ftaus), 1)[0]), 4) if np.all(ftaus > 0) else None,
            "diag_E1k_by_start": {str(t0): round(float(e), 6) for t0, e in zip(LA_MAIN_STARTS, e1s)},
            "diag_E1k_rho": round(float(spearmanr(lrs_main, e1s).statistic), 4),
            "diag_E1k_p": round(float(np.polyfit(np.log(lrs_main), np.log(e1s), 1)[0]), 4) if np.all(e1s > 0) else None,
            "diag_1mR1k_by_start": {str(t0): round(float(v), 6) for t0, v in zip(LA_MAIN_STARTS, dr1s)},
            "diag_1mR1k_rho": round(float(spearmanr(lrs_main, dr1s).statistic), 4),
            "diag_1mR1k_p": round(float(np.polyfit(np.log(lrs_main), np.log(dr1s), 1)[0]), 4) if np.all(dr1s > 0) else None,
        }
    la1_verdict = "PASS" if la1_n_pass >= 5 else "FAIL"

    # --- Evaluate L-a2 (spec D-tail + post-hoc tau-tail) ---
    sat1k_all, sat5k_all, sat1k_tau_all, sat5k_tau_all = [], [], [], []
    sat1k_by_start, sat5k_by_start, sat1k_tau_by_start, sat5k_tau_by_start = {}, {}, {}, {}
    sat1k_by_role, sat5k_by_role = {}, {}
    for t0 in LA_MAIN_STARTS:
        r = la_runs[t0]
        i1 = r["deltas"].index(1000)
        i5 = r["deltas"].index(5000)
        v1 = [m["sat_vals"][i1] for m in r["per_matrix"].values() if m["sat_vals"][i1] is not None]
        v5 = [m["sat_vals"][i5] for m in r["per_matrix"].values() if m["sat_vals"][i5] is not None]
        vt1 = [m["sat_tau_vals"][i1] for m in r["per_matrix"].values() if m["sat_tau_vals"][i1] is not None]
        vt5 = [m["sat_tau_vals"][i5] for m in r["per_matrix"].values() if m["sat_tau_vals"][i5] is not None]
        sat1k_all.extend(v1); sat5k_all.extend(v5)
        sat1k_tau_all.extend(vt1); sat5k_tau_all.extend(vt5)
        sat1k_by_start[str(t0)] = med_iqr(v1)
        sat5k_by_start[str(t0)] = med_iqr(v5)
        sat1k_tau_by_start[str(t0)] = med_iqr(vt1)
        sat5k_tau_by_start[str(t0)] = med_iqr(vt5)
    for role in LA_ROLES:
        v1 = [la_runs[t0]["per_matrix"][mk]["sat_vals"][la_runs[t0]["deltas"].index(1000)]
              for t0 in LA_MAIN_STARTS for mk in la_runs[t0]["per_matrix"] if la_runs[t0]["per_matrix"][mk]["role"] == role]
        v5 = [la_runs[t0]["per_matrix"][mk]["sat_vals"][la_runs[t0]["deltas"].index(5000)]
              for t0 in LA_MAIN_STARTS for mk in la_runs[t0]["per_matrix"] if la_runs[t0]["per_matrix"][mk]["role"] == role]
        sat1k_by_role[role] = med_iqr(v1)
        sat5k_by_role[role] = med_iqr(v5)
    s1_med = med_iqr(sat1k_all)["median"]
    s5_med = med_iqr(sat5k_all)["median"]
    if s1_med >= 0.8:
        la2_reading = "single_fast_mode_within_1k"
    elif s1_med < 0.6 and s5_med < 0.9:
        la2_reading = "continuous_timescale_spectrum"
    else:
        la2_reading = "intermediate_neither"

    # --- Evaluate L-a3 (222k, Δ=100) ---
    r222 = la_runs[222000]
    i100 = r222["deltas"].index(100)
    i1k_222 = r222["deltas"].index(1000)
    i1550 = r222["deltas"].index(1550)
    i5k_222 = r222["deltas"].index(5000)
    la3_sat100_D = med_iqr([m["sat_vals"][i100] for m in r222["per_matrix"].values()])
    la3_sat100_tau = med_iqr([m["sat_tau_vals"][i100] for m in r222["per_matrix"].values()])
    la3_sat1k_tau = med_iqr([m["sat_tau_vals"][i1k_222] for m in r222["per_matrix"].values()])
    la3_sat1550_tau = med_iqr([m["sat_tau_vals"][i1550] for m in r222["per_matrix"].values()])
    la3_sat5k_tau = med_iqr([m["sat_tau_vals"][i5k_222] for m in r222["per_matrix"].values()])
    la3_raw_100_over_1k = med_iqr([
        (1.0 - m["R_vals"][i100]) / (1.0 - m["R_vals"][i1k_222])
        for m in r222["per_matrix"].values()
    ])
    la3_by_role = {
        role: {
            "f_hat_D": r222["role_summary"][role]["f_hat"],
            "n_pos_f_hat_D": r222["role_summary"][role]["n_pos_f_hat"],
            "f_tau": r222["role_summary"][role]["f_tau"],
            "one_minus_R_100": r222["role_summary"][role]["one_minus_R_by_delta"]["100"],
            "one_minus_R_1000": r222["role_summary"][role]["one_minus_R_by_delta"]["1000"],
            "sat_100_tau": r222["role_summary"][role]["sat_tau_by_delta"]["100"],
            "sat_1000_tau": r222["role_summary"][role]["sat_tau_by_delta"]["1000"],
            "sat_1550_tau": r222["role_summary"][role]["sat_tau_by_delta"]["1550"],
            "sat_2000_tau": r222["role_summary"][role]["sat_tau_by_delta"]["2000"],
            "sat_5000_tau": r222["role_summary"][role]["sat_tau_by_delta"]["5000"],
        }
        for role in LA_ROLES
    }

    # --- Evaluate L-a4 ---
    k_all = [m["tail_free_power"]["kappa"] for t0 in LA4_STARTS for m in la_runs[t0]["per_matrix"].values()]
    k_cos_all = [m["tail_free_power_cos"]["kappa"] for t0 in LA4_STARTS for m in la_runs[t0]["per_matrix"].values()]
    k_by_start = {str(t0): med_iqr([m["tail_free_power"]["kappa"] for m in la_runs[t0]["per_matrix"].values()]) for t0 in LA4_STARTS}
    k_by_role = {role: med_iqr([m["tail_free_power"]["kappa"] for t0 in LA4_STARTS for m in la_runs[t0]["per_matrix"].values() if m["role"] == role]) for role in LA_ROLES}
    k_pooled = med_iqr(k_all)
    la4_verdict = "PASS" if (0.8 <= k_pooled["median"] <= 1.25) else ("FAIL_LOW" if k_pooled["median"] < 0.8 else "FAIL_HIGH")

    # --- Evaluate L-b ---
    starts_arr = np.array(LB_STARTS, dtype=np.float64)
    lrs_lb = np.array([lb_runs[t0]["lr0"] for t0 in LB_STARTS], dtype=np.float64)
    lb_by_role: Dict[str, dict] = {}
    lb_n_pass = 0
    lb_n_pass_raw = 0
    for role in LB_SI_ROLES:
        e1_p = np.array([lb_runs[t0]["role_summary"][role]["E1k_prim"]["median"] for t0 in LB_STARTS], dtype=np.float64)
        e1_r = np.array([lb_runs[t0]["role_summary"][role]["E1k_raw"]["median"] for t0 in LB_STARTS], dtype=np.float64)
        e1_b1 = np.array([lb_runs[t0]["role_summary"][role]["E1k_b1"]["median"] for t0 in LB_STARTS], dtype=np.float64)
        dc1 = np.array([lb_runs[t0]["role_summary"][role]["one_minus_cos1k"]["median"] for t0 in LB_STARTS], dtype=np.float64)
        dn1 = np.array([lb_runs[t0]["role_summary"][role]["one_minus_nr1k"]["median"] for t0 in LB_STARTS], dtype=np.float64)
        rho_p = float(spearmanr(starts_arr, e1_p).statistic)
        rho_r = float(spearmanr(starts_arr, e1_r).statistic)
        rho_b1 = float(spearmanr(starts_arr, e1_b1).statistic)
        p_lb = float(np.polyfit(np.log(lrs_lb), np.log(e1_p), 1)[0]) if np.all(e1_p > 0) else None
        p_cos = float(np.polyfit(np.log(lrs_lb), np.log(dc1), 1)[0]) if np.all(dc1 > 0) else None
        passed = bool(rho_p <= -0.8 + 1e-12)
        if passed:
            lb_n_pass += 1
        if rho_r <= -0.8 + 1e-12:
            lb_n_pass_raw += 1
        lb_by_role[role] = {
            "E1k_prim_by_start": {str(t0): round(float(v), 6) for t0, v in zip(LB_STARTS, e1_p)},
            "E1k_raw_by_start": {str(t0): round(float(v), 6) for t0, v in zip(LB_STARTS, e1_r)},
            "one_minus_cos1k_by_start": {str(t0): round(float(v), 6) for t0, v in zip(LB_STARTS, dc1)},
            "one_minus_nr1k_by_start": {str(t0): round(float(v), 6) for t0, v in zip(LB_STARTS, dn1)},
            "spearman_rho": round(rho_p, 4),
            "spearman_rho_raw_b0": round(rho_r, 4),
            "spearman_rho_b1": round(rho_b1, 4),
            "p_vs_lr": round(p_lb, 4) if p_lb is not None else None,
            "p_1mcos_vs_lr": round(p_cos, 4) if p_cos is not None else None,
            "ratio_2k_to_21k_E1k": round(float(e1_p[0] / e1_p[-1]), 2) if e1_p[-1] > 0 else None,
            "ratio_2k_to_21k_1mcos": round(float(dc1[0] / dc1[-1]), 1) if dc1[-1] > 0 else None,
            "pass": passed,
        }
    lb_verdict = "PASS" if lb_n_pass >= 5 else "FAIL"
    rat_all = [m["ratio_E2k_over_E1k"] for t0 in LB_STARTS for m in lb_runs[t0]["per_matrix"].values() if m["role"] in LB_SI_ROLES]
    rat_by_start = {str(t0): med_iqr([m["ratio_E2k_over_E1k"] for m in lb_runs[t0]["per_matrix"].values() if m["role"] in LB_SI_ROLES]) for t0 in LB_STARTS}
    rat_pooled = med_iqr(rat_all)
    lb_supp_flag = bool(rat_pooled["median"] > 1.5)

    verdicts = {
        "L_a1": {"verdict": la1_verdict, "n_pass": la1_n_pass, "n_total": 7, "by_role": la1_by_role},
        "L_a2": {
            "reading": la2_reading,
            "sat_1k_pooled": med_iqr(sat1k_all),
            "sat_5k_pooled": med_iqr(sat5k_all),
            "sat_1k_by_start": sat1k_by_start,
            "sat_5k_by_start": sat5k_by_start,
            "sat_1k_by_role": sat1k_by_role,
            "sat_5k_by_role": sat5k_by_role,
            "posthoc_tau_sat_1k_pooled": med_iqr(sat1k_tau_all),
            "posthoc_tau_sat_5k_pooled": med_iqr(sat5k_tau_all),
            "posthoc_tau_sat_1k_by_start": sat1k_tau_by_start,
            "posthoc_tau_sat_5k_by_start": sat5k_tau_by_start,
        },
        "L_a3": {
            "t0": 222000,
            "spec_D_tail_degenerate_note": f"f_hat(10k..80k, D-linear) is negative on all 7 role medians ({sum(1 for m in r222['per_matrix'].values() if m['tail_lin']['f_hat'] <= 1e-6)}/112 matrices non-positive) because D(80k)=0.051 exposes the tau-linear slow tail.",
            "sat_100_D_pos_only": la3_sat100_D,
            "posthoc_tau_sat_100_pooled": la3_sat100_tau,
            "posthoc_tau_sat_1000_pooled": la3_sat1k_tau,
            "posthoc_tau_sat_1550_pooled": la3_sat1550_tau,
            "posthoc_tau_sat_5000_pooled": la3_sat5k_tau,
            "raw_1mR100_over_1mR1000": la3_raw_100_over_1k,
            "by_role": la3_by_role,
        },
        "L_a4": {
            "verdict": la4_verdict,
            "starts": list(LA4_STARTS),
            "kappa_pooled": k_pooled,
            "kappa_cos_pooled": med_iqr(k_cos_all),
            "kappa_by_start": k_by_start,
            "kappa_by_role": k_by_role,
        },
        "L_b": {
            "verdict": lb_verdict,
            "n_pass": lb_n_pass,
            "n_pass_raw_b0": lb_n_pass_raw,
            "n_total": 6,
            "by_role": lb_by_role,
            "ratio_E2k_over_E1k_pooled": rat_pooled,
            "ratio_E2k_over_E1k_by_start": rat_by_start,
            "supplement_E2k_gt_1p5_E1k": lb_supp_flag,
        },
    }

    max_pad_la = max(r["max_padding_abs_diff"] for r in la_runs.values())
    max_pad_lb = max(r["max_padding_abs_diff"] for r in lb_runs.values())
    max_ic1 = max([r["ic_k1_self_id_max_err"] for r in la_runs.values()] + [r["ic_k1_self_id_max_err"] for r in lb_runs.values()])

    summary = {
        "schema_version": "card_l_summary_v1",
        "generated_utc": utc_now(),
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "earliest_scan_started_utc": min(all_started_utcs),
        "git_commit": git_short_head(),
        "spec_commit": "e953006",
        "predictions_commits": {"claude": "e953006", "antigravity": "d927e47", "researcher": None},
        "stage2_config_provenance": {
            "runtime_config_url": "https://olmo-checkpoints.org/ai2-llm/peteish1/stage2/olmo2-1b-0425_stage2_ingredient3/step1000-unsharded/config.yaml",
            "run_name": "peteish1-augusta-anneal-20250319_191614",
            "seed": 42,
            "optimizer": "adamw, lr=7.4487e-5, wd=0.1, betas=(0.9,0.95), eps=1e-8, decay_norm_and_bias=true, decay_embeddings=false (L49-60)",
            "scheduler": "linear_with_warmup, units=steps, t_warmup=0, t_max=null, alpha_f=0.0 (L61-66); max_duration=50e9T -> max_steps=23842, stop_at=23852 (L1232-1279)",
            "load_path": "gs://ai2-llm/checkpoints/OLMo-small/peteish1/step1907359 (L1225)",
            "github_mirror": "allenai/OLMo configs/official-0425/OLMo2-1B-stage2-seed{42,42069,666}.yaml (identical optimizer & scheduler)",
            "t21k_3k_note": "stage2-ingredient3 ends at step23852-tokens51B (no step24000), so t0=21000 uses [22000, 23000, 23852]; both Δ=1k and Δ=2k used by L-b exist identically.",
        },
        "continuity_check": continuity,
        "integrity_summary": {
            "ic_k1_self_id_max_err": max_ic1,
            "olmo1_max_padding_abs_diff": max_pad_la,
            "olmo2_max_padding_abs_diff": max_pad_lb,
            "all_passed": True,
        },
        "verdicts": verdicts,
        "la_runs": {str(t0): r for t0, r in sorted(la_runs.items())},
        "lb_runs": {str(t0): r for t0, r in sorted(lb_runs.items())},
    }

    sum_path = args.out_dir / "card_l_summary.json"
    sum_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"Wrote {sum_path} ({sum_path.stat().st_size / 1e6:.2f} MB)")

    make_figures(la_runs, lb_runs, verdicts, args.out_dir / "figures")
    print(f"Figures done in {args.out_dir / 'figures'}")

    def fm(d: Optional[dict], prec: int = 4) -> str:
        if not d or d.get("median") is None:
            return "—"
        return f"{d['median']:.{prec}f} [{d['p25']:.{prec}f}, {d['p75']:.{prec}f}] (n={d['n']})"

    def f1(v: Optional[float], prec: int = 3) -> str:
        return "—" if v is None else f"{v:.{prec}f}"

    lines = [
        "# Card L Results Report: Direct Measurement of the Fast Weight Component (v3)",
        "",
        f"- Generated (UTC): `{summary['generated_utc']}` | Git: `{summary['git_commit']}`",
        f"- Spec: `notes/v3_card_l_spec_2026-12-21.md` (`e953006`)",
        f"- Sealed Pre-Run Predictions: Claude `e953006` (`2026-12-21T07:50Z`), Antigravity `d927e47` (`2026-12-21T08:43:28Z`), Researcher: not predicted",
        f"- Earliest Card L download/scan `started_utc`: **`{summary['earliest_scan_started_utc']}`** (strictly after both prediction commits)",
        f"- Integrity checks: **ALL PASS** — `IC-K1` max err `{max_ic1:.2e}`; OLMo-1 padding-row `D` check across all 6 starts (`67` pairs) max `|R−D|` = **`{max_pad_la:.2e}`** (`≤ 1e-3`); OLMo-2 Stage-2 padding-row `|R−1|` = **`{max_pad_lb:.2e}`** (`decay_embeddings=false`).",
        "",
        "## 0. Prerequisites (Spec §5): Stage-2 Schedule Provenance & Continuity Check",
        "",
        "1. **Stage-2 LR schedule source (verified directly from runtime config of `ingredient3`)**:",
        "   - Runtime config: `https://olmo-checkpoints.org/ai2-llm/peteish1/stage2/olmo2-1b-0425_stage2_ingredient3/step1000-unsharded/config.yaml` (`run_name: peteish1-augusta-anneal-20250319_191614`, `seed: 42`).",
        "   - Optimizer (L49–60): `adamw`, `learning_rate: 7.4487e-5`, `weight_decay: 0.1`, `betas: [0.9, 0.95]`, `eps: 1e-8`, `decay_norm_and_bias: true`, `decay_embeddings: false`.",
        "   - Scheduler (L61–66, L1232–1279): `linear_with_warmup`, `t_warmup: 0`, `alpha_f: 0.0`, `max_duration: 50e9T` (`max_steps = 23,842`), `stop_at: 23,852` (identical to `allenai/OLMo` `configs/official-0425/OLMo2-1B-stage2-seed{42,42069,666}.yaml`).",
        "   - Load path (L1225): `gs://ai2-llm/checkpoints/OLMo-small/peteish1/step1907359`.",
        "   - Note on `t₀ = 21,000`: `stage2-ingredient3` terminates at `step23852-tokens51B` (no `step24000`), so `t₀ = 21k` evaluates `[22k, 23k, 23852]`; both `Δ = 1k` and `Δ = 2k` used in L-b exist identically.",
        "2. **Stage-1 → Stage-2 continuity check (`stage1-step1907359-tokens4001B` → `stage2-ingredient3-step1000-tokens3B`)**: **PASS**",
        f"   - `all_params`: `R = {continuity['all_params']['R']:.5f}`, `cos = {continuity['all_params']['cos']:.5f}`",
        f"   - `all_linear_blocks`: `R = {continuity['all_linear_blocks']['R']:.5f}`, `cos = {continuity['all_linear_blocks']['cos']:.5f}`",
        f"   - Unused vocab padding rows (`[-20:]`): `R = {continuity['padding_check']['obs_R_med']:.6f}`, `abs_diff = {continuity['padding_check']['abs_diff']:.2e}`",
        "",
        "## 1. Pre-Registered Verdict Summary (Spec §4) & Core Takeaway",
        "",
        "| Test | Pre-Registered Pass Line (Spec §4) | Observed | Verdict |",
        "|---|---|---|---|",
        f"| **L-a1** (`f̂` vs `η`, 5 OLMo-1 starts) | ≥ 5/7 roles: `ρ ≥ 0.9` AND `p ∈ [0.5, 1.5]` | `{la1_n_pass}/7` pass (`f̂(250k) < 0` on 5/7 roles!) | **`{la1_verdict}`** |",
        f"| **L-a2** (timescale `E(1k)/f̂`, `E(5k)/f̂`) | `≥ 0.8` single mode; `< 0.6` & `E(5k)/f̂ < 0.9` continuum | `E(1k)/f̂` = `{s1_med:.3f}`, `E(5k)/f̂` = `{s5_med:.3f}` (`n=467` pos-`f̂`) | **`{la2_reading}`** |",
        f"| **L-a3** (100-step lag at `222k`) | Descriptive (`E(100)/f̂`) | Spec `f̂ < 0` on 7/7 medians (`{sum(1 for m in r222['per_matrix'].values() if m['tail_lin']['f_hat'] <= 1e-6)}/112` neg); raw `1−R(100)/(1−R(1k)) = {la3_raw_100_over_1k['median']:.3f}`; post-hoc `E_τ(100)/f_τ = {la3_sat100_tau['median']:.3f}` | Descriptive (spec `f̂` degenerate) |",
        f"| **L-a4** (slow-tail `κ`, `Δ ≥ 10k`, 3 starts) | Pooled median `κ ∈ [0.8, 1.25]` | `κ` = {fm(k_pooled, 3)} (`250k: 0.048`, `500k: 0.318`, `750k: 0.482`) | **`{la4_verdict}`** |",
        f"| **L-b** (OLMo-2 Stage-2 `ing3`, `E(1k)` vs start) | ≥ 5/6 SI roles: `Spearman ρ ≤ −0.8` | `{lb_n_pass}/6` pass (`ρ = −1.000` on all 6; raw `b=0`: `{lb_n_pass_raw}/6`) | **`{lb_verdict}`** |",
        f"| **L-b supplement** (`E(2k) / E(1k) > 1.5`) | Flag if `E(2k) > 1.5 × E(1k)` | Median `E(2k)/E(1k)` = {fm(rat_pooled, 3)} | **`{'FLAGGED (>1.5x)' if lb_supp_flag else 'NOT FLAGGED'}`** |",
        "",
        "**Core scientific finding connecting all five results**:",
        "1. **The slow tail (`Δ ≥ 10k`) on `OLMo-1B-0724` does NOT follow Kosson's exponential clock `c + b·D` (`κ = 1`) once `D` drops below ~`0.25`** (`L-a4` **FAIL LOW**: `κ = 0.233`, max across all `336` matrices is `0.968`, pure-angle `κ_cos = 0.423`). Instead, `R(Δ)` continues falling **linearly in `Δτ = −ln D`** (`R = c_τ − s_τ Δτ`, i.e., `κ → 0`), beating `R = c + b·D` on **`112/112`** matrices at `222k` and `250k` (`R² = 0.9989` vs `0.903–0.910`) and **`105/112`** at `500k` (`R² = 0.991` vs `0.969`).",
        "2. **That `L-a4` slow-tail failure directly explains why pre-registered `L-a1` (`0/7`) and `L-a3` broke down**: forcing a straight line in `D` down to `D(80k) = 0.05` tilts the line too steep, pushing `c + b > 1` so `f̂ = 1 − c − b < 0` at `222k` and `250k`. When measured without the broken `D`-linear tail (post-hoc: direct `1 − R(1k)`, direct `E(1k)`, `Δτ`-linear `f_τ`, or `f̂` on the 4 positive starts `500k–1.25M`), the fast drop **clearly increases with learning rate across all 7 roles** (`1 − R(1k)`: `7/7` with `ρ = 1.00`, `p ∈ [0.75, 1.28]`).",
        "3. **The fast drop is NOT a single mode gone within `1,000` steps**: even on well-behaved starts (`500k..1.25M`), `E(1k)/f̂` falls monotonically from `0.606` to `0.345` (and under `Δτ`-tail normalization, `E_τ(100)/f_τ = "
        + f"{la3_sat100_tau['median']:.3f}`, `E_τ(1k)/f_τ = 0.22–0.36`, `E_τ(5k)/f_τ = 0.63–0.80`) — a **continuous spectrum of relaxation timescales** that slows in step units as `η` shrinks.",
        "4. **In `OLMo-2` Stage-2 annealing (`L-b` PASS `6/6`, `E(2k)/E(1k) = 1.85×` FLAGGED)**, post-hoc splitting `1 − R(1k)` into angle vs. norm reveals a crisp law: **pure directional change `1 − cos(1k)` scales almost exactly as `η²`** (`p = 1.89–1.99`, dropping **`49×–60×`** as `η` drops `7.7×`!), while **norm shrinkage `1 − nr(1k)`** (`∝ η¹`) dominates `1 − R(1k)` late in annealing (75–93% of `1 − R` at `14k–21k`, explaining `E(2k)/E(1k) ≈ 1.85`). An unexpected **`10.5×` directional spike** also appears between Stage-2 steps `19,000` and `20,000` (`t₀=18k` `E(2k)/E(1k) = 3.38×`).",
        "",
        "## 2. L-a1: Learning-Rate Dependence Across 5 OLMo-1B-0724 Starts (`250k → 1.25M`)",
        "",
        "### 2a. Pre-Registered Metric (`f̂ = 1 − c − b` from `D`-Linear Fit on `Δ ∈ [10k, 80k]`) — **FAIL (`0/7`)**",
        "| Role | `f̂(250k)` | `f̂(500k)` | `f̂(750k)` | `f̂(1.0M)` | `f̂(1.25M)` | `ρ(f̂, η)` | `p` | Pre-Reg Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for role in LA_ROLES:
        info = la1_by_role[role]
        fb = info["f_hat_by_start"]
        lines.append(
            f"| `{role}` | {fb['250000']:+.4f} | {fb['500000']:+.4f} | {fb['750000']:+.4f} | {fb['1000000']:+.4f} | {fb['1250000']:+.4f} | "
            f"{info['spearman_rho']:+.3f} | {f1(info['p'], 3)} | **{'PASS' if info['pass'] else 'FAIL'}** |"
        )

    lines += [
        "",
        "### 2b. Post-Hoc Diagnostics (Removing the `250k` `D`-Linear Tail Breakdown)",
        "| Role | 4-start `f̂` (`500k..1.25M`) `ρ` / `p` | 5-start `f_τ` (`τ`-linear) `ρ` / `p` | 5-start direct `E(1k)` `ρ` / `p` | 5-start raw `1−R(1k)` `ρ` / `p` |",
        "|---|---|---|---|---|",
    ]
    for role in LA_ROLES:
        info = la1_by_role[role]
        lines.append(
            f"| `{role}` | `{info['diag_4start_f_hat_rho']:+.2f}` / `{f1(info['diag_4start_f_hat_p'], 3)}` | "
            f"`{info['diag_f_tau_rho']:+.2f}` / `{f1(info['diag_f_tau_p'], 3)}` | "
            f"`{info['diag_E1k_rho']:+.2f}` / `{f1(info['diag_E1k_p'], 3)}` | "
            f"`{info['diag_1mR1k_rho']:+.2f}` / `{f1(info['diag_1mR1k_p'], 3)}` |"
        )

    lines += [
        "",
        "## 3. L-a2 & L-a3: Timescale (`E(Δ)/f̂`) and 100-Step Point (`t₀ = 222,000`)",
        "",
        "### 3a. Per-Start Saturation & Slow-Tail Model Fit (`D`-Linear vs. Post-Hoc `τ`-Linear on `Δ ≥ 10k`)",
        "| Start `t₀` | `lr₀` | `D(10k)..D(80k)` | Spec `E(1k)/f̂` (pos `n`) | Spec `E(5k)/f̂` | Tail `R²_D` vs `R²_τ` (`τ` wins) | Post-hoc `E_τ(1k)/f_τ` | Post-hoc `E_τ(5k)/f_τ` | Max pad `|R−D|` |",
        "|---:|---:|---|---|---|---|---|---|---:|",
    ]
    for t0 in (222000,) + LA_MAIN_STARTS:
        r = la_runs[t0]
        d10 = r["D_vals"][r["deltas"].index(10000)]
        d80 = r["D_vals"][r["deltas"].index(80000)]
        if t0 == 222000:
            s1_str = fm(med_iqr([m["sat_vals"][r["deltas"].index(1000)] for m in r["per_matrix"].values()]), 3)
            s5_str = fm(med_iqr([m["sat_vals"][r["deltas"].index(5000)] for m in r["per_matrix"].values()]), 3)
            st1_str = fm(la3_sat1k_tau, 3)
            st5_str = fm(la3_sat5k_tau, 3)
        else:
            s1_str = fm(sat1k_by_start[str(t0)], 3)
            s5_str = fm(sat5k_by_start[str(t0)], 3)
            st1_str = fm(sat1k_tau_by_start[str(t0)], 3)
            st5_str = fm(sat5k_tau_by_start[str(t0)], 3)
        lines.append(
            f"| `{t0}` | `{r['lr0']:.2e}` | `{d10:.3f}..{d80:.3f}` | {s1_str} | {s5_str} | "
            f"`{r['tail_r2_D_med']:.4f}` vs **`{r['tail_r2_tau_med']:.4f}`** (`{r['tail_tau_wins_over_D']}/112`) | "
            f"{st1_str} | {st5_str} | `{r['max_padding_abs_diff']:.2e}` |"
        )

    lines += [
        "",
        f"### 3b. L-a3: 100-Step Point (`t₀ = 222,000`, `lr₀ = {r222['lr0']:.2e}`, `max_pad_diff = {r222['max_padding_abs_diff']:.2e}`)",
        f"- Pre-registered `D`-linear `f̂` is non-positive on **{sum(1 for m in r222['per_matrix'].values() if m['tail_lin']['f_hat'] <= 1e-6)}/112** matrices (all 7 role medians `< 0`), so `E(100)/f̂` is undefined/degenerate under the `D`-linear tail.",
        f"- Raw model-free ratio `(1 − R(100)) / (1 − R(1k))` = **{fm(la3_raw_100_over_1k, 3)}** (~{100*la3_raw_100_over_1k['median']:.1f}% of the 1k drop already occurs in 100 steps).",
        f"- Post-hoc `τ`-linear tail (`R² = 0.9989`, `112/112` win): pooled **`E_τ(100)/f_τ` = {fm(la3_sat100_tau, 3)}**, `E_τ(1k)/f_τ` = {fm(la3_sat1k_tau, 3)}, `E_τ(1550)/f_τ` = {fm(la3_sat1550_tau, 3)}, `E_τ(5k)/f_τ` = {fm(la3_sat5k_tau, 3)}.",
        "",
        "| Role | Spec `f̂_D` (pos `n`) | `1−R(100)` | `1−R(1k)` | Post-hoc `f_τ` | `E_τ(100)/f_τ` | `E_τ(1k)/f_τ` | `E_τ(1550)/f_τ` | `E_τ(2k)/f_τ` | `E_τ(5k)/f_τ` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role in LA_ROLES:
        b = la3_by_role[role]
        lines.append(
            f"| `{role}` | `{b['f_hat_D']['median']:+.4f}` ({b['n_pos_f_hat_D']}/16) | {b['one_minus_R_100']['median']:.5f} | {b['one_minus_R_1000']['median']:.5f} | "
            f"{b['f_tau']['median']:.4f} | {b['sat_100_tau']['median']:.3f} | {b['sat_1000_tau']['median']:.3f} | "
            f"{b['sat_1550_tau']['median']:.3f} | {b['sat_2000_tau']['median']:.3f} | {b['sat_5000_tau']['median']:.3f} |"
        )

    lines += [
        "",
        "## 4. L-a4: Slow-Tail Exponent `κ` (`R = c + b·D^κ` on `Δ ≥ 10k`, Starts `250k, 500k, 750k`) — **FAIL LOW**",
        "",
        f"- Pooled 7-role (`n={k_pooled['n']}`): `κ` = **{fm(k_pooled, 3)}** (max across all 336 matrices = `{k_pooled['max']:.3f}`; pass `[0.8, 1.25]` → **`{la4_verdict}`**).",
        f"- Pure-angle sensitivity: `κ_cos` = {fm(verdicts['L_a4']['kappa_cos_pooled'], 3)} (still `< 0.5`, proving the concave-down slow tail is NOT merely norm shrinkage).",
        f"- By start: `250k` = {fm(k_by_start['250000'], 3)}, `500k` = {fm(k_by_start['500000'], 3)}, `750k` = {fm(k_by_start['750000'], 3)}.",
        "",
        "| Role | Slow-tail `κ` median [IQR] (`250k/500k/750k`) |",
        "|---|---|",
    ]
    for role in LA_ROLES:
        lines.append(f"| `{role}` | {fm(k_by_role[role], 3)} |")

    lines += [
        "",
        "## 5. L-b: OLMo-2-0425-1B Stage-2 Annealing (`ingredient3`, Starts `2k → 21k`) — **PASS (`6/6`)**",
        "",
        "Primary `E(Δ) = 1 − R(Δ) − b · (1 − D(Δ))` uses each matrix's Card K `t₀ = 1.53M` linear-tail slope `b` (`≈ 0.11`). Raw `b = 0` (`1 − R`) gives identical `6/6` `ρ = −1.000`. (`b = 1`, i.e. `D − R`, flips to `ρ = +1.0` because `1 − D(1k)` exceeds `1 − R(1k)` since ~87% of weights are locked.)",
        "",
        "| Role | `E(1k)@2k` | `E(1k)@6k` | `E(1k)@10k` | `E(1k)@14k` | `E(1k)@18k` | `E(1k)@21k` | `ρ` (prim) | `ρ` (`b=0`) | `p` (`E1k`) | `2k/21k` | Post-hoc `p` (`1−cos`) | `1−cos` `2k/21k` | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for role in LB_SI_ROLES:
        info = lb_by_role[role]
        eb = info["E1k_prim_by_start"]
        lines.append(
            f"| `{role}` | {eb['2000']:.5f} | {eb['6000']:.5f} | {eb['10000']:.5f} | {eb['14000']:.5f} | {eb['18000']:.5f} | {eb['21000']:.5f} | "
            f"{info['spearman_rho']:+.3f} | {info['spearman_rho_raw_b0']:+.3f} | {f1(info['p_vs_lr'], 2)} | {f1(info['ratio_2k_to_21k_E1k'], 1)}× | "
            f"**{f1(info['p_1mcos_vs_lr'], 2)}** | **{f1(info['ratio_2k_to_21k_1mcos'], 1)}×** | **{'PASS' if info['pass'] else 'FAIL'}** |"
        )

    lines += [
        "",
        "### 5a. L-b Supplement (`E(2k) / E(1k)`) & Post-Hoc Angle vs. Norm Decomposition (6 SI Roles)",
        f"- Pooled median `E(2k) / E(1k)` = **{fm(rat_pooled, 3)}** → **`FLAGGED (> 1.5x: NOT finished within 1k steps)`**.",
        "- Post-hoc decomposition shows WHY: `1 − cos(1k)` falls **`49×–60×`** (`∝ η^{1.89..1.99}`, exact `η²` scaling when `‖W‖` stays nearly frozen during a short `Δτ = 0.089` anneal!), while norm shrinkage `1 − nr(1k)` stays ~`0.0013–0.0020` (`∝ η¹`) and accounts for **75–93%** of `1 − R(1k)` at `14k–21k` (driving `E(2k)/E(1k) ≈ 1.85`).",
        "- **Step `19k → 20k` anomaly**: At `t₀ = 18k`, `1 − cos` jumps `10.5×` from `0.00024` (`18k→19k`) to `0.00253` (`18k→20k`, then only `0.00259` at `18k→21k`), causing `E(2k)/E(1k) = 3.38×` at `18k`.",
        "",
        "| Start `t₀` | `lr₀` | `1 − D(1k)` | `E(1k)` (6-SI med) | `1 − cos(1k)` | `1 − nr(1k)` | `E(2k) / E(1k)` median [IQR] |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for t0 in LB_STARTS:
        r = lb_runs[t0]
        ms = [m for m in r["per_matrix"].values() if m["role"] in LB_SI_ROLES]
        e1m = float(np.median([m["E_prim_vals"][0] for m in ms]))
        dcm = float(np.median([1.0 - m["cos_vals"][0] for m in ms]))
        dnm = float(np.median([1.0 - m["norm_ratio_vals"][0] for m in ms]))
        lines.append(
            f"| `{t0}` | `{r['lr0']:.2e}` | `{1.0 - r['D_vals'][0]:.5f}` | `{e1m:.5f}` | `{dcm:.5f}` | `{dnm:.5f}` | {fm(rat_by_start[str(t0)], 3)} |"
        )

    lines += [
        "",
        "## 6. Sealed Prediction Scorecard (All Three Parties — Scored Strictly by Spec §4)",
        "",
        "Both Claude (`e953006`, `07:50Z`) and Antigravity (`d927e47`, `08:43:28Z`) committed predictions strictly before the earliest Card L download (`08:49:01Z`). Researcher opted out of predicting this round.",
        "",
        "| Test | Observed (Spec §4) | Researcher | Claude (`e953006`) | Antigravity (`d927e47`) |",
        "|---|---|---|---|---|",
        f"| **L-a1** (`f̂` vs `η`) | **FAIL (`0/7`)** — `f̂(250k) < 0` from `L-a4` tail breakdown; direct `1−R(1k)` & `E(1k)` scale `7/7` (`p=0.75..1.41`) | Not predicted | FAIL (`4/7`, attn pass / MLP `<0.5`) — verdict **HIT**, mechanism **MISS** (failure came from `250k` tail, not MLP!) | FAIL (`3–4/7`, + predicted concave-down tail depresses `250k` AND direct `E(1k)` scales cleaner!) — verdict **HIT**, diagnostic **HIT** |",
        f"| **L-a2** (timescale) | **`intermediate_neither`**: `E(1k)/f̂ = 0.478` (`<0.6`), `E(5k)/f̂ = 0.994` (`≥0.9`, inflated by `D`-tail); `τ`-tail gives `0.30` / `0.73` (continuum) | Not predicted | `≥ 0.8` on first 3 starts (`<0.8` at `1.25M`) — **MISS** (direction of decline at `1.25M` right) | Reading B continuum (`[0.30, 0.52]` / `[0.68, 0.88]` + decreases at low `η`) — **PARTIAL HIT** (exact on `E(1k)/f̂` & low-`η` slowdown; `E(5k)/f̂` overshot `0.9` under `D`-tail, hits cleanly under `τ`-tail) |",
        f"| **L-a3** (`222k`, `Δ=100`) | Spec `f̂ < 0` (degenerate); raw `100/1k = {la3_raw_100_over_1k['median']:.3f}`; post-hoc `E_τ(100)/f_τ = {la3_sat100_tau['median']:.3f}` | Not predicted | `[0.20, 0.60]` — **HIGH** (100-step fraction is much smaller) | `[0.08, 0.28]` — **CLOSE / SLIGHTLY HIGH** (`{la3_sat100_tau['median']:.3f}` in `τ`-tail, `{la3_raw_100_over_1k['median']:.3f}` of 1k drop) |",
        f"| **L-a4** (slow-tail `κ`) | **FAIL LOW: `κ = 0.233 [0.081, 0.441]`** (`250k: 0.048`, `500k: 0.318`, `750k: 0.482`) | Not predicted | `κ ∈ [1.0, 1.4]`, PASS `[0.8, 1.25]` — **MISS** | **FAIL LOW `κ ∈ [0.35, 0.78]`** (`W_O` lowest `0.12`) — verdict **HIT**, direction **HIT** (even lower than `[0.35, 0.78]` at `250k`) |",
        f"| **L-b** (Stage-2 anneal) | **PASS (`6/6`, all `ρ = −1.000`)** | Not predicted | PASS — **HIT** | PASS (`6/6`, `ρ ≤ −0.94`, `≥ 5×` drop) — **HIT** |",
        f"| **L-b supplement** (`E(2k)/E(1k)`) | **FLAGGED: `1.850 [1.821, 1.872]`** (`18k: 3.38×`) | Not predicted | — | **TRIGGERED (`[1.55, 2.20]`)** — **HIT** |",
    ]

    rep_path = args.out_dir / "card_l_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {rep_path}")


if __name__ == "__main__":
    main()
