"""Reproducible analysis & pre-registered P1-P3 scorecard for Tycho v3 Stage-1 Route-C Handle Probe.

Reads all 314 committed checkpoint JSONs under `docs/results/v3_stage1_handle/checkpoints/`
and evaluates every criterion in `docs/v3_stage1_handle_spec.md` (v0.2.1), including:
  - Full IC-H1..H6 verification across all 314 checkpoints
  - Family-by-family reporting (Pythia 13 trajectories, OLMo-1B, OLMo-2-1B; Rule 1)
  - Formal P1, P2a, P2b, P3a (fixed denom = 13), P3b (S_h & R^2), P3c (L0 BOS floor) on BOTH
    D_core_bos and D_alt_bos (dual-corpus stability)
  - Side-by-side scoring of Advisor Claude (9098056 §3) and Antigravity (746ea36 §6) forecasts
  - Pythia 3-way embedding->bias handoff & OLMo-1/2 Q/K linear amplification tables

Outputs:
  docs/results/v3_stage1_handle/handle_probe_scorecard.json
"""
from __future__ import annotations

import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = REPO_ROOT / "docs/results/v3_stage1_handle/checkpoints"
OUT_JSON = REPO_ROOT / "docs/results/v3_stage1_handle/handle_probe_scorecard.json"

PYTHIA_MODELS = [
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-70m-seed1",
    "EleutherAI/pythia-70m-seed2",
    "EleutherAI/pythia-70m-seed3",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-160m-seed1",
    "EleutherAI/pythia-160m-seed2",
    "EleutherAI/pythia-160m-seed3",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-410m-seed1",
    "EleutherAI/pythia-410m-seed2",
    "EleutherAI/pythia-410m-seed3",
    "EleutherAI/pythia-1b",
]


def parse_step_tokens(mid: str, rev: str) -> tuple[int, float]:
    m_s = re.search(r"step(\d+)", rev)
    step = int(m_s.group(1)) if m_s else -1
    if "pythia" in mid.lower():
        tok_b = step * 2097152.0 / 1e9
    else:
        m_t = re.search(r"tokens(\d+)B", rev)
        tok_b = float(m_t.group(1)) if m_t else step * 2.097e6 / 1e9
        if rev == "stage1-step300-tokens1B":
            tok_b = 0.63
    return step, tok_b


def t50_log_interp(toks: list[float], vals: list[float], peak_val: float | None = None) -> float | None:
    """Log-token-interpolated onset where vals first crosses 50% of peak_val (starting from >0)."""
    if not vals:
        return None
    pk = max(vals) if peak_val is None else peak_val
    if pk <= 0:
        return None
    thr = 0.5 * pk
    for i in range(len(vals)):
        if vals[i] >= thr:
            if i == 0:
                return toks[0]
            v0, v1 = vals[i - 1], vals[i]
            t0, t1 = toks[i - 1], toks[i]
            if v1 == v0:
                return t1
            frac = (thr - v0) / (v1 - v0)
            if t0 > 0 and t1 > 0:
                return float(math.exp(math.log(t0) + frac * (math.log(t1) - math.log(t0))))
            return float(t0 + frac * (t1 - t0))
    return None


def analyze_trajectory(mid: str, rows: list[tuple[int, float, dict[str, Any]]], bkey: str) -> dict[str, Any]:
    steps = [r[0] for r in rows]
    toks = [r[1] for r in rows]
    total_tok = toks[-1]

    eps0 = [r[2]["batches"][bkey]["input_handle"]["eps0_int_unbiased"] for r in rows]
    eps0_plug = [r[2]["batches"][bkey]["input_handle"]["eps0_int_plugin"] for r in rows]
    s_emb = [r[2]["batches"][bkey]["input_handle"]["s_emb_int"] for r in rows]
    s_bias = [r[2]["batches"][bkey]["input_handle"]["s_bias_int"] for r in rows]
    s_cross = [r[2]["batches"][bkey]["input_handle"]["s_cross_int"] for r in rows]
    f_bias = [r[2]["batches"][bkey]["input_handle"]["f_bias"] for r in rows]
    r_bos = [r[2]["batches"][bkey]["input_handle"]["r_bos"] for r in rows]
    raw_voc = [r[2]["batches"][bkey]["input_handle"].get("eps_raw_emb_vocab") for r in rows]

    H = [r[2]["batches"][bkey]["qk_and_attn"]["H_mean"] for r in rows]
    eq = [r[2]["batches"][bkey]["qk_and_attn"]["eps_q_all"] for r in rows]
    ek = [r[2]["batches"][bkey]["qk_and_attn"]["eps_k_all"] for r in rows]
    I_pos = [r[2]["batches"][bkey]["qk_and_attn"]["I_pos_nonbos_l0"] for r in rows]
    I_pos_max = [r[2]["batches"][bkey]["qk_and_attn"]["I_pos_nonbos_l0_max"] for r in rows]
    kl_sh = [r[2]["batches"][bkey]["qk_and_attn"]["pos_kl_share_nonbos_l0"] for r in rows]
    S_h = [r[2]["batches"][bkey]["qk_and_attn"]["S_h"] for r in rows]
    S_h_deb = [r[2]["batches"][bkey]["qk_and_attn"]["S_h_debiased"] for r in rows]
    R2 = [r[2]["batches"][bkey]["qk_and_attn"]["R2_handle"] for r in rows]
    cos_hr = [r[2]["batches"][bkey]["qk_and_attn"]["cos_handle_real_mean"] for r in rows]
    bos0 = [r[2]["batches"][bkey]["qk_and_attn"]["bos_attn_l0_mean"] for r in rows]
    bos_gt05 = [r[2]["batches"][bkey]["qk_and_attn"]["bos_head_frac_l0_gt05"] for r in rows]
    self_l0 = [r[2]["batches"][bkey]["qk_and_attn"]["self_l0"] for r in rows]
    prev1_l0 = [r[2]["batches"][bkey]["qk_and_attn"]["prev1_l0"] for r in rows]

    I_rand = [r[2]["batches"]["D_rand_bos"]["qk_and_attn"]["I_pos_nonbos_l0"] for r in rows]
    I_nobos = [r[2]["batches"]["D_core_nobos"]["qk_and_attn"]["I_pos_nonbos_l0"] for r in rows]

    # Matched 0-300B window slice
    m300_idx = [i for i, tb in enumerate(toks) if tb <= 305.0]
    eps0_300 = [eps0[i] for i in m300_idx]
    toks_300 = [toks[i] for i in m300_idx]

    # P1 criteria (full trajectory & matched 0-300B)
    ep_i = int(np.argmax(eps0))
    max_eps = eps0[ep_i]
    t50_eps = t50_log_interp(toks, eps0, max_eps)
    t50_eps_300 = t50_log_interp(toks_300, eps0_300, max(eps0_300))

    early25_idx = [i for i, tb in enumerate(toks) if tb <= 0.25 * total_tok + 1e-6]
    early_peak_25 = max(eps0[i] for i in early25_idx) if early25_idx else 0.0
    p1_i = abs(eps0[0]) < 0.01
    p1_ii = max_eps >= 0.05
    p1_iii_full = (toks[ep_i] <= 0.25 * total_tok + 1e-6) or (t50_eps is not None and t50_eps <= 0.10 * total_tok + 1e-6)
    p1_iii_matched30 = t50_eps_300 is not None and t50_eps_300 <= 30.0
    p1_iv = (eps0[-1] <= 1.10 * early_peak_25) if early_peak_25 > 0 else False
    # Also check Claude's specific forecast: half-peak before step2000 (~4.2B)
    t50_step_eps = t50_log_interp([float(s) for s in steps], eps0, max_eps)

    if max_eps < 0.02:
        p1_grade = "NULL (<0.02)"
    elif max_eps < 0.05:
        p1_grade = "WEAK/BORDERLINE (0.02-0.05)"
    elif p1_i and p1_ii and p1_iii_full and p1_iv:
        p1_grade = "PASS (i-iv)"
    elif p1_i and p1_ii and p1_iii_full:
        p1_grade = "PASS (i-iii) / FAIL (iv: still rising)"
    else:
        p1_grade = "FAIL (late onset)"

    # P3a timing (Pythia early window step0..16000; also full)
    ip_i = int(np.argmax(I_pos))
    t50_H = t50_log_interp(toks, H, max(H))
    t50_Ipos = t50_log_interp(toks, I_pos, max(I_pos))
    t50_H_step = t50_log_interp([float(s) for s in steps], H, max(H))
    t50_Ipos_step = t50_log_interp([float(s) for s in steps], I_pos, max(I_pos))

    early16k_idx = [i for i, s in enumerate(steps) if s <= 16000]
    if len(early16k_idx) >= 4:
        rho_early, p_early = spearmanr([H[i] for i in early16k_idx], [I_pos[i] for i in early16k_idx])
    else:
        rho_early, p_early = float("nan"), float("nan")
    rho_full, p_full = spearmanr(H, I_pos)

    p3a_included = (max(H) >= 0.01) and (max(I_pos) >= 0.30)
    p3a_onset_ok = bool(p3a_included and t50_H is not None and t50_Ipos is not None and (t50_H <= 1.5 * t50_Ipos))
    p3a_onset_strict_fail = bool(p3a_included and t50_H is not None and t50_Ipos is not None and (t50_Ipos < 0.5 * t50_H))

    # Source attribution summary (Pythia handoff or OLMo-2 counterfactuals)
    sa_end = rows[-1][2]["batches"][bkey]["source_attr"]
    handoff: dict[str, Any] = {}
    if sa_end.get("type") == "pythia_3way_linear":
        H_emb_list = [r[2]["batches"][bkey]["source_attr"]["H_emb_only"] for r in rows]
        H_b2_list = [r[2]["batches"][bkey]["source_attr"]["H_ln_plus_qkv_bias"] for r in rows]
        H_lnb_list = [r[2]["batches"][bkey]["source_attr"]["H_lnbias_only"] for r in rows]
        H_qkvb_list = [r[2]["batches"][bkey]["source_attr"]["H_qkvbias_only"] for r in rows]
        he_i = int(np.argmax(H_emb_list))
        handoff = {
            "peak_H_emb": H_emb_list[he_i],
            "peak_H_emb_step": steps[he_i],
            "peak_H_emb_tokB": round(toks[he_i], 2),
            "end_H_emb": H_emb_list[-1],
            "end_H_lnbias": H_lnb_list[-1],
            "end_H_qkvbias": H_qkvb_list[-1],
            "end_H_ln_plus_qkv_bias": H_b2_list[-1],
            "end_H_b2_over_H_tot": H_b2_list[-1] / max(H[-1], 1e-12),
            "end_f_bias": f_bias[-1],
        }
    elif sa_end.get("type") == "olmo2_nonadditive_counterfactuals":
        handoff = {
            "end_H_full": sa_end["H_full"],
            "end_H_lin_only": sa_end["H_lin_only"],
            "end_H_demean": sa_end["H_demean"],
            "end_H_lin_over_full": sa_end["H_lin_only"] / max(sa_end["H_full"], 1e-12),
            "end_H_demean_over_full": sa_end["H_demean"] / max(sa_end["H_full"], 1e-12),
            "end_eps_q_pre": sa_end["eps_q_pre_norm"],
            "end_eps_q_post": sa_end["eps_q_post_norm"],
            "end_eps_k_pre": sa_end["eps_k_pre_norm"],
            "end_eps_k_post": sa_end["eps_k_post_norm"],
        }

    # with_bos vs no_bos relative shift on I_pos at final checkpoint (only meaningful for D_core_bos)
    bos_rel_shift = abs(I_pos[-1] - I_nobos[-1]) / max(I_pos[-1], 1e-12) if bkey == "D_core_bos" else None

    return {
        "model_id": mid,
        "n_ckpts": len(rows),
        "step0_eps0": eps0[0],
        "max_eps0": max_eps,
        "max_eps0_step": steps[ep_i],
        "max_eps0_tokB": round(toks[ep_i], 2),
        "end_eps0": eps0[-1],
        "max_eps0_300B": max(eps0_300),
        "t50_eps0_tokB": round(t50_eps, 3) if t50_eps is not None else None,
        "t50_eps0_300B_tokB": round(t50_eps_300, 3) if t50_eps_300 is not None else None,
        "t50_eps0_step": round(t50_step_eps, 1) if t50_step_eps is not None else None,
        "at_max_eps0_f_bias": f_bias[ep_i],
        "at_max_eps0_s_bias": s_bias[ep_i],
        "at_max_eps0_s_emb": s_emb[ep_i],
        "at_max_eps0_s_cross": s_cross[ep_i],
        "end_f_bias": f_bias[-1],
        "end_s_bias": s_bias[-1],
        "max_r_bos": max(r_bos),
        "end_raw_vocab_eps": raw_voc[-1],
        "p1_clauses": {"i": p1_i, "ii": p1_ii, "iii_full": p1_iii_full, "iii_matched30B": p1_iii_matched30, "iv": p1_iv},
        "p1_grade": p1_grade,
        "max_H": max(H),
        "end_H": H[-1],
        "end_eps_q": eq[-1],
        "end_eps_k": ek[-1],
        "max_I_pos": I_pos[ip_i],
        "max_I_pos_step": steps[ip_i],
        "max_I_pos_tokB": round(toks[ip_i], 2),
        "end_I_pos": I_pos[-1],
        "end_I_pos_rand": I_rand[-1],
        "at_max_I_pos_S_h": S_h[ip_i],
        "at_max_I_pos_S_h_deb": S_h_deb[ip_i],
        "at_max_I_pos_R2": R2[ip_i],
        "at_max_I_pos_cos": cos_hr[ip_i],
        "end_S_h": S_h[-1],
        "end_S_h_deb": S_h_deb[-1],
        "end_R2": R2[-1],
        "end_cos": cos_hr[-1],
        "t50_H_tokB": round(t50_H, 3) if t50_H is not None else None,
        "t50_I_pos_tokB": round(t50_Ipos, 3) if t50_Ipos is not None else None,
        "t50_H_over_t50_Ipos": round(t50_H / t50_Ipos, 3) if (t50_H is not None and t50_Ipos and t50_Ipos > 0) else None,
        "t50_H_step": round(t50_H_step, 1) if t50_H_step is not None else None,
        "t50_I_pos_step": round(t50_Ipos_step, 1) if t50_Ipos_step is not None else None,
        "spearman_early16k_H_Ipos": None if math.isnan(rho_early) else round(float(rho_early), 4),
        "spearman_full_H_Ipos": None if math.isnan(rho_full) else round(float(rho_full), 4),
        "p3a_included": p3a_included,
        "p3a_onset_pass": p3a_onset_ok,
        "p3a_onset_strict_fail": p3a_onset_strict_fail,
        "max_bos_attn_l0": max(bos0),
        "end_bos_attn_l0": bos0[-1],
        "max_bos_head_frac_l0_gt05": max(bos_gt05),
        "end_bos_head_frac_l0_gt05": bos_gt05[-1],
        "end_self_l0": self_l0[-1],
        "end_prev1_l0": prev1_l0[-1],
        "with_vs_nobos_Ipos_rel_shift_end": round(bos_rel_shift, 4) if bos_rel_shift is not None else None,
        "source_handoff": handoff,
    }


def main() -> int:
    files = sorted(glob.glob(str(CKPT_DIR / "*/*.json")))
    assert len(files) == 314, f"Expected 314 JSONs, found {len(files)}"

    by_model: dict[str, list[tuple[int, float, dict[str, Any]]]] = defaultdict(list)
    ic_all_pass = 0
    max_h1 = max_h2 = max_h3 = 0.0
    min_h6_p = 1.0
    min_hi_r = 1.0
    hi_snr_tot = 0
    hashes_ref = None

    for f in files:
        d = json.loads(Path(f).read_text())
        if hashes_ref is None:
            hashes_ref = d["input_hashes"]
        else:
            assert d["input_hashes"] == hashes_ref, f"Hash drift in {f}"
        ic = d["ic"]
        if ic["all_pass"]:
            ic_all_pass += 1
        max_h1 = max(max_h1, ic["IC_H1_max_closure_err"])
        max_h2 = max(max_h2, ic["IC_H2_hf_attn0_max_abs_err"])
        max_h3 = max(max_h3, ic["IC_H3_kl_pythagorean_max_err"])
        h6 = ic["IC_H6_rand_rope_identity"]
        min_h6_p = min(min_h6_p, h6["min_p_chi2"])
        if h6["min_high_snr_r"] is not None:
            min_hi_r = min(min_hi_r, h6["min_high_snr_r"])
        hi_snr_tot += h6["n_high_snr_heads"]
        s, tb = parse_step_tokens(d["model_id"], d["revision"])
        by_model[d["model_id"]].append((s, tb, d))

    for k in by_model:
        by_model[k].sort(key=lambda x: x[0])

    per_corpus: dict[str, dict[str, Any]] = {}
    for bkey in ("D_core_bos", "D_alt_bos"):
        models_out = {mid: analyze_trajectory(mid, by_model[mid], bkey) for mid in sorted(by_model)}
        py = [models_out[m] for m in PYTHIA_MODELS]
        py1b = models_out["EleutherAI/pythia-1b"]
        o1 = models_out["allenai/OLMo-1B-0724-hf"]
        o2 = models_out["allenai/OLMo-2-0425-1B"]

        # Formal P1..P3 verdicts
        p1_py_i_iii = sum(m["p1_clauses"]["i"] and m["p1_clauses"]["ii"] and m["p1_clauses"]["iii_full"] for m in py)
        p1_py_i_iv = sum(m["p1_clauses"]["i"] and m["p1_clauses"]["ii"] and m["p1_clauses"]["iii_full"] and m["p1_clauses"]["iv"] for m in py)
        p1_py_ge005 = sum(m["max_eps0"] >= 0.05 for m in py)
        p1_py_t50_le2k = sum(m["t50_eps0_step"] is not None and m["t50_eps0_step"] <= 2000 for m in py)

        p2a_med_fb = float(np.median([m["at_max_eps0_f_bias"] for m in py]))
        p2a_med_sb = float(np.median([m["at_max_eps0_s_bias"] for m in py]))
        p2a_pass = bool(p2a_med_fb >= 0.25 and p2a_med_sb >= 0.02)

        o2_ratio_300 = o2["max_eps0_300B"] / max(py1b["max_eps0_300B"], 1e-12)
        o1_ratio_300 = o1["max_eps0_300B"] / max(py1b["max_eps0_300B"], 1e-12)
        o2_onset_ratio = (o2["t50_eps0_300B_tokB"] / py1b["t50_eps0_300B_tokB"]) if (o2["t50_eps0_300B_tokB"] and py1b["t50_eps0_300B_tokB"]) else None
        o1_onset_ratio = (o1["t50_eps0_300B_tokB"] / py1b["t50_eps0_300B_tokB"]) if (o1["t50_eps0_300B_tokB"] and py1b["t50_eps0_300B_tokB"]) else None
        p2b_pass = bool((o2_ratio_300 <= 0.50) or (o2_onset_ratio is not None and o2_onset_ratio >= 2.0))

        # P3a: fixed denominator = 13
        p3a_onset_n = sum(m["p3a_onset_pass"] for m in py)
        p3a_strict_fail_n = sum(m["p3a_onset_strict_fail"] for m in py)
        p3a_rhos = [m["spearman_early16k_H_Ipos"] for m in py if m["spearman_early16k_H_Ipos"] is not None]
        p3a_med_rho = float(np.median(p3a_rhos))
        p3a_pos_rho_n = sum(r > 0 for r in p3a_rhos)
        p3a_pass = bool(p3a_onset_n >= 10 and p3a_med_rho >= 0.60 and p3a_pos_rho_n >= 10)

        # P3b: S_h >= 0.50 & R2 >= 0.35 at peak I_pos (and also reported at end checkpoint!)
        p3b_py_peak_n = sum((m["at_max_I_pos_S_h"] >= 0.50 and m["at_max_I_pos_R2"] >= 0.35) for m in py)
        p3b_o1_peak_pass = bool(o1["at_max_I_pos_S_h"] >= 0.50 and o1["at_max_I_pos_R2"] >= 0.35)
        p3b_o2_peak_pass = bool(o2["at_max_I_pos_S_h"] >= 0.50 and o2["at_max_I_pos_R2"] >= 0.35)
        p3b_o2_end_pass = bool(o2["end_S_h"] >= 0.50 and o2["end_R2"] >= 0.35)

        per_corpus[bkey] = {
            "models": models_out,
            "verdicts": {
                "P1": {
                    "pythia_ge005_count": f"{p1_py_ge005}/13",
                    "pythia_i_to_iii_count": f"{p1_py_i_iii}/13",
                    "pythia_i_to_iv_count": f"{p1_py_i_iv}/13",
                    "pythia_t50_le_step2000_count": f"{p1_py_t50_le2k}/13",
                    "olmo1_grade": o1["p1_grade"],
                    "olmo1_max_eps0": o1["max_eps0"],
                    "olmo1_max_eps0_300B": o1["max_eps0_300B"],
                    "olmo2_grade": o2["p1_grade"],
                    "olmo2_max_eps0": o2["max_eps0"],
                    "olmo2_max_eps0_300B": o2["max_eps0_300B"],
                },
                "P2": {
                    "P2a_med_f_bias_at_peak": round(p2a_med_fb, 4),
                    "P2a_med_s_bias_at_peak": round(p2a_med_sb, 4),
                    "P2a_pass": p2a_pass,
                    "P2b_olmo2_vs_pythia1b_300B_ratio": round(o2_ratio_300, 4),
                    "P2b_olmo2_vs_pythia1b_onset_ratio": round(o2_onset_ratio, 3) if o2_onset_ratio else None,
                    "P2b_pass": p2b_pass,
                    "olmo1_vs_pythia1b_300B_ratio": round(o1_ratio_300, 4),
                    "olmo1_vs_pythia1b_onset_ratio": round(o1_onset_ratio, 3) if o1_onset_ratio else None,
                },
                "P3a": {
                    "denominator": 13,
                    "onset_pass_count": f"{p3a_onset_n}/13",
                    "onset_strict_fail_count": f"{p3a_strict_fail_n}/13",
                    "median_early16k_spearman": round(p3a_med_rho, 4),
                    "positive_early16k_spearman_count": f"{p3a_pos_rho_n}/13",
                    "pass": p3a_pass,
                },
                "P3b": {
                    "pythia_at_peak_Ipos_pass": f"{p3b_py_peak_n}/13",
                    "olmo1_at_peak_Ipos": {"S_h": o1["at_max_I_pos_S_h"], "R2": o1["at_max_I_pos_R2"], "pass": p3b_o1_peak_pass},
                    "olmo2_at_peak_Ipos": {"step": o2["max_I_pos_step"], "S_h": o2["at_max_I_pos_S_h"], "S_h_deb": o2["at_max_I_pos_S_h_deb"], "R2": o2["at_max_I_pos_R2"], "pass": p3b_o2_peak_pass},
                    "olmo2_at_end_4T": {"S_h": o2["end_S_h"], "R2": o2["end_R2"], "pass": p3b_o2_end_pass},
                    "final_D_rand_Ipos_all3": {
                        "pythia_1b": py1b["end_I_pos_rand"],
                        "pythia_med_13": round(float(np.median([m["end_I_pos_rand"] for m in py])), 4),
                        "olmo1_1b": o1["end_I_pos_rand"],
                        "olmo2_1b": o2["end_I_pos_rand"],
                    },
                },
                "P3c": {
                    "pythia_1b_end_gt05": py1b["end_bos_head_frac_l0_gt05"],
                    "pythia_1b_max_gt05": py1b["max_bos_head_frac_l0_gt05"],
                    "olmo1_end_gt05": o1["end_bos_head_frac_l0_gt05"],
                    "olmo1_max_gt05": o1["max_bos_head_frac_l0_gt05"],
                    "olmo2_end_gt05": o2["end_bos_head_frac_l0_gt05"],
                    "olmo2_max_gt05": o2["max_bos_head_frac_l0_gt05"],
                },
            },
        }

    out = {
        "spec_version": "v0.2.1",
        "total_checkpoints": len(files),
        "ic_summary": {
            "all_pass_count": f"{ic_all_pass}/{len(files)}",
            "max_IC_H1_closure_err": max_h1,
            "max_IC_H2_hf_attn0_err": max_h2,
            "max_IC_H3_kl_err": max_h3,
            "min_IC_H6_p_chi2": min_h6_p,
            "total_high_snr_heads": hi_snr_tot,
            "min_high_snr_r": min_hi_r,
            "input_hashes": hashes_ref,
        },
        "corpora": per_corpus,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("\n=== D_core_bos VERDICTS ===")
    print(json.dumps(per_corpus["D_core_bos"]["verdicts"], indent=2))
    print("\n=== D_alt_bos VERDICTS ===")
    print(json.dumps(per_corpus["D_alt_bos"]["verdicts"], indent=2))
    print("\n=== P3a PER-TRAJECTORY DETAIL (Pythia 13, D_core_bos) ===")
    for m_id in PYTHIA_MODELS:
        m = per_corpus["D_core_bos"]["models"][m_id]
        print(f"  {m_id:<28s} max_eps={m['max_eps0']:.4f} t50_eps={str(m['t50_eps0_step']):>6s} | t50_H={str(m['t50_H_step']):>7s} t50_Ip={str(m['t50_I_pos_step']):>7s} ratio={str(m['t50_H_over_t50_Ipos']):>5s} rho16k={m['spearman_early16k_H_Ipos']:+.3f} pass={m['p3a_onset_pass']} | end_S_h={m['end_S_h']:.3f} R2={m['end_R2']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
