"""Exact audit & pre-registered scorecard for Tycho v3 Stage 2 v2.1 (6-arm de-confounding wave, Seed 42).

Reads the 6 committed metrics.jsonl + run_meta.json files under docs/results/v3_stage2/v2_seed42/,
verifies instrument integrity (IC-v3.2, eval sizes, optimizer WD isolation on q/k/final_norm),
computes WD-clock curves, and scores EVERY pre-registered directional prediction from
docs/v3_stage2_spec.md (Claude vs Antigravity) literally without post-hoc threshold changes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "docs" / "results" / "v3_stage2" / "v2_seed42"

ARM_ORDER = [
    "post_olmo2_s42",
    "post_olmo2_nowd_s42",
    "post_olmo2_wd02_s42",
    "post_scale_emb_s42",
    "post_l0_gamma_s42",
    "post_matched_gamma_s42",
]


def load_run(tag: str) -> tuple[dict, List[dict]]:
    d = DATA_DIR / tag
    meta = json.loads((d / "run_meta.json").read_text())
    rows = [json.loads(ln) for ln in (d / "metrics.jsonl").read_text().splitlines() if ln.strip()]
    return meta, rows


def cosine_lr_integral(total_steps: int, warmup_steps: int, peak_lr: float, min_ratio: float = 0.1) -> Dict[int, float]:
    """Exact discrete sum_{t=0}^{step-1} lr(t) matching train_stage2.py."""
    out = {0: 0.0}
    acc = 0.0
    for s in range(total_steps):
        if s < warmup_steps:
            lr = peak_lr * float(s + 1) / max(1, warmup_steps)
        else:
            prog = min(1.0, float(s - warmup_steps) / max(1, total_steps - warmup_steps))
            lr = peak_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))
        acc += lr
        out[s + 1] = acc
    return out


def mean_block_gamma(row: dict) -> float:
    return float(np.mean(row["gamma_attn"] + row["gamma_mlp"]))


def mean_attn_gamma(row: dict) -> float:
    return float(np.mean(row["gamma_attn"]))


def mean_mlp_gamma(row: dict) -> float:
    return float(np.mean(row["gamma_mlp"]))


def mean_qk_norm(row: dict, key: str) -> float:
    vals = row.get(key)
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def row_at_step(rows: List[dict], step: int) -> dict:
    for r in rows:
        if int(r["step"]) == step:
            return r
    raise KeyError(f"step={step} not found")


def main() -> None:
    runs: Dict[str, tuple[dict, List[dict]]] = {tag: load_run(tag) for tag in ARM_ORDER}

    # 1. Integrity & metadata audit
    print("=" * 110)
    print("1. METADATA & INSTRUMENT INTEGRITY AUDIT (v2.1 Seed 42)")
    print("=" * 110)
    integrity: Dict[str, Any] = {}
    for tag in ARM_ORDER:
        meta, rows = runs[tag]
        steps = [int(r["step"]) for r in rows]
        ic_max = max(float(r["ic_v3_2_max_rel_err"]) for r in rows)
        r_end = rows[-1]
        q_end = mean_qk_norm(r_end, "gamma_q_norm")
        k_end = mean_qk_norm(r_end, "gamma_k_norm")
        f_end = float(r_end.get("gamma_final_norm", float("nan")))
        m_blk_min = min(mean_block_gamma(r) for r in rows)
        m_blk_end = mean_block_gamma(r_end)
        integrity[tag] = {
            "n_rows": len(rows),
            "unique_steps": len(set(steps)) == len(steps),
            "last_step": steps[-1],
            "val_seqs": meta["val_seqs"],
            "diag_seqs": meta["diag_seqs"],
            "peak_lr": meta["peak_lr"],
            "weight_decay": meta["weight_decay"],
            "gamma_wd": meta["gamma_wd"],
            "embed_scale": meta["embed_scale"],
            "ic_max": ic_max,
            "q_norm_end": round(q_end, 4),
            "k_norm_end": round(k_end, 4),
            "final_norm_end": round(f_end, 4),
            "mean_block_gamma_min": round(m_blk_min, 4),
            "mean_block_gamma_end": round(m_blk_end, 4),
            "wall_min": round(r_end["wall_s"] / 60.0, 2),
        }
        print(
            f"{tag:24s} | rows={len(rows):2d} uniq={len(set(steps))==len(steps)} "
            f"| val={meta['val_seqs']} diag={meta['diag_seqs']} g_wd={meta['gamma_wd']:.1f} escale={meta['embed_scale']:4.1f} "
            f"| q={q_end:.3f} k={k_end:.3f} fn={f_end:.3f} | blk_g_end={m_blk_end:.3f} | ic_max={ic_max:.1e}"
        )

    # 2. Exact WD-clock verification
    lr_int = cosine_lr_integral(15260, 400, 2e-3, 0.1)
    int_lr_end = lr_int[15260]
    print("\n" + "=" * 110)
    print(f"2. WEIGHT-DECAY CLOCK CHECK (total int_lr = {int_lr_end:.4f})")
    print("=" * 110)
    wd_clock: Dict[str, Any] = {}
    for tag in ["post_olmo2_nowd_s42", "post_olmo2_s42", "post_olmo2_wd02_s42", "post_scale_emb_s42"]:
        meta, rows = runs[tag]
        gwd = float(meta["gamma_wd"])
        r_end = rows[-1]
        obs_all = mean_block_gamma(r_end)
        obs_attn = mean_attn_gamma(r_end)
        obs_mlp = mean_mlp_gamma(r_end)
        pred_exp = math.exp(-gwd * int_lr_end)
        ratio = obs_all / pred_exp
        wd_clock[tag] = {
            "gamma_wd": gwd,
            "int_lr_end": round(int_lr_end, 4),
            "exp_pred": round(pred_exp, 4),
            "obs_mean_block_gamma": round(obs_all, 4),
            "obs_mean_attn_gamma": round(obs_attn, 4),
            "obs_mean_mlp_gamma": round(obs_mlp, 4),
            "obs_over_exp": round(ratio, 4),
            "obs_gA0": round(r_end["gamma_attn"][0], 4),
            "obs_emb_rms": round(r_end["eff_embed_rms"], 4),
            "obs_R0_end": round(r_end["R_0"], 4),
        }
        print(
            f"{tag:24s} | g_wd={gwd:.1f} | exp(-wd*int_lr)={pred_exp:.4f} | obs_blk={obs_all:.4f} "
            f"(attn={obs_attn:.4f}, mlp={obs_mlp:.4f}) | ratio={ratio:.3f} | gA0={r_end['gamma_attn'][0]:.4f} emb={r_end['eff_embed_rms']:.4f} R0={r_end['R_0']:.3f}"
        )

    # 3. Full val_bpb trajectory & delta vs post_olmo2
    base_meta, base_rows = runs["post_olmo2_s42"]
    steps_grid = [int(r["step"]) for r in base_rows]
    print("\n" + "=" * 110)
    print("3. VALIDATION BPB ADVANTAGE vs DEFAULT post_olmo2 (Δ = candidate - post_olmo2; negative = candidate BETTER)")
    print("=" * 110)
    hdr = f"{'Step':>6s} {'Tok(M)':>7s} {'int_lr':>6s} | {'olmo2':>7s} | " + " | ".join(
        f"{t.replace('_s42','').replace('post_',''):>13s}" for t in ARM_ORDER[1:]
    )
    print(hdr)
    print("-" * len(hdr))
    delta_table: List[dict] = []
    for s in steps_grid:
        rb = row_at_step(base_rows, s)
        b_bpb = float(rb["val_bpb"])
        tok_m = rb["tokens"] / 1e6
        entry = {"step": s, "tokens_M": round(tok_m, 2), "int_lr": round(lr_int[s], 3), "post_olmo2": round(b_bpb, 5)}
        cells = []
        for tag in ARM_ORDER[1:]:
            rc = row_at_step(runs[tag][1], s)
            d = float(rc["val_bpb"]) - b_bpb
            entry[tag] = {"val_bpb": round(float(rc["val_bpb"]), 5), "delta": round(d, 5)}
            cells.append(f"{d:+13.5f}")
        delta_table.append(entry)
        print(f"{s:6d} {tok_m:7.1f} {lr_int[s]:6.2f} | {b_bpb:7.4f} | " + " | ".join(cells))

    # 4. Exact key mechanistic summary for all 6 arms
    print("\n" + "=" * 110)
    print("4. MECHANISTIC SUMMARY (6 ARMS, Seed 42, val_seqs=1024, diag_seqs=64)")
    print("=" * 110)
    mech: Dict[str, Any] = {}
    b_400 = float(row_at_step(base_rows, 400)["val_bpb"])
    b_end = float(base_rows[-1]["val_bpb"])
    for tag in ARM_ORDER:
        meta, rows = runs[tag]
        r400 = row_at_step(rows, 400)
        r2000 = row_at_step(rows, 2000)
        rend = rows[-1]
        lead_26m = b_400 - float(r400["val_bpb"])  # positive = beats post_olmo2!
        lead_end = b_end - float(rend["val_bpb"])  # positive = beats post_olmo2!
        delta_end = float(rend["val_bpb"]) - b_end
        max_dA0 = max(float(r["dA0"]) for r in rows)
        max_dA1_dM1 = max(float(r["dA1"]) + float(r["dM1"]) for r in rows)
        max_dA1 = max(float(r["dA1"]) for r in rows)
        max_dM1 = max(float(r["dM1"]) for r in rows)
        min_cosA = min(float(r["min_cosA_stream"]) for r in rows)
        peak_E_sL0 = max(float(r["E_same_L0"]) for r in rows)
        peak_E_sL1 = max(float(r.get("E_same_L1", 0.0)) for r in rows)
        min_blk_g = min(mean_block_gamma(r) for r in rows)
        end_blk_g = mean_block_gamma(rend)
        # Check which layer holds max dA + dM at end
        end_layer_tot = [float(a) + float(m) for a, m in zip(rend["dA"], rend["dM"])]
        top_layer = int(np.argmax(end_layer_tot))
        mech[tag] = {
            "val_bpb_26M": round(float(r400["val_bpb"]), 5),
            "lead_26M_vs_olmo2": round(lead_26m, 5),
            "val_bpb_end": round(float(rend["val_bpb"]), 5),
            "delta_bpb_end": round(delta_end, 5),
            "lead_end_vs_olmo2": round(lead_end, 5),
            "mean_block_gamma_min": round(min_blk_g, 4),
            "mean_block_gamma_end": round(end_blk_g, 4),
            "R0_start": round(float(rows[0]["R_0"]), 4),
            "R0_end": round(float(rend["R_0"]), 4),
            "eff_emb_end": round(float(rend["eff_embed_rms"]), 4),
            "gA0_end": round(float(rend["gamma_attn"][0]), 4),
            "gA1_end": round(float(rend["gamma_attn"][1]), 4),
            "max_dA0": round(max_dA0, 4),
            "end_dA0": round(float(rend["dA0"]), 4),
            "max_dA1": round(max_dA1, 4),
            "max_dM1": round(max_dM1, 4),
            "max_dA1_plus_dM1": round(max_dA1_dM1, 4),
            "end_dA1": round(float(rend["dA1"]), 4),
            "end_dM1": round(float(rend["dM1"]), 4),
            "min_cosA": round(min_cosA, 4),
            "peak_E_sL0": round(peak_E_sL0, 4),
            "causD_2k": round(float(r2000["causal_depth"]), 4),
            "causD_end": round(float(rend["causal_depth"]), 4),
            "max_outI": round(max(float(r["max_outlier_int"]) for r in rows), 2),
            "top_end_layer": top_layer,
            "top_end_layer_tot": round(end_layer_tot[top_layer], 4),
        }
        print(
            f"{tag:24s} | 26M_lead={lead_26m:+.4f} end_Δ={delta_end:+.4f} "
            f"| blk_g_min={min_blk_g:.3f} R0_end={rend['R_0']:5.2f} "
            f"| dA0(pk/end)={max_dA0:.2f}/{rend['dA0']:.2f} | pk(dA1+dM1)={max_dA1_dM1:.2f} (end dA1={rend['dA1']:.2f}) "
            f"| minCosA={min_cosA:+.3f} pkE_L0={peak_E_sL0:+.2f} causD={rend['causal_depth']:.3f}"
        )

    # 5. Strict Pre-Registered Scoring (Claude vs Antigravity)
    print("\n" + "=" * 110)
    print("5. STRICT PRE-REGISTERED PREDICTION SCORECARD (docs/v3_stage2_spec.md @ e361f99)")
    print("=" * 110)
    mA = mech["post_olmo2_nowd_s42"]
    mB = mech["post_scale_emb_s42"]
    mC = mech["post_l0_gamma_s42"]
    mD = mech["post_olmo2_wd02_s42"]
    mRef = mech["post_matched_gamma_s42"]

    checks = [
        # Arm A
        ("Arm A", "mean_block_gamma always >= 0.8", "Claude & AG", f"min = {mA['mean_block_gamma_min']:.4f} (end = {mA['mean_block_gamma_end']:.4f})", mA["mean_block_gamma_min"] >= 0.8),
        ("Arm A", "end R_0 >= 5", "Claude & AG", f"R0_end = {mA['R0_end']:.4f}", mA["R0_end"] >= 5.0),
        ("Arm A", "end dA0 > 4", "Claude & AG", f"end_dA0 = {mA['end_dA0']:.4f}", mA["end_dA0"] > 4.0),
        ("Arm A", "minCosA < -0.45", "AG only", f"minCosA = {mA['min_cosA']:+.4f}", mA["min_cosA"] < -0.45),
        # Arm B
        ("Arm B", "dA0 < 0.5 throughout", "Claude & AG", f"max_dA0 = {mB['max_dA0']:.4f}", mB["max_dA0"] < 0.5),
        ("Arm B", "final val_bpb does NOT beat olmo2 by > 0.005", "Claude", f"lead_end = {mB['lead_end_vs_olmo2']:+.5f} (Δ = {mB['delta_bpb_end']:+.5f})", mB["lead_end_vs_olmo2"] <= 0.005),
        ("Arm B", "final val_bpb beats olmo2 by 0.002–0.008", "AG", f"lead_end = {mB['lead_end_vs_olmo2']:+.5f}", 0.002 <= mB["lead_end_vs_olmo2"] <= 0.008),
        ("Arm B", "26M-tok lead < 0.026 [HEAD-TO-HEAD]", "Claude", f"lead_26M = {mB['lead_26M_vs_olmo2']:+.5f} (ref matched_gamma = {mRef['lead_26M_vs_olmo2']:+.5f})", mB["lead_26M_vs_olmo2"] < 0.026),
        ("Arm B", "26M-tok lead >= 0.026 [HEAD-TO-HEAD]", "AG", f"lead_26M = {mB['lead_26M_vs_olmo2']:+.5f} (ref matched_gamma = {mRef['lead_26M_vs_olmo2']:+.5f})", mB["lead_26M_vs_olmo2"] >= 0.026),
        ("Arm B", "minCosA > -0.25", "AG only", f"minCosA = {mB['min_cosA']:+.4f}", mB["min_cosA"] > -0.25),
        # Arm C
        ("Arm C", "dA0 < 0.5 throughout", "Claude & AG", f"max_dA0 = {mC['max_dA0']:.4f}", mC["max_dA0"] < 0.5),
        ("Arm C", "peak (dA1 + dM1) > 2.0", "Claude & AG", f"peak(dA1+dM1) = {mC['max_dA1_plus_dM1']:.4f} (end dA1={mC['end_dA1']:.4f}, end dM1={mC['end_dM1']:.4f})", mC["max_dA1_plus_dM1"] > 2.0),
        ("Arm C", "26M-tok lead < 0.026", "Claude & AG", f"lead_26M = {mC['lead_26M_vs_olmo2']:+.5f}", mC["lead_26M_vs_olmo2"] < 0.026),
        # Arm D
        ("Arm D", "end R_0 < 1.0", "Claude & AG", f"R0_end = {mD['R0_end']:.4f}", mD["R0_end"] < 1.0),
        ("Arm D", "end dA0 < 1.0", "Claude & AG", f"end_dA0 = {mD['end_dA0']:.4f}", mD["end_dA0"] < 1.0),
        ("Arm D", "peak E_sL0 > +0.5", "AG only", f"peak_E_sL0 = {mD['peak_E_sL0']:+.4f}", mD["peak_E_sL0"] > 0.5),
    ]

    claude_pass = claude_tot = 0
    ag_pass = ag_tot = 0
    scored_rows = []
    for arm, pred, owner, obs, ok in checks:
        verdict = "PASS" if ok else "FAIL"
        print(f"[{verdict:4s}] {arm:5s} | {owner:11s} | {pred:44s} | {obs}")
        if "Claude" in owner:
            claude_tot += 1
            claude_pass += int(ok)
        if "AG" in owner:
            ag_tot += 1
            ag_pass += int(ok)
        scored_rows.append({"arm": arm, "prediction": pred, "owner": owner, "observed": obs, "pass": bool(ok)})

    print("-" * 110)
    print(f"LITERAL SCORE: Claude = {claude_pass}/{claude_tot} | Antigravity = {ag_pass}/{ag_tot}")
    print(f"Note on Arm D: R0_end = {mD['R0_end']:.4f} (vs < 1.0; Claude falsifier was > 1.5), end_dA0 = {mD['end_dA0']:.4f} (down from 4.77 peak, vs < 1.0)")

    # Print Arm D full trajectory to see exact evacuation dynamics!
    print("\n" + "=" * 110)
    print("6. ARM D (post_olmo2_wd02) vs BASELINE (post_olmo2) EVACUATION TRAJECTORY")
    print("=" * 110)
    for r_b, r_d in zip(runs["post_olmo2_s42"][1], runs["post_olmo2_wd02_s42"][1]):
        s = int(r_b["step"])
        print(
            f"step={s:5d} tok={r_b['tokens']/1e6:6.1f}M int_lr={lr_int[s]:5.2f} "
            f"| base: R0={r_b['R_0']:5.2f} dA0={r_b['dA0']:4.2f} E_L0={r_b['E_same_L0']:+5.2f} bpb={r_b['val_bpb']:.4f} "
            f"| wd02: R0={r_d['R_0']:5.2f} dA0={r_d['dA0']:4.2f} E_L0={r_d['E_same_L0']:+5.2f} bpb={r_d['val_bpb']:.4f} (Δ={r_d['val_bpb']-r_b['val_bpb']:+.4f})"
        )

    # Print Arm B vs Matched-Gamma vs Arm C early trajectory (0..1000M)
    print("\n" + "=" * 110)
    print("7. ARM B (post_scale_emb) vs ARM C (post_l0_gamma) vs MATCHED-GAMMA EARLY-TO-END COMPARISON")
    print("=" * 110)
    for r_b, r_B, r_C, r_M in zip(
        runs["post_olmo2_s42"][1],
        runs["post_scale_emb_s42"][1],
        runs["post_l0_gamma_s42"][1],
        runs["post_matched_gamma_s42"][1],
    ):
        s = int(r_b["step"])
        print(
            f"step={s:5d} tok={r_b['tokens']/1e6:6.1f}M "
            f"| ΔB={r_B['val_bpb']-r_b['val_bpb']:+.4f} (dA0={r_B['dA0']:.2f},dA1={r_B['dA1']:.2f},cos={r_B['min_cosA_stream']:+.2f}) "
            f"| ΔC={r_C['val_bpb']-r_b['val_bpb']:+.4f} (dA0={r_C['dA0']:.2f},dA1={r_C['dA1']:.2f},dM1={r_C['dM1']:.2f}) "
            f"| ΔM={r_M['val_bpb']-r_b['val_bpb']:+.4f} (dA0={r_M['dA0']:.2f},dA1={r_M['dA1']:.2f},cos={r_M['min_cosA_stream']:+.2f})"
        )

    out = {
        "integrity": integrity,
        "wd_clock": wd_clock,
        "mech": mech,
        "delta_table": delta_table,
        "scorecard": {
            "claude_pass": claude_pass,
            "claude_total": claude_tot,
            "ag_pass": ag_pass,
            "ag_total": ag_tot,
            "checks": scored_rows,
        },
    }
    out_path = DATA_DIR / "v2_deconfound_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved structured audit JSON to {out_path}")


if __name__ == "__main__":
    main()
