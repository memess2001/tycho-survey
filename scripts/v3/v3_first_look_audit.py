"""First look at the v3 results by an outside reader: the committed summaries recomputed, nothing re-measured.

Stage 1 (``docs/results/v3_stage1_overnight_report.md``) reports that OLMo-2 models start with a layer-0 attention
block whose ablation is catastrophic, and that this ends when ``R_0 = gamma_attn[0] / RMS(token embedding)`` falls to
about 1, at different token counts and step counts in the 1B, 7B and 13B models. Stage 2
(``docs/v3_stage2_spec.md``, pilot report ``docs/results/v3_stage2_seed42_report.md``) trains five arms of a 12-layer
model on one seed. This script reads only the committed summaries and asks three things.

1. What moves ``R_0``? OLMo-2 decays the norm gains (``decay_norm_and_bias: true``, weight decay 0.1) and not the
   embeddings (``decay_embeddings: false``); both are in the public training configs (allenai/OLMo,
   ``configs/official-0425`` and ``official-1124``), as are the warm-up (8,388,608,000 tokens), the cosine decay to
   0.1 of the peak at 5e12 tokens and the batch sizes. With decoupled weight decay alone a gain would follow
   ``exp(-wd * integral of lr)``. The script prints every gain statistic against that curve.
2. How well do the three scales agree on *where* the ablation cost falls, in ``R_0`` and in the integral of lr?
3. Which pre-registered predictions of the Stage 2 specification does the seed-42 pilot meet, taken literally?

The peak learning rates are 4e-4 (1B) and 3e-4 (7B) in the configs. For 13B the config in the repository says 3e-4,
while Table 3 of the OLMo 2 paper (arXiv 2501.00656) and the v3 report say 9e-4; the paper's value is used, and the
gains follow the weight-decay curve only for it (the other value is printed for comparison). The paper gives the
warm-up of 13B as 2,000 steps where the config's token count makes 1,000; that changes the 13B ratios by about 5%.

Usage, from the repository root (standard library only): ``python scripts/v3/v3_first_look_audit.py``. Writes
``docs/results/v3_first_look_audit.json``.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGE1 = REPO / "docs" / "results" / "v3_stage1"
STAGE2 = REPO / "docs" / "results" / "v3_stage2" / "seed42"
OUT = REPO / "docs" / "results" / "v3_first_look_audit.json"
WD = 0.1
WARMUP_TOKENS, COSINE_END_TOKENS, FINAL_RATIO = 8_388_608_000, 5e12, 0.1
OLMO2 = {"1b": {"peak_lr": 4e-4, "tokens_per_step": 512 * 4096}, "7b": {"peak_lr": 3e-4, "tokens_per_step": 1024 * 4096},
         "13b": {"peak_lr": 9e-4, "tokens_per_step": 2048 * 4096}}
ARMS = ("pre_ln", "post_olmo2", "post_matched_gamma", "post_matched_emb", "post_frozen_gamma")


def olmo_integral(step: int, peak: float, tokens_per_step: int) -> float:
    """Sum of the learning rate over the first ``step`` steps of the public OLMo-2 schedule."""
    def lr(tokens: float) -> float:
        if tokens < WARMUP_TOKENS:
            return peak * tokens / WARMUP_TOKENS
        p = min(1.0, (tokens - WARMUP_TOKENS) / (COSINE_END_TOKENS - WARMUP_TOKENS))
        return peak * (FINAL_RATIO + (1 - FINAL_RATIO) * 0.5 * (1 + math.cos(math.pi * p)))
    n = 4000
    return sum(lr((i + 0.5) * step * tokens_per_step / n) for i in range(n)) * step / n if step else 0.0


def crossing(xs: list[float], ys: list[float], level: float) -> float | None:
    """Where ys first falls through ``level`` after its maximum, interpolated on log x between the two checkpoints."""
    top = max(range(len(ys)), key=ys.__getitem__)
    for i in range(top, len(ys) - 1):
        if ys[i] >= level > ys[i + 1]:
            f = (ys[i] - level) / (ys[i] - ys[i + 1])
            return math.exp(math.log(xs[i]) + f * (math.log(xs[i + 1]) - math.log(xs[i])))
    return None


def stage1() -> dict:
    out = {}
    for key, sched in OLMO2.items():
        rows = []
        for r in json.loads((STAGE1 / f"olmo2_{key}_mechanism.json").read_text()):
            step = int(re.search(r"step(\d+)-", r["revision"]).group(1))
            total = olmo_integral(step, sched["peak_lr"], sched["tokens_per_step"])
            ga = r["gamma_attn"]
            rows.append({"step": step, "tokens_B": step * sched["tokens_per_step"] / 1e9, "integral_lr": total,
                         "pure_weight_decay": math.exp(-WD * total), "gamma_attn_0": ga[0], "gamma_attn_mean": sum(ga) / len(ga),
                         "gamma_attn_last": ga[-1], "embed_rms": r["embed_rms"], "R_0": ga[0] / r["embed_rms"],
                         "dA0": r["causal_nats"]["dA0"], "dM0": r["causal_nats"]["dM0"], "E_same_L0": r["causal_nats"]["E_same_L0"],
                         "bpb": r["clean_bpb"]})
        early = [r for r in rows if 0.3 <= r["integral_lr"] <= 21]          # before the gains reach their equilibrium
        ratio = [r["gamma_attn_mean"] / r["pure_weight_decay"] for r in early]
        ratio0 = [r["gamma_attn_0"] / r["pure_weight_decay"] for r in early]
        peak = max(r["dA0"] for r in rows)
        out[key] = {
            **sched, "rows": rows,
            "mean_gain_over_pure_weight_decay_while_integral_lr_at_most_21": [min(ratio), max(ratio), len(ratio)],
            "layer_0_gain_over_pure_weight_decay_same_range": [min(ratio0), max(ratio0)],
            "peak_dA0": peak,
            "where_dA0_falls_to_half_its_peak": {"R_0": crossing([r["R_0"] for r in rows], [r["dA0"] for r in rows], peak / 2),
                                                 "integral_lr": crossing([r["integral_lr"] for r in rows], [r["dA0"] for r in rows], peak / 2)},
            "where_dA0_falls_to_1_nat": {"R_0": crossing([r["R_0"] for r in rows], [r["dA0"] for r in rows], 1.0),
                                         "integral_lr": crossing([r["integral_lr"] for r in rows], [r["dA0"] for r in rows], 1.0)}}
        if key == "13b":                                 # the other peak learning rate, from the config file
            alt = [r["gamma_attn_mean"] / math.exp(-WD * olmo_integral(r["step"], 3e-4, sched["tokens_per_step"])) for r in early]
            out[key]["mean_gain_over_pure_weight_decay_if_peak_lr_were_3e-4"] = [min(alt), max(alt)]
    spread = lambda name, var: [out[k][name][var] for k in OLMO2]
    out["agreement_of_the_three_scales"] = {
        f"{name}, in {var}": {"values": spread(name, var), "largest_over_smallest": max(spread(name, var)) / min(spread(name, var))}
        for name in ("where_dA0_falls_to_half_its_peak", "where_dA0_falls_to_1_nat") for var in ("R_0", "integral_lr")}
    return out


def stage2() -> dict:
    runs = {a: [json.loads(line) for line in (STAGE2 / f"{a}_s42" / "metrics.jsonl").read_text().splitlines()] for a in ARMS}
    meta = json.loads((STAGE2 / "post_olmo2_s42" / "run_meta.json").read_text())
    peak, warm, total = meta["peak_lr"], meta["warmup_steps"], meta["total_steps"]
    cumulative, acc = [0.0], 0.0
    for s in range(total):
        acc += peak * (s + 1) / warm if s < warm else peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
        cumulative.append(acc)

    def summary(arm: str) -> dict:
        rs = runs[arm]
        at = lambda step: next(r for r in rs if r["step"] == step)
        return {"val_bpb_end": rs[-1]["val_bpb"], "R_0_end": rs[-1]["R_0"], "peak_dA0": max(r["dA0"] for r in rs), "end_dA0": rs[-1]["dA0"],
                "end_dM0": rs[-1]["dM0"], "min_cosA": min(r["min_cosA_stream"] for r in rs), "min_cosM": min(r["min_cosM_stream"] for r in rs),
                "max_E_same_L0": max(r["E_same_L0"] for r in rs), "causD_at_step_2000": at(2000)["causal_depth"],
                "causD_end": rs[-1]["causal_depth"], "max_outlier_int": max(r["max_outlier_int"] for r in rs)}

    s = {a: summary(a) for a in ARMS}
    base, fix, emb, frozen, pre = (s[a] for a in ("post_olmo2", "post_matched_gamma", "post_matched_emb", "post_frozen_gamma", "pre_ln"))
    checks = {
        "P1a pre_ln: dA0 + dM0 > 2.0 at the end and causD < 0.38": pre["end_dA0"] + pre["end_dM0"] > 2.0 and pre["causD_end"] < 0.38,
        "P1b pre_ln: interior outlier > 100": pre["max_outlier_int"] > 100,
        "P2a post_olmo2: dA0 > 2.0": base["peak_dA0"] > 2.0,
        "P2a post_olmo2: min cosA < -0.45": base["min_cosA"] < -0.45,
        "P2b post_olmo2: max E_same_L0 > +0.30": base["max_E_same_L0"] > 0.30,
        "P2b post_olmo2: dA0 falls more than 5x from its peak": base["peak_dA0"] / base["end_dA0"] > 5,
        "P2b post_olmo2: causD rises by more than 0.15": base["causD_end"] - base["causD_at_step_2000"] > 0.15,
        "P3a matched_gamma: peak dA0 < 0.4 x that of post_olmo2": fix["peak_dA0"] < 0.4 * base["peak_dA0"],
        "P3a matched_gamma: early causD > post_olmo2 + 0.12": fix["causD_at_step_2000"] > base["causD_at_step_2000"] + 0.12,
        "P3b matched_gamma: min cosA > post_olmo2 + 0.20": fix["min_cosA"] > base["min_cosA"] + 0.20,
        "P3b matched_gamma: max E_same_L0 < 0.25": fix["max_E_same_L0"] < 0.25,
        "P4 matched_emb: peak dA0 < 0.4 x that of post_olmo2": emb["peak_dA0"] < 0.4 * base["peak_dA0"],
        "P4 matched_emb: min cosA > post_olmo2 + 0.20": emb["min_cosA"] > base["min_cosA"] + 0.20,
        "P4 matched_emb: early causD > post_olmo2 + 0.12": emb["causD_at_step_2000"] > base["causD_at_step_2000"] + 0.12,
        "P5 frozen_gamma: dA0 stays high, cosA more negative, causD lower than post_olmo2":
            frozen["end_dA0"] > base["end_dA0"] and frozen["min_cosA"] < base["min_cosA"] and frozen["causD_end"] < base["causD_end"],
        "P5 frozen_gamma: final val_bpb worse than post_olmo2 and matched_gamma":
            frozen["val_bpb_end"] > max(base["val_bpb_end"], fix["val_bpb_end"])}
    gap = [(r["tokens"] / 1e6, f["val_bpb"] - r["val_bpb"]) for r, f in zip(runs["post_olmo2"], runs["post_matched_gamma"]) if r["step"]]
    gains = {}
    for arm in ("post_olmo2", "pre_ln", "post_matched_emb", "post_matched_gamma"):
        start = runs[arm][0]["gamma_attn"][0]
        gains[arm] = [{"step": r["step"], "integral_lr": cumulative[r["step"]], "pure_weight_decay": start * math.exp(-WD * cumulative[r["step"]]),
                       "gamma_attn_0": r["gamma_attn"][0], "gamma_mlp_0": r["gamma_mlp"][0],
                       "gamma_attn_mean": sum(r["gamma_attn"]) / len(r["gamma_attn"]), "gamma_mlp_mean": sum(r["gamma_mlp"]) / len(r["gamma_mlp"])}
                      for r in runs[arm] if r["step"] in (1000, 3000, 6000, 10500, 15260)]
    late = [r["dA0"] for r in runs["pre_ln"] if r["step"] >= 7500]
    return {
        "arms": s, "pre_registered_predictions_met_on_seed_42": checks,
        "met": sum(checks.values()), "not_met": [k for k, v in checks.items() if not v],
        "val_bpb_matched_gamma_minus_post_olmo2": {"by_tokens_M": gap, "end": gap[-1][1],
                                                   "inside_the_registered_tie_band_of_0.005": abs(gap[-1][1]) < 0.005,
                                                   "last_six_checkpoints": [g for _, g in gap[-6:]]},
        "val_bpb_end_by_arm_minus_post_olmo2": {a: s[a]["val_bpb_end"] - base["val_bpb_end"] for a in ARMS},
        "two_arms_with_R_0_of_1_at_the_start": {"matched_gamma": {k: fix[k] for k in ("val_bpb_end", "min_cosA", "min_cosM", "end_dM0")},
                                                "matched_emb": {k: emb[k] for k in ("val_bpb_end", "min_cosA", "min_cosM", "end_dM0")}},
        "gains_against_pure_weight_decay": gains, "integral_lr_of_the_run": cumulative[-1],
        "noise_of_the_ablation_measure": {"pre_ln_dA0_over_the_last_six_checkpoints": late,
                                          "note": "the ablations use 8 sequences of 512 tokens (train_stage2.py, diag_seqs)"},
        "validation_set": "64 sequences of 512 tokens in train_stage2.py; the specification says 256"}


def main() -> int:
    out = {"status": "recomputed from the committed summaries only; no checkpoint was loaded and nothing was trained",
           "stage1_olmo2": stage1(), "stage2_seed_42": stage2()}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for key in OLMO2:
        m = out["stage1_olmo2"][key]
        lo, hi, n = m["mean_gain_over_pure_weight_decay_while_integral_lr_at_most_21"]
        print(f"OLMo-2 {key}: peak lr {m['peak_lr']:g}; mean attention gain / exp(-0.1 x integral lr) between {lo:.2f} and {hi:.2f} over {n} "
              f"checkpoints; layer-0 gain / same curve {m['layer_0_gain_over_pure_weight_decay_same_range'][0]:.2f} to "
              f"{m['layer_0_gain_over_pure_weight_decay_same_range'][1]:.2f}")
        for r in m["rows"]:
            print(f"   step {r['step']:7d} {r['tokens_B']:6.0f}B  integral lr {r['integral_lr']:6.2f}  pure decay {r['pure_weight_decay']:.3f}  mean gain "
                  f"{r['gamma_attn_mean']:.3f}  layer-0 gain {r['gamma_attn_0']:.3f}  emb {r['embed_rms']:.3f}  R_0 {r['R_0']:5.2f}  dA0 {r['dA0']:5.2f}  "
                  f"E {r['E_same_L0']:+.2f}  bpb {r['bpb']:.3f}")
        print(f"   dA0 falls to half its peak at R_0 {m['where_dA0_falls_to_half_its_peak']['R_0']:.2f}, integral lr "
              f"{m['where_dA0_falls_to_half_its_peak']['integral_lr']:.1f}; to 1 nat at R_0 {m['where_dA0_falls_to_1_nat']['R_0']:.2f}, integral lr "
              f"{m['where_dA0_falls_to_1_nat']['integral_lr']:.1f}")
    alt = out["stage1_olmo2"]["13b"]["mean_gain_over_pure_weight_decay_if_peak_lr_were_3e-4"]
    print(f"13B with the config's 3e-4 instead: mean gain / pure decay {alt[0]:.2f} to {alt[1]:.2f}")
    for k, v in out["stage1_olmo2"]["agreement_of_the_three_scales"].items():
        print(f"  {k}: " + ", ".join(f"{x:.2f}" for x in v["values"]) + f"  (largest / smallest {v['largest_over_smallest']:.2f})")
    s2 = out["stage2_seed_42"]
    print(f"Stage 2, seed 42: {s2['met']} of {len(s2['pre_registered_predictions_met_on_seed_42'])} literal predictions met; not met:")
    for k in s2["not_met"]:
        print("   ", k)
    for a, v in s2["arms"].items():
        print(f"  {a:20s} " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()))
    g = s2["val_bpb_matched_gamma_minus_post_olmo2"]
    print("  matched_gamma minus post_olmo2, val bpb by tokens (M):", [(round(t), round(d, 4)) for t, d in g["by_tokens_M"]])
    print("  end differences from post_olmo2:", {a: round(d, 4) for a, d in s2["val_bpb_end_by_arm_minus_post_olmo2"].items()})
    for arm, rows in s2["gains_against_pure_weight_decay"].items():
        print(f"  {arm}: " + "; ".join(f"step {r['step']}: pure {r['pure_weight_decay']:.3f}, mean attn {r['gamma_attn_mean']:.3f}, mean mlp "
                                      f"{r['gamma_mlp_mean']:.3f}, attn0 {r['gamma_attn_0']:.3f}" for r in rows))
    print("  pre_ln dA0 over its last six checkpoints:", s2["noise_of_the_ablation_measure"]["pre_ln_dA0_over_the_last_six_checkpoints"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
