"""Holm-Bonferroni multiple-comparison audit & OOS within-cell AUC / baseline audit.

Produces ``docs/results/v2_analysis/relay_holm_and_oos_audit.json`` directly from
the raw per-run outputs across Phase 1, Phase 2, Controls Waves 1-3 (and Wave 4 if present).
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "docs" / "results" / "v2_analysis"


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    assert len(a) == len(b)
    n01 = sum((not x) and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"n": len(a), "a_pos": sum(a), "b_pos": sum(b), "delta": sum(b) - sum(a), "n01": n01, "n10": n10, "p_raw": p}


def fisher_2x2_exact(a1: int, n1: int, a2: int, n2: int) -> float:
    """Two-sided Fisher exact test for two independent proportions a1/n1 vs a2/n2."""
    k = a1 + a2
    N = n1 + n2
    def hyper(x: int) -> float:
        return comb(n1, x) * comb(n2, k - x) / comb(N, k)
    p_obs = hyper(a1)
    lo = max(0, k - n2)
    hi = min(n1, k)
    return min(1.0, sum(hyper(x) for x in range(lo, hi + 1) if hyper(x) <= p_obs + 1e-12))


def holm_bonferroni(tests: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    m = len(tests)
    order = sorted(range(m), key=lambda i: tests[i]["p_raw"])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, tests[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    out = []
    for i, t in enumerate(tests):
        row = dict(t)
        row["p_holm"] = adj[i]
        row["sig_raw_005"] = bool(t["p_raw"] < alpha)
        row["sig_holm_005"] = bool(adj[i] < alpha)
        out.append(row)
    return out


def is_bt(r: dict[str, Any]) -> bool:
    if "is_bt" in r:
        return bool(r["is_bt"])
    return float(r["loss_rep"]) < 0.30 and float(r["deep_decoy_over_clean"]) >= 0.90


def is_relay(r: dict[str, Any]) -> bool:
    if "cat" in r:
        return r["cat"] == "R"
    if float(r["loss_rep"]) >= 2.0 or is_bt(r):
        return False
    return int(r.get("best_upper_delta", r.get("relay_delta", 0))) != 0


def load_cell_maps() -> tuple[dict[str, dict[tuple[int, int], dict[str, Any]]], dict[str, Any]]:
    cells: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    for fname in (
        "relay_confirm_phase2_results.json",
        "relay_lit_controls_results.json",
        "relay_lit_controls_wave2_results.json",
        "relay_lit_controls_wave3_results.json",
        "relay_lit_controls_wave4_results.json",
    ):
        p = RES / fname
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for r in d.get("runs", []):
            cid = r["cell_id"]
            cells.setdefault(cid, {})[(int(r["n_head"]), int(r["seed"]))] = r
    p1 = json.loads((RES / "relay_confirm_results.json").read_text())
    return cells, p1


def compute_oos_baselines() -> dict[str, Any]:
    def _eval_split(rows: list[dict[str, Any]], label_pos: set[str] | None = None) -> dict[str, Any]:
        by_c: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_c.setdefault(r["cell_id"], []).append(r)
        acc = sum(1 for r in rows if bool(r["r1_step600"] < 1.20) == bool(r["is_bt"]))
        maj = sum(max(sum(r["is_bt"] for r in rs), len(rs) - sum(r["is_bt"] for r in rs)) for rs in by_c.values())
        lbl_acc = None
        if label_pos is not None:
            lbl_acc = sum(1 for r in rows if (r["cell_id"] in label_pos) == bool(r["is_bt"]))

        mixed = sorted(c for c, rs in by_c.items() if 0 < sum(r["is_bt"] for r in rs) < len(rs))
        wins, total_pairs = 0.0, 0
        per_cell = {}
        for c in mixed:
            rs = by_c[c]
            pos = [r["r1_step600"] for r in rs if r["is_bt"]]
            neg = [r["r1_step600"] for r in rs if not r["is_bt"]]
            w = sum(1.0 if x < y else (0.5 if x == y else 0.0) for x in pos for y in neg)
            tot = len(pos) * len(neg)
            wins += w
            total_pairs += tot
            per_cell[c] = {"bt": len(pos), "nobt": len(neg), "auc": round(w / tot, 4)}
        return {
            "n": len(rows),
            "n_cells": len(by_c),
            "rule_correct": acc,
            "rule_acc": round(acc / len(rows), 4),
            "majority_oracle_correct": maj,
            "majority_oracle_acc": round(maj / len(rows), 4),
            "label_rule_correct": lbl_acc,
            "label_rule_acc": round(lbl_acc / len(rows), 4) if lbl_acc is not None else None,
            "within_cell_pair_weighted_auc": round(wins / total_pairs, 4) if total_pairs else None,
            "mixed_cells": per_cell,
        }

    w3_2l = [r for r in json.loads((RES / "relay_lit_controls_wave3_r1_600_table.json").read_text()) if r["n_layer"] == 2]
    p2_all = json.loads((RES / "relay_phase2_r1_600_oos_table.json").read_text())
    p2_d64 = [r for r in p2_all if r["cell_id"].startswith(("M1-", "M2a-"))]
    p2_m1 = [r for r in p2_all if r["cell_id"].startswith("M1-")]
    p2_d128 = [r for r in p2_all if r["cell_id"].startswith("M2b-")]
    p2_rope = [r for r in p2_all if r["cell_id"].startswith("R1-")]

    # Pre-specifiable label rule on Wave 3: L0 attn.proj LR <= 0.25x during steps 0..999 => predict B_T
    w3_label_pos = {"W3-early-lr01", "W3-attn-lr01", "W3-init4-lr01"}

    out = {
        "wave3_2l_all6": _eval_split(w3_2l, label_pos=w3_label_pos),
        "wave3_2l_novel4": _eval_split([r for r in w3_2l if r["cell_id"] not in ("W3-early-lr01", "W3-late-lr01")], label_pos=w3_label_pos),
        "phase2_d64_all5": _eval_split(p2_d64),
        "phase2_m1_unseen3": _eval_split(p2_m1),
        "phase2_d128_prior2": _eval_split(p2_d128),
        "phase2_rope_2": _eval_split(p2_rope),
    }

    w4_p = RES / "relay_lit_controls_wave4_r1_600_table.json"
    if w4_p.exists():
        w4_all = json.loads(w4_p.read_text())
        w4_novel3 = [r for r in w4_all if r["cell_id"] in ("W4-l1-lr4", "W4-win-0-300", "W4-win-300-600")]
        out["wave4_matched_lr_novel3"] = _eval_split(w4_novel3)
        out["wave4_all_12k_5"] = _eval_split([r for r in w4_all if r["steps"] == 12_000])
    return out


def main() -> None:
    cells, p1 = load_cell_maps()
    keys24 = sorted(cells["M1-base"].keys())
    keys12_h2 = [k for k in keys24 if k[0] == 2]

    def pair_bt(name: str, group: str, cid_a: str, cid_b: str, keys=keys24) -> dict[str, Any]:
        a = [is_bt(cells[cid_a][k]) for k in keys]
        b = [is_bt(cells[cid_b][k]) for k in keys]
        res = mcnemar_exact(a, b)
        return {"id": name, "group": group, "metric": "B_T", "a": cid_a, "b": cid_b, **res}

    def pair_relay(name: str, group: str, cid_a: str, cid_b: str, keys=keys24) -> dict[str, Any]:
        a = [is_relay(cells[cid_a][k]) for k in keys]
        b = [is_relay(cells[cid_b][k]) for k in keys]
        res = mcnemar_exact(a, b)
        return {"id": name, "group": group, "metric": "Relay(R)", "a": cid_a, "b": cid_b, **res}

    tests: list[dict[str, Any]] = [
        # Phase 2 primary & secondary paired comparisons (12 tests)
        pair_bt("P2_M1_mlp05_vs_base", "Phase2", "M1-base", "M1-mlp05"),
        pair_bt("P2_M1_attn05_vs_base", "Phase2", "M1-base", "M1-attn05"),
        pair_bt("P2_M1_both05_vs_base", "Phase2", "M1-base", "M1-both05"),
        pair_bt("P2_M1_both05_vs_attn05", "Phase2", "M1-attn05", "M1-both05"),
        pair_bt("P2_M1_both025_vs_base", "Phase2", "M1-base", "M1-both025"),
        pair_bt("P2_M2a_both025_vs_base", "Phase2", "M2a-lr5e4-base", "M2a-lr5e4-both025"),
        pair_bt("P2_M2b_d128_both025_vs_base", "Phase2", "M2b-d128-base", "M2b-d128-both025"),
        pair_bt("P2_R1_mlp_both025_vs_base_all", "Phase2", "R1-mlp-2e3-base", "R1-mlp-2e3-both025"),
        pair_bt("P2_R1_mlp_both025_vs_base_h2", "Phase2", "R1-mlp-2e3-base", "R1-mlp-2e3-both025", keys=keys12_h2),
        pair_bt("P2_D1_rope_vs_abs_24k", "Phase2", "D1-abs-24k", "D1-rope-24k"),
        pair_bt("P2_D1_abs_l01_05_vs_base", "Phase2", "D1-abs-24k", "D1-abs-l01_05-24k"),

        # Wave 1 & Wave 2 controls vs M1-base (12 tests)
        pair_bt("W1_glob_init05_vs_base", "Wave1-2", "M1-base", "LC1-glob-init05"),
        pair_bt("W1_glob_init025_vs_base", "Wave1-2", "M1-base", "LC1-glob-init025"),
        pair_bt("W1_glob_init01_vs_base", "Wave1-2", "M1-base", "LC1-glob-init01"),
        pair_bt("W2_glob_init025_48k_vs_base", "Wave1-2", "M1-base", "LC1-glob-init025-48k"),
        pair_bt("W2_glob_init025_48k_vs_joint05", "Wave1-2", "LC1-glob-init025-48k", "M1-both05"),
        pair_bt("W1_l1_both05_vs_base", "Wave1-2", "M1-base", "LC3-l1-both05"),
        pair_bt("W1_l0_init05_vs_base", "Wave1-2", "M1-base", "LC1-l0-init05"),
        pair_bt("W2_l0_init025_vs_base", "Wave1-2", "M1-base", "LC1-l0-init025"),
        pair_bt("W1_l0_init01_vs_base", "Wave1-2", "M1-base", "LC1-l0-init01"),
        pair_bt("W2_l0out_lr05_vs_base", "Wave1-2", "M1-base", "LC2-l0out-lr05"),
        pair_bt("W2_l0out_lr025_vs_base", "Wave1-2", "M1-base", "LC2-l0out-lr025"),
        pair_bt("W1_l0out_lr01_vs_base", "Wave1-2", "M1-base", "LC2-l0out-lr01"),
        pair_bt("W1_l0all_lr01_vs_base", "Wave1-2", "M1-base", "LC2-l0all-lr01"),

        # Wave 3 controls (8 tests)
        pair_bt("W3_early_vs_base", "Wave3", "M1-base", "W3-early-lr01"),
        pair_bt("W3_early_vs_late", "Wave3", "W3-late-lr01", "W3-early-lr01"),
        pair_bt("W3_attn_vs_mlp_lr01", "Wave3", "W3-mlp-lr01", "W3-attn-lr01"),
        pair_bt("W3_init4_lr01_vs_lr01", "Wave3", "W3-init4-lr01", "LC2-l0out-lr01"),
        pair_bt("W3_init025_lr05_vs_lr05", "Wave3", "LC2-l0out-lr05", "W3-init025-lr05"),
        pair_bt("W3_4l_lr01_vs_base_BT", "Wave3", "D1-abs-24k", "W3-4l-l0out-lr01"),
        pair_relay("W3_4l_lr01_vs_base_Relay", "Wave3", "D1-abs-24k", "W3-4l-l0out-lr01"),
    ]

    # Add Phase 1 headline tests (matched lr/B pair A1-1 vs A1-7; batch sweep A1-6 vs A1-2; RoPE head-count pooled Fisher)
    p1_runs = {}
    for r in p1["runs"]:
        p1_runs.setdefault(r["cell_id"], {})[(int(r["n_head"]), int(r["seed"]))] = r
    k24_p1 = sorted(p1_runs["A1-1"].keys())
    a_p1 = [is_bt(p1_runs["A1-7"][k]) for k in k24_p1]
    b_p1 = [is_bt(p1_runs["A1-1"][k]) for k in k24_p1]
    tests.append({"id": "P1_matched_lrB_A1_1_vs_A1_7", "group": "Phase1", "metric": "B_T", "a": "A1-7", "b": "A1-1", **mcnemar_exact(a_p1, b_p1)})
    k48_p1 = sorted(p1_runs["A1-2"].keys())
    a_b = [is_bt(p1_runs["A1-6"][k]) for k in k48_p1]
    b_b = [is_bt(p1_runs["A1-2"][k]) for k in k48_p1]
    tests.append({"id": "P1_batch_A1_2_vs_A1_6", "group": "Phase1", "metric": "B_T", "a": "A1-6", "b": "A1-2", **mcnemar_exact(a_b, b_b)})
    tests.append({
        "id": "P2_RoPE_headcount_4h_vs_2h_registered",
        "group": "Phase2",
        "metric": "B_T(Fisher)",
        "a": "R1-mlp-2e3-base_2h(4/12)",
        "b": "R1-mlp-2e3-base_4h(10/12)",
        "n": 24,
        "a_pos": 4,
        "b_pos": 10,
        "delta": 6,
        "p_raw": fisher_2x2_exact(4, 12, 10, 12),
    })

    # Include Wave 4 if present (explicitly tagging post-hoc additions vs Wave-4 spec contrasts)
    if "W4-base-48k" in cells:
        tests.extend([
            pair_bt("W4_base_48k_vs_12k", "Wave4", "M1-base", "W4-base-48k"),
            pair_bt("W4_l0lr01_vs_base_48k", "Wave4", "W4-base-48k", "LC2-l0out-lr01"),
            pair_bt("W4_glob_lr01_vs_base_BT", "Wave4", "M1-base", "W4-glob-lr01"),
            {**pair_relay("W4_glob_lr01_vs_base_Relay", "Wave4", "M1-base", "W4-glob-lr01"), "post_hoc_family_addition": True},
            pair_bt("W4_glob_lr01_vs_l0lr01", "Wave4", "W4-glob-lr01", "LC2-l0out-lr01"),
            pair_bt("W4_l1_lr4_vs_base", "Wave4", "M1-base", "W4-l1-lr4"),
            pair_bt("W4_l1_lr4_vs_l0lr01", "Wave4", "W4-l1-lr4", "LC2-l0out-lr01"),
            pair_bt("W4_win_0_300_vs_base", "Wave4", "M1-base", "W4-win-0-300"),
            pair_bt("W4_win_300_600_vs_base", "Wave4", "M1-base", "W4-win-300-600"),
            pair_bt("W4_win_600_1000_vs_base", "Wave4", "M1-base", "W4-win-600-1000"),
            pair_bt("W4_win_0_300_vs_300_600", "Wave4", "W4-win-300-600", "W4-win-0-300"),
            {**pair_bt("W4_early_0_1000_vs_0_300", "Wave4", "W4-win-0-300", "W3-early-lr01"), "post_hoc_family_addition": True},
        ])

    holm = holm_bonferroni(tests, alpha=0.05)
    oos = compute_oos_baselines()

    # Additional post-hoc diagnostic contrasts requested in d0ec9e8 (reported outside the 46-test family for transparency)
    extra_contrasts: dict[str, Any] = {}
    if "W4-l1-lr4" in cells and "LC2-l0out-lr025" in cells:
        extra_contrasts["W4_l1_lr4_vs_LC2_l0out_lr025_matched_4to1"] = pair_bt(
            "W4_l1_lr4_vs_LC2_l0out_lr025", "Wave4_extra", "W4-l1-lr4", "LC2-l0out-lr025"
        )
        extra_contrasts["W4_l1_lr4_vs_base_Relay"] = pair_relay(
            "W4_l1_lr4_vs_base_Relay", "Wave4_extra", "M1-base", "W4-l1-lr4"
        )
        stable_keys = [k for k in keys24 if cells["W4-l1-lr4"][k].get("cat") != "U"]
        extra_contrasts["W4_l1_lr4_stable15_summary"] = {
            "n_stable": len(stable_keys),
            "W4_l1_lr4_bt": sum(is_bt(cells["W4-l1-lr4"][k]) for k in stable_keys),
            "LC2_l0out_lr025_bt": sum(is_bt(cells["LC2-l0out-lr025"][k]) for k in stable_keys),
            "LC2_l0out_lr01_bt": sum(is_bt(cells["LC2-l0out-lr01"][k]) for k in stable_keys),
        }
        # Exact W4 0-300 vs 300-600 r1@600 diagnostics
        w0 = cells["W4-win-0-300"]
        w3_win = cells["W4-win-300-600"]
        r0 = [w0[k]["r1_step600"] for k in keys24]
        r3 = [w3_win[k]["r1_step600"] for k in keys24]
        pos_03 = [w0[k]["r1_step600"] for k in keys24 if is_bt(w0[k])]
        neg_03 = [w0[k]["r1_step600"] for k in keys24 if not is_bt(w0[k])] + r3
        auc_03 = sum(1.0 if x < y else (0.5 if x == y else 0.0) for x in pos_03 for y in neg_03) / (len(pos_03) * len(neg_03))
        nov3_r1 = [cells[c][k]["r1_step600"] for c in ("W4-l1-lr4", "W4-win-0-300", "W4-win-300-600") for k in keys24]
        extra_contrasts["W4_r1_600_failure_diagnostics"] = {
            "min_r1_600_across_3novel": round(min(nov3_r1), 4),
            "n_below_1_20_across_3novel": sum(x < 1.20 for x in nov3_r1),
            "pooled_0_300_and_300_600_auc": round(auc_03, 4),
            "n_paired_seeds_300_600_lower_r1_than_0_300": sum(a < b for a, b in zip(r3, r0)),
        }

    # 12-combination threshold sensitivity scan across all Wave 1-4 cells
    losses_th = (0.25, 0.30, 0.35, 0.50)
    decoys_th = (0.85, 0.90, 0.95)
    thresh_scan: dict[str, Any] = {}
    for cid in sorted(cells):
        if cid.startswith(("LC", "W3-", "W4-")):
            rs = list(cells[cid].values())
            cnts = [sum(float(r["loss_rep"]) < lt and float(r["deep_decoy_over_clean"]) >= dt for r in rs) for lt in losses_th for dt in decoys_th]
            thresh_scan[cid] = {"n": len(rs), "min_bt": min(cnts), "max_bt": max(cnts), "at_030_090": cnts[4]}

    payload = {
        "n_tests_in_family": len(holm),
        "n_sig_raw_005": sum(t["sig_raw_005"] for t in holm),
        "n_sig_holm_005": sum(t["sig_holm_005"] for t in holm),
        "family_disclosure": (
            "Uses strictly self-registered Phase-2 cohort for RoPE head-count test (4/12 vs 10/12, p=0.0361). "
            "Two tests (W4_early_0_1000_vs_0_300, W4_glob_lr01_vs_base_Relay) were added post hoc at Wave-4 result time "
            "while Wave-4 spec contrast W4_win_300_600_vs_600_1000 (p=1.0) was omitted from the 46-test table; "
            "including it (47 tests) leaves the same 24 surviving tests, with the two borderline p_holm=0.0449 tests sensitive to family edits."
        ),
        "holm_tests": holm,
        "extra_diagnostics": extra_contrasts,
        "threshold_sensitivity_waves1_to_4": thresh_scan,
        "oos_baselines": oos,
    }
    out_path = RES / "relay_holm_and_oos_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"=== HOLM-BONFERRONI AUDIT ({len(holm)} tests; raw<0.05: {payload['n_sig_raw_005']}, Holm<0.05: {payload['n_sig_holm_005']}) ===")
    for t in sorted(holm, key=lambda x: x["p_raw"]):
        flag = "PASS-HOLM" if t["sig_holm_005"] else ("RAW-ONLY " if t["sig_raw_005"] else "ns       ")
        print(f"  [{flag}] {t['id']:35s} {t['a_pos']:2d}->{t['b_pos']:2d} (d={t['delta']:+3d})  p_raw={t['p_raw']:.3e}  p_holm={t['p_holm']:.4f}")
    print("\n=== OOS WITHIN-CELL AUC & BASELINES ===")
    print(json.dumps(oos, indent=2))


if __name__ == "__main__":
    main()
