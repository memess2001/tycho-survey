"""Independent recomputation of Stage-1 candidates #2-#4 from the committed archive (docs/results/v3_stage1/).

#2 interior vs position-0 massive-activation ratios (ch4_summary.outlier_*_by_layer, max over layers);
#3 pairwise excess joint loss of adjacent and same-layer block pairs (npz_pairs_and_bos.json.gz);
#4 final-layer cos(attn, mlp) (ch1_summary.cos_am_by_layer[-1]) and the step at which it reaches half of its late rise.

Standard library only. Usage: python scripts/v3/audit_stage1_candidates_2to4.py [OUT_JSON]
"""
from __future__ import annotations

import glob
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "docs/results/v3_stage1"


def step_of(rev: str) -> int:
    return int(re.search(r"step(\d+)", rev).group(1))


def tokens_b(key: str) -> float:
    m = re.search(r"tokens(\d+)B", key)
    return float(m.group(1)) if m else step_of(key) * 2.097152e6 / 1e9  # Pythia: 1,024 x 2,048 tokens per step


def main() -> int:
    out: dict = {"c2": {}, "c3": {}, "c4": {}}
    for d in sorted((ROOT / "checkpoints").iterdir()):
        pts = []
        for f in glob.glob(str(d / "*.json")):
            j = json.load(open(f))
            c4 = j["ch4_summary"]
            pts.append({"step": step_of(j["revision"]), "cos_am_final": j["ch1_summary"]["cos_am_by_layer"][-1],
                        "interior_max": max(c4["outlier_interior_by_layer"]), "pos0_max": max(c4["outlier_pos0_by_layer"]),
                        "interior_by_layer": c4["outlier_interior_by_layer"]})
        pts.sort(key=lambda p: p["step"])
        peak = max(pts, key=lambda p: p["interior_max"])
        out["c2"][d.name] = {"peak_interior": peak["interior_max"], "peak_step": peak["step"],
                             "last_interior": pts[-1]["interior_max"], "last_pos0": pts[-1]["pos0_max"],
                             "trajectory": [(p["step"], round(p["interior_max"], 1), round(p["pos0_max"], 1)) for p in pts]}
        mid = [p["cos_am_final"] for p in pts if 16000 <= p["step"] <= 64000]
        if mid:
            base, fin = st.median(mid), pts[-1]["cos_am_final"]
            half = base + 0.5 * (fin - base)
            onset = next((p["step"] for p in pts if p["step"] > 16000 and p["cos_am_final"] >= half), None)
            early = max(pts, key=lambda p: p["cos_am_final"] if p["step"] <= 1000 else -9)
            out["c4"][d.name] = {"mid_median": base, "final": fin, "half_rise_step": onset,
                                 "early_max": early["cos_am_final"], "early_max_step": early["step"]}
    pairs = json.load(gzip.open(ROOT / "npz_pairs_and_bos.json.gz"))
    by_model: dict[str, list[str]] = {}
    for k in pairs:
        by_model.setdefault(k.split("/")[0], []).append(k)
    for m, ks in sorted(by_model.items()):
        ks.sort(key=step_of)

        def sel(k: str, prefixes: tuple[str, ...]) -> tuple[list[float], list[float]]:
            v = pairs[k]
            idx = [i for i, n in enumerate(v["pair_names"]) if n.startswith(prefixes)]
            return [v["pair_excess_nats"][i] for i in idx], [v["pair_excess_norm"][i] for i in idx]

        mids = [k for k in ks if 20 <= tokens_b(k) <= 300]
        frac_adj, med_adj, max_norm, frac_same, med_same = [], [], [], [], []
        for k in mids:
            en, ez = sel(k, ("adj_attn", "adj_mlp"))
            frac_adj.append(sum(e > 0 for e in en) / len(en))
            med_adj.append(st.median(en))
            max_norm.append(max(ez))
            es, _ = sel(k, ("same_",))
            frac_same.append(sum(e > 0 for e in es) / len(es))
            med_same.append(st.median(es))
        en0, _ = sel(ks[0], ("adj_attn", "adj_mlp"))
        out["c3"][m] = {"n_mid": len(mids), "step0_frac_adj_pos": sum(e > 0 for e in en0) / len(en0),
                        "mid_frac_adj_pos": [min(frac_adj), max(frac_adj)], "mid_median_E_adj_nats": st.median(med_adj),
                        "mid_max_E_norm_adj": max(max_norm), "mid_median_frac_same_pos": st.median(frac_same),
                        "mid_median_E_same_nats": st.median(med_same)}
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "candidates_2to4_audit.json"
    path.write_text(json.dumps(out, indent=1))
    for m, r in out["c3"].items():
        print(f"C3 {m:34s} adj E>0 {r['mid_frac_adj_pos'][0]:.2f}-{r['mid_frac_adj_pos'][1]:.2f} "
              f"medE {r['mid_median_E_adj_nats']:+.3f} | same medE {r['mid_median_E_same_nats']:+.3f}")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
