"""Post-hoc full-cohort checkpoint audit of Layer-0 query->(j-1) content matching (zero training).

Evaluates all saved checkpoints across S2 48k base cells, S6 RoPE handle cells, 12k U_solo parents,
and textbook / shifted-relay references (14 cohorts x 24 = 336 checkpoints).

Outputs: docs/results/v2_analysis/relay_end_state_dup_audit.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    p = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w7 = _load("relay_lit_controls_wave7")
s6 = _load("relay_lit_controls_wave7_s6")
p2 = w7.p2

OUT_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_end_state_dup_audit.json"

COHORTS: list[tuple[str, str, str]] = [
    # (cell_id, work_subdir, results_json)
    # Target S2 48k base cells
    ("W7S-S2-base-stopL1-48k", "work/relay_lit_controls_wave7_supp", "relay_lit_controls_wave7_supp_results.json"),
    ("W7S-S2-r12-24-base-48k", "work/relay_lit_controls_wave7_supp", "relay_lit_controls_wave7_supp_results.json"),
    ("W7S-S2-r12-18-base-48k", "work/relay_lit_controls_wave7_supp", "relay_lit_controls_wave7_supp_results.json"),
    ("W7S-S2-base-k200-48k", "work/relay_lit_controls_wave7_supp", "relay_lit_controls_wave7_supp_results.json"),
    # Target S6 RoPE handle cells
    ("W7S-S6-rope-const-1x", "work/relay_lit_controls_wave7_s6", "relay_lit_controls_wave7_s6_results.json"),
    ("W7S-S6-rope-const-frozen-1x", "work/relay_lit_controls_wave7_s6", "relay_lit_controls_wave7_s6_results.json"),
    ("W7S-S6-rope-const-025x", "work/relay_lit_controls_wave7_s6", "relay_lit_controls_wave7_s6_results.json"),
    ("W7S-S6-rope-const-1x-blocked", "work/relay_lit_controls_wave7_s6", "relay_lit_controls_wave7_s6_results.json"),
    # 12k U_solo parent cells
    ("W7-1-base-stopL1", "work/relay_lit_controls_wave7", "relay_lit_controls_wave7_results.json"),
    ("W7-4-r12-24-base", "work/relay_lit_controls_wave7", "relay_lit_controls_wave7_results.json"),
    ("W7-4-r12-18-base", "work/relay_lit_controls_wave7", "relay_lit_controls_wave7_results.json"),
    # References (48k relays, 12k relays, textbook)
    ("W4-base-48k", "work/relay_lit_controls_wave4", "relay_lit_controls_wave4_results.json"),
    ("W7-1-lr01-stopL1", "work/relay_lit_controls_wave7", "relay_lit_controls_wave7_results.json"),
    ("W7-3-M1-blk-std", "work/relay_lit_controls_wave7", "relay_lit_controls_wave7_results.json"),
]


def _subtype(r: dict[str, Any]) -> str:
    cat = r["cat"]
    loss = float(r["loss_rep"])
    decoy = float(r.get("deep_decoy_over_clean", float("nan")))
    dl = int(r.get("relay_delta", 0))
    if cat == "T_beh":
        return "T_beh"
    if cat == "R":
        return "R_neg1" if dl == -1 else ("R_pos" if dl > 0 else f"R_d{dl}")
    if cat == "M":
        return "M_hi" if (math.isfinite(decoy) and decoy >= 0.85) else "M_lo"
    if cat == "U":
        return "U_solo" if loss <= 3.9 else "U_unst"
    return cat


def _eval_one(args: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    cell_id, npz_str, meta_rec = args
    import torch
    from tycho.tasks.induction import Induction

    torch.set_num_threads(1)
    npz_path = Path(npz_str)
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        state = {k[6:]: torch.as_tensor(f[k]) for k in f.files if k.startswith("param/")}

    cfg = meta["cfg"]
    seed = int(meta["seed"])
    nh = int(cfg["n_head"])
    rep_min, rep_max = int(cfg["rep_min"]), int(cfg["rep_max"])
    use_rope = bool(meta.get("use_rope", False))
    use_const = bool(meta.get("use_const", "const" in state))
    blocked = bool(meta.get("blocked", meta.get("mode_late") == "blocked"))

    task = Induction(cfg, seed)
    model = task.build_model()
    if use_const:
        s6.install_s6_model(
            model,
            seed=seed,
            use_const=True,
            const_scale=float(meta.get("const_scale", 1.0)),
            const_learnable=bool(meta.get("const_learnable", True)),
            blocked=blocked,
        )
    else:
        if use_rope:
            p2.patch_model_for_rope(model)
        if blocked:
            w7.install_w7_forward(model, lambda: "blocked", lambda: 1.0)
    model.load_state_dict(state)
    model.eval()

    pr = task._probe
    x_pr, rep_pr, src_pr = pr["x"], pr["rep"].numpy(), pr["src"].numpy()
    maps = [a.numpy() for a in model.attention_maps(x_pr)]
    bi, ti = np.nonzero(rep_pr)
    src = src_pr[bi, ti]
    jm1 = src - 1  # earlier occurrence of current query token x[t]: x[j-1] == x[t]
    ok_jm1 = jm1 >= 0

    a0, a1 = maps[0], maps[1]
    T_att = a0.shape[2]
    ts = np.arange(1, T_att)

    l0_dup_heads = [float(a0[bi[ok_jm1], h, ti[ok_jm1], jm1[ok_jm1]].mean()) for h in range(nh)]
    l0_prev1_heads = [float(a0[:, h, ts, ts - 1].mean()) for h in range(nh)]

    band0 = np.zeros((len(bi), nh))
    for dd in range(rep_min - 1, rep_max):
        ok = ti >= dd
        band0[ok] += a0[bi[ok], :, ti[ok], ti[ok] - dd]
    band_l0 = float(band0.mean())

    l1_jm1_heads = [float(a1[bi[ok_jm1], h, ti[ok_jm1], jm1[ok_jm1]].mean()) for h in range(nh)]
    l1_j_heads = [float(a1[bi, h, ti, src].mean()) for h in range(nh)]

    unif_all = float(np.mean(1.0 / (ti + 1.0)))
    band_width = float(rep_max - rep_min + 1)
    unif_band_flat = 1.0 / band_width
    unif_band_scaled = band_l0 / band_width

    l0_dup_max = max(l0_dup_heads)
    l0_dup_mean = float(np.mean(l0_dup_heads))

    return {
        "cell_id": cell_id,
        "seed": seed,
        "n_head": nh,
        "cat": meta_rec["cat"],
        "subtype": _subtype(meta_rec),
        "relay_delta": int(meta_rec.get("relay_delta", 0)),
        "loss_rep": float(meta_rec["loss_rep"]),
        "decoy": float(meta_rec.get("deep_decoy_over_clean", float("nan"))),
        "l0_dup_max": l0_dup_max,
        "l0_dup_mean": l0_dup_mean,
        "l0_dup_heads": [round(x, 5) for x in l0_dup_heads],
        "l0_prev1_max": max(l0_prev1_heads),
        "band_l0": band_l0,
        "l1_jm1_max": max(l1_jm1_heads),
        "l1_j_max": max(l1_j_heads),
        "unif_all": unif_all,
        "unif_band_flat": unif_band_flat,
        "unif_band_scaled": unif_band_scaled,
        "ratio_max_vs_unif_all": l0_dup_max / unif_all,
        "ratio_max_vs_band_scaled": l0_dup_max / max(unif_band_scaled, 1e-9),
        "ratio_mean_vs_band_scaled": l0_dup_mean / max(unif_band_scaled, 1e-9),
    }


def _med(xs: list[float]) -> float:
    return round(float(np.median(xs)), 4) if xs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()

    res_cache: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = {}
    tasks: list[tuple[str, str, dict[str, Any]]] = []

    for cid, wdir, rjson in COHORTS:
        if rjson not in res_cache:
            d = json.loads((REPO / "docs" / "results" / "v2_analysis" / rjson).read_text())
            m: dict[tuple[str, int, int], dict[str, Any]] = {}
            for r in d["runs"]:
                key = (r["cell_id"], int(r.get("n_head", r.get("n_heads"))), int(r["seed"]))
                m[key] = r
            res_cache[rjson] = m
        rmap = res_cache[rjson]
        paths = sorted((REPO / wdir).glob(f"{cid}_h*_s*.npz"))
        assert len(paths) == 24, f"Expected 24 checkpoints for {cid} in {wdir}, found {len(paths)}"
        for p in paths:
            parts = p.stem.split("_")
            nh = int(parts[-2][1:])
            sd = int(parts[-1][1:])
            tasks.append((cid, str(p), rmap[(cid, nh, sd)]))

    with Pool(a.jobs) as pool:
        rows = list(pool.map(_eval_one, tasks))

    by_cell: dict[str, list[dict[str, Any]]] = {}
    by_sub: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in rows:
        by_cell.setdefault(r["cell_id"], []).append(r)
        by_sub.setdefault(r["cell_id"], {}).setdefault(r["subtype"], []).append(r)

    summary_by_cell: dict[str, Any] = {}
    summary_by_subtype: dict[str, Any] = {}
    for cid, _, _ in COHORTS:
        rs = by_cell[cid]
        summary_by_cell[cid] = {
            "n": len(rs),
            "subtypes": {st: len(v) for st, v in sorted(by_sub[cid].items())},
            "med_l0_dup_max": _med([r["l0_dup_max"] for r in rs]),
            "med_l0_dup_mean": _med([r["l0_dup_mean"] for r in rs]),
            "med_l0_prev1_max": _med([r["l0_prev1_max"] for r in rs]),
            "med_band_l0": _med([r["band_l0"] for r in rs]),
            "med_l1_jm1_max": _med([r["l1_jm1_max"] for r in rs]),
            "med_l1_j_max": _med([r["l1_j_max"] for r in rs]),
            "med_ratio_max_vs_band_scaled": _med([r["ratio_max_vs_band_scaled"] for r in rs]),
            "med_ratio_max_vs_unif_all": _med([r["ratio_max_vs_unif_all"] for r in rs]),
        }
        summary_by_subtype[cid] = {}
        for st, sub in sorted(by_sub[cid].items()):
            summary_by_subtype[cid][st] = {
                "n": len(sub),
                "med_loss": _med([r["loss_rep"] for r in sub]),
                "med_decoy": _med([r["decoy"] for r in sub]),
                "med_l0_dup_max": _med([r["l0_dup_max"] for r in sub]),
                "med_l0_dup_mean": _med([r["l0_dup_mean"] for r in sub]),
                "med_l0_prev1_max": _med([r["l0_prev1_max"] for r in sub]),
                "med_l1_jm1_max": _med([r["l1_jm1_max"] for r in sub]),
                "med_l1_j_max": _med([r["l1_j_max"] for r in sub]),
                "med_ratio_max_vs_band_scaled": _med([r["ratio_max_vs_band_scaled"] for r in sub]),
                "med_ratio_max_vs_unif_all": _med([r["ratio_max_vs_unif_all"] for r in sub]),
                "l0_dup_max_ge_010": sum(r["l0_dup_max"] >= 0.10 for r in sub),
            }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "meta": {"n_cohorts": len(COHORTS), "n_checkpoints": len(rows)},
        "summary_by_cell": summary_by_cell,
        "summary_by_subtype": summary_by_subtype,
        "runs": rows,
    }, indent=2) + "\n")

    print(f"Audited {len(rows)} checkpoints -> {OUT_JSON}")
    for cid, _, _ in COHORTS:
        print(f"\n=== {cid} ===")
        for st, s in summary_by_subtype[cid].items():
            print(f"  {st:8s} (n={s['n']:2d}): loss={s['med_loss']:.3f} decoy={s['med_decoy']:.3f} | "
                  f"L0_dup_max={s['med_l0_dup_max']:.3f} (mean={s['med_l0_dup_mean']:.3f}, >=0.10:{s['l0_dup_max_ge_010']}/{s['n']}, "
                  f"xBand={s['med_ratio_max_vs_band_scaled']:.1f}x, xUnif={s['med_ratio_max_vs_unif_all']:.1f}x) "
                  f"| L0_d1={s['med_l0_prev1_max']:.3f} | L1_jm1={s['med_l1_jm1_max']:.3f} L1_j={s['med_l1_j_max']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
