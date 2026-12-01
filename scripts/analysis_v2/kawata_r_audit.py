"""Zero-training audit of Kawata et al. (2512.18634) concentration index R on Phase 1 A1/A2 cells.

In our single-repeat layout (tycho/tasks/induction.py), repeat length L is drawn uniformly from
[rep_min, rep_max=32], producing (L - 1) predictable repeated tokens per sequence at lag delta = L.
We compare Kawata's concentration ratio:
  - Sequence-level:  R_seq = max_L (q_L / L) / sum_L (q_L / L)   with q_L = 1 / (33 - rep_min)
  - Token-weighted:  R_tok = max_L (p_L / L) / sum_L (p_L / L)   with p_L propto (L - 1)
against the actual Phase 1 Textbook (B_T) and Relay (R) rates across all rep_min cells in A1 & A2,
along with the mean induction-token fraction E[(L - 1) / (seq_len - 1)].
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
P1_PATH = REPO / "docs" / "results" / "v2_analysis" / "relay_confirm_results.json"
OUT_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_kawata_r_audit.json"


def kawata_metrics(rep_min: int, rep_max: int = 32, seq_len: int = 64) -> dict[str, float]:
    ls = np.arange(rep_min, rep_max + 1, dtype=np.float64)
    q_seq = np.ones_like(ls) / len(ls)
    w_seq = q_seq / ls
    r_seq = float(w_seq.max() / w_seq.sum())

    tok_counts = ls - 1.0
    p_tok = tok_counts / tok_counts.sum()
    w_tok = p_tok / ls
    r_tok = float(w_tok.max() / w_tok.sum())

    mean_rep_frac = float(tok_counts.mean() / (seq_len - 1))
    return {
        "n_lags": int(len(ls)),
        "kawata_R_seq": round(r_seq, 5),
        "kawata_R_tok": round(r_tok, 5),
        "mean_L": round(float(ls.mean()), 2),
        "mean_rep_token_frac": round(mean_rep_frac, 4),
    }


def main() -> None:
    p1 = json.loads(P1_PATH.read_text())
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in p1["runs"]:
        cid = r["cell_id"]
        if cid.startswith("A1-") or cid.startswith("A2-"):
            by_cell[cid].append(r)

    rows = []
    for cid in sorted(by_cell):
        rs = by_cell[cid]
        n = len(rs)
        rep_min = int(rs[0]["rep_min"])
        lr = float(rs[0]["lr"])
        bs = int(rs[0]["batch_size"])
        n_T = sum(1 for r in rs if r["cat"] == "T")
        n_R = sum(1 for r in rs if r["cat"] == "R")
        n_bt = sum(1 for r in rs if r["loss_rep"] < 0.3 and r["deep_decoy_over_clean"] >= 0.9)
        km = kawata_metrics(rep_min)
        rows.append({
            "cell_id": cid,
            "rep_min": rep_min,
            "lr": lr,
            "batch_size": bs,
            "n_runs": n,
            "n_T": n_T,
            "n_BT": n_bt,
            "n_R": n_R,
            "rate_BT": round(n_bt / n, 4),
            "rate_R": round(n_R / n, 4),
            **km,
        })

    # Fixed (lr, batch_size) slices varying rep_min
    slices: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = f"lr={row['lr']:.0e}, B={row['batch_size']}"
        slices[key].append(row)

    print("=== KAWATA R AUDIT ON PHASE 1 FIXED (lr, B) SLICES ===")
    slice_summary = {}
    for key, srows in sorted(slices.items()):
        srows_sorted = sorted(srows, key=lambda r: r["rep_min"])
        if len(srows_sorted) < 2:
            continue
        print(f"\n[{key}]")
        for r in srows_sorted:
            print(
                f"  {r['cell_id']:5s} rep_min={r['rep_min']:2d}..32 (n_lags={r['n_lags']:2d}) "
                f"| R_seq={r['kawata_R_seq']:.4f} R_tok={r['kawata_R_tok']:.4f} rep_frac={r['mean_rep_token_frac']:.3f} "
                f"| B_T={r['n_BT']:2d}/{r['n_runs']:2d} ({100*r['rate_BT']:5.1f}%) | R={r['n_R']:2d}/{r['n_runs']:2d} ({100*r['rate_R']:5.1f}%)"
            )
        slice_summary[key] = srows_sorted

    out = {
        "note": (
            "In our single-repeat multi-token copying task, raising rep_min from 8->24 simultaneously "
            "(1) increases lag concentration (Kawata R_seq: 0.085->0.129; R_tok: 0.043->0.112), which in "
            "Kawata's single-token trigger task favors positional shortcuts, AND (2) raises the per-sequence "
            "predictable induction-token fraction E[(L-1)/63] from 0.302 to 0.429 (and mean lag L from 20->28). "
            "Empirically, at fixed (lr=1e-3, B=32) and (lr=2e-3, B=32), higher rep_min strongly INCREASES "
            "Textbook (B_T) rate and DECREASES Relay rate — opposite to a naive single-token Kawata R extrapolation, "
            "showing multi-token induction signal density dominates lag concentration in our layout."
        ),
        "all_a1_a2_cells": rows,
        "fixed_lr_B_slices": slice_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
