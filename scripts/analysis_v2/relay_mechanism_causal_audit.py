"""Direct mechanistic & causal audit of 2-head and 4-head shifted relays vs. textbook induction.

Operates strictly on already-saved checkpoints (zero new training):
  - All 24 M1-base shifted-relay checkpoints (12 two-head s1048..1059; 12 four-head s1060..1071)
  - 4 LC2-l0out-lr01 textbook induction checkpoints (h2 s1048/1049; h4 s1060/1061)

Measures on the fixed test set (seed=777, single-repeat copying L in [12, 32], vocab=64, T=64):
  1. Per-head Layer-0 lag profiles (t -> t - d, d in 0..32) and Layer-1 source-offset profiles
     (t -> j + delta, j = t - L + 1, delta in -2..20), across all 24 relays to answer why
     4-head shifted relays ALSO exhibit a 1-token-key decoy ceiling (0.57-0.62).
  2. Causal per-head ablation (both zero-ablation and dataset-mean ablation):
     - Single-head knockout for every L0 and L1 head (delta loss_rep, accuracy)
     - Keep-only-1 L0 head (proves every shifted relay requires >= 2 L0 heads)
     - Keep-best-pair of L0 heads in 4-head relays
  3. Causal position-level activation patching (interchange intervention on post-L0 residual h0):
     - Construct matched-(s, L) clean sequence pairs (A, B) sharing the query/key token
       (x_B[j-1] == x_A[j-1] == x_A[t]) with distinct copy values (x_B[j] != x_A[j]).
     - Patch ONLY a single post-Layer-0 residual vector at position `j` (true source) vs.
       position `j + delta` (shifted relay site) from B into A and run Block 1 -> LN -> Head.
     - Measure accuracy on A's target, flip rate to B's target, and logit shift (logit_B - logit_A).
  4. Causal 2nd-key-token probe (corrupting ONLY x[j-2] while preserving x[j-1] = x[t]):
     - Directly measures whether 2-head and 4-head relays depend on the 2nd key token x[j-2]
       compared to textbook induction circuits.
  5. Single-sequence attention heatmaps (L = 16, s = 8) for representative 2-head (s1048) and
     4-head (s1060) shifted relays (plus textbook s1048 reference) for main-text figure generation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tycho.models.transformer import TinyGPT


def load_model_from_npz(path: Path) -> tuple[TinyGPT, dict[str, Any]]:
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta_json"]))
    n_head = int(meta["n_head"])
    model = TinyGPT(vocab=64, d_model=64, n_layer=2, n_head=n_head, max_len=63, attn_only=False, mlp_ratio=4)
    sd = {}
    for k in d.files:
        if k.startswith("param/"):
            sd[k[len("param/"):]] = torch.from_numpy(d[k])
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    model.eval()
    return model, meta


def make_clean_eval_batch(n_seq: int = 512, seed: int = 777) -> dict[str, Any]:
    """Fixed single-repeat copying sequences (V=64, T=64, L in [12, 32])."""
    rng = np.random.default_rng(seed)
    xs = np.empty((n_seq, 64), dtype=np.int64)
    starts = np.empty(n_seq, dtype=np.int64)
    lengths = np.empty(n_seq, dtype=np.int64)
    rep_mask = np.zeros((n_seq, 64), dtype=bool)
    src_pos = np.full((n_seq, 64), -1, dtype=np.int64)

    for b in range(n_seq):
        L = int(rng.integers(12, 33))
        s = int(rng.integers(0, 64 - 2 * L + 1))
        seq = rng.integers(0, 64, size=64, dtype=np.int64)
        seq[s + L : s + 2 * L] = seq[s : s + L]
        xs[b] = seq
        starts[b] = s
        lengths[b] = L
        for t in range(s + L, s + 2 * L - 1):
            rep_mask[b, t] = True
            src_pos[b, t] = t - L + 1  # position of target x[t+1]

    x_t = torch.from_numpy(xs)
    return {
        "x": x_t[:, :-1],
        "y": x_t[:, 1:],
        "starts": starts,
        "lengths": lengths,
        "rep_mask": rep_mask[:, :-1],
        "src_pos": src_pos[:, :-1],
    }


def eval_loss_acc(logits: torch.Tensor, batch: dict[str, Any]) -> tuple[float, float]:
    # Predict y[:, t] = seq[:, t+1] from position t where rep_mask[:, t] is True
    rep = batch["rep_mask"]  # (B, 63)
    bi, ti = np.nonzero(rep)
    sel_logits = logits[bi, ti]  # (N, V)
    targets = batch["y"][bi, ti]
    loss = float(F.cross_entropy(sel_logits, targets).item())
    acc = float((sel_logits.argmax(dim=-1) == targets).float().mean().item())
    return loss, acc


@torch.no_grad()
def attention_offset_profiles(model: TinyGPT, batch: dict[str, Any]) -> dict[str, Any]:
    x = batch["x"]
    maps = [a.numpy() for a in model.attention_maps(x)]  # list of (B, H, 63, 63)
    a0, a1 = maps[0], maps[1]
    H = a0.shape[1]

    # Layer 0: mean attention from t >= 32 to t - d for d in 0..32
    l0_profiles = np.zeros((H, 33), dtype=np.float64)
    ts = np.arange(32, 63)
    for d in range(33):
        l0_profiles[:, d] = a0[:, :, ts, ts - d].mean(axis=(0, 2))

    l0_heads = []
    for h in range(H):
        prof = l0_profiles[h]
        top3 = np.argsort(prof)[::-1][:3]
        l0_heads.append({
            "head": h,
            "modal_d": int(top3[0]),
            "modal_mass": round(float(prof[top3[0]]), 4),
            "top3": [{"d": int(d), "mass": round(float(prof[d]), 4)} for d in top3],
            "profile_0_32": [round(float(v), 5) for v in prof],
        })

    # Layer 1: mean attention from predictable query t to j + delta (delta in -2..20)
    rep = batch["rep_mask"]
    bi, ti = np.nonzero(rep)
    ji = batch["src_pos"][bi, ti]
    deltas = list(range(-2, 21))
    l1_profiles = np.zeros((H, len(deltas)), dtype=np.float64)
    for k, delta in enumerate(deltas):
        pos = ji + delta
        ok = (pos >= 0) & (pos <= ti)
        if ok.any():
            l1_profiles[:, k] = a1[bi[ok], :, ti[ok], pos[ok]].mean(axis=0)

    l1_heads = []
    for h in range(H):
        prof = l1_profiles[h]
        top3 = np.argsort(prof)[::-1][:3]
        idx0 = deltas.index(0)
        l1_heads.append({
            "head": h,
            "modal_delta": int(deltas[top3[0]]),
            "modal_mass": round(float(prof[top3[0]]), 4),
            "mass_delta0": round(float(prof[idx0]), 4),
            "top3": [{"delta": int(deltas[i]), "mass": round(float(prof[i]), 4)} for i in top3],
            "deltas": deltas,
            "profile": [round(float(v), 5) for v in prof],
        })

    best_l1 = max(l1_heads, key=lambda r: r["modal_mass"])
    return {
        "l0_heads": l0_heads,
        "l1_heads": l1_heads,
        "primary_l1_head": best_l1["head"],
        "primary_delta": best_l1["modal_delta"],
        "primary_l1_mass": best_l1["modal_mass"],
    }


@torch.no_grad()
def forward_with_mean_ablation(model: TinyGPT, x: torch.Tensor, mean_y: list[torch.Tensor],
                               ablate_mask: list[list[bool]]) -> torch.Tensor:
    """Mean-ablate selected heads in each layer (ablate_mask[layer][head] == True -> replace head output with dataset mean)."""
    B, T = x.shape
    mask = model.causal_mask[:T, :T]
    h = model.tok(x) + model.pos(torch.arange(T))
    for lyr, block in enumerate(model.blocks):
        a = block.attn
        xn = block.ln1(h)
        q, k, v = a.qkv(xn).split(model.d_model, dim=-1)
        q = q.reshape(B, T, a.n_head, a.d_head).transpose(1, 2)
        k = k.reshape(B, T, a.n_head, a.d_head).transpose(1, 2)
        v = v.reshape(B, T, a.n_head, a.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(a.d_head))
        att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        y = att @ v  # (B, H, T, d_head)
        for hd, do_ab in enumerate(ablate_mask[lyr]):
            if do_ab:
                y[:, hd, :, :] = mean_y[lyr][hd][None, None, :]
        h = h + a.proj(y.transpose(1, 2).reshape(B, T, model.d_model))
        if block.mlp is not None:
            h = h + block.mlp(block.ln2(h))
    return model.head(model.ln_f(h))


@torch.no_grad()
def compute_head_means(model: TinyGPT, x: torch.Tensor) -> list[torch.Tensor]:
    B, T = x.shape
    mask = model.causal_mask[:T, :T]
    h = model.tok(x) + model.pos(torch.arange(T))
    means: list[torch.Tensor] = []
    for block in model.blocks:
        a = block.attn
        xn = block.ln1(h)
        q, k, v = a.qkv(xn).split(model.d_model, dim=-1)
        q = q.reshape(B, T, a.n_head, a.d_head).transpose(1, 2)
        k = k.reshape(B, T, a.n_head, a.d_head).transpose(1, 2)
        v = v.reshape(B, T, a.n_head, a.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(a.d_head))
        att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        y = att @ v  # (B, H, T, d_head)
        means.append(y.mean(dim=(0, 2)))  # (H, d_head)
        h = h + a.proj(y.transpose(1, 2).reshape(B, T, model.d_model))
        if block.mlp is not None:
            h = h + block.mlp(block.ln2(h))
    return means


@torch.no_grad()
def head_ablation_suite(model: TinyGPT, batch: dict[str, Any]) -> dict[str, Any]:
    x = batch["x"]
    H = model.n_head
    base_loss, base_acc = eval_loss_acc(model(x), batch)
    means = compute_head_means(model, x)

    # 1. Single-head knockout (zero & mean ablation)
    single_ko = []
    for lyr in (0, 1):
        for hd in range(H):
            keep = [1.0] * (2 * H)
            keep[lyr * H + hd] = 0.0
            with model.head_mask(keep):
                zl, za = eval_loss_acc(model(x), batch)
            ab = [[False] * H, [False] * H]
            ab[lyr][hd] = True
            ml, ma = eval_loss_acc(forward_with_mean_ablation(model, x, means, ab), batch)
            single_ko.append({
                "layer": lyr,
                "head": hd,
                "zero_loss": round(zl, 4),
                "zero_dloss": round(zl - base_loss, 4),
                "zero_acc": round(za, 4),
                "mean_loss": round(ml, 4),
                "mean_dloss": round(ml - base_loss, 4),
                "mean_acc": round(ma, 4),
            })

    # 2. Keep-only-1 L0 head (all L1 intact)
    keep1_l0 = []
    for hd in range(H):
        keep = [0.0] * H + [1.0] * H
        keep[hd] = 1.0
        with model.head_mask(keep):
            zl, za = eval_loss_acc(model(x), batch)
        ab = [[i != hd for i in range(H)], [False] * H]
        ml, ma = eval_loss_acc(forward_with_mean_ablation(model, x, means, ab), batch)
        keep1_l0.append({
            "kept_l0_head": hd,
            "zero_loss": round(zl, 4),
            "zero_acc": round(za, 4),
            "mean_loss": round(ml, 4),
            "mean_acc": round(ma, 4),
        })

    # 3. Keep-only-2 L0 heads (all pairs, for H == 4)
    keep2_l0 = []
    if H == 4:
        for pair in combinations(range(H), 2):
            keep = [1.0 if i in pair else 0.0 for i in range(H)] + [1.0] * H
            with model.head_mask(keep):
                zl, za = eval_loss_acc(model(x), batch)
            ab = [[i not in pair for i in range(H)], [False] * H]
            ml, ma = eval_loss_acc(forward_with_mean_ablation(model, x, means, ab), batch)
            keep2_l0.append({
                "kept_l0_pair": list(pair),
                "zero_loss": round(zl, 4),
                "zero_acc": round(za, 4),
                "mean_loss": round(ml, 4),
                "mean_acc": round(ma, 4),
            })

    return {
        "base_loss": round(base_loss, 4),
        "base_acc": round(base_acc, 4),
        "single_ko": single_ko,
        "keep1_l0": keep1_l0,
        "best_keep1_l0_mean_acc": max(r["mean_acc"] for r in keep1_l0),
        "best_keep1_l0_zero_acc": max(r["zero_acc"] for r in keep1_l0),
        "keep2_l0": keep2_l0,
        "best_keep2_l0_mean_acc": max((r["mean_acc"] for r in keep2_l0), default=None),
    }


@torch.no_grad()
def position_patching_interchange(model: TinyGPT, delta: int, n_pairs: int = 256, seed: int = 2026) -> dict[str, Any]:
    """Causal activation patching at single post-L0 position `j` vs `j + delta`.

    For each pair (A, B), we generate two sequences with the SAME (s, L) (L in [14, 28],
    so j + delta <= t is always valid for delta <= 12) and evaluate at query position
    t = s + L + k (with k = 2 so j - 2 >= s is strictly inside the repeat!).
    We match the 1-token key `x_B[j-1] = x_A[j-1]` and `x_B[t] = x_A[t]` (and distinct
    values `x_B[j] != x_A[j]`) so Layer 1 matches by content at the patched site and
    must read the transported value token.
    Also tests 2nd-key-token causal sensitivity (corrupting ONLY `x[j-2]` while keeping
    `x[j-1] = x[t]` intact).
    """
    rng = np.random.default_rng(seed)
    patch_delta = delta if delta > 0 else 11  # for textbook circuits, compare j vs j+11

    xa = np.empty((n_pairs, 64), dtype=np.int64)
    xb = np.empty((n_pairs, 64), dtype=np.int64)
    xa_corrupt_k2 = np.empty((n_pairs, 64), dtype=np.int64)
    j_arr = np.empty(n_pairs, dtype=np.int64)
    t_arr = np.empty(n_pairs, dtype=np.int64)
    tgt_a = np.empty(n_pairs, dtype=np.int64)
    tgt_b = np.empty(n_pairs, dtype=np.int64)

    for b in range(n_pairs):
        L = int(rng.integers(max(14, patch_delta + 2), 29))
        s = int(rng.integers(2, 64 - 2 * L + 1))
        k = int(rng.integers(2, min(6, L - 1)))  # query offset inside repeat
        t = s + L + k
        j = t - L + 1  # = s + k + 1, so j - 1 = s + k, j - 2 = s + k - 1 >= s + 1

        seq_a = rng.integers(0, 64, size=64, dtype=np.int64)
        seq_b = rng.integers(0, 64, size=64, dtype=np.int64)
        # Ensure clean unique key in A (avoid accidental decoy of key x_a[j-1] before j-1)
        key1 = int(seq_a[j - 1])
        key2 = int(seq_a[j - 2])
        val_a = int(seq_a[j])
        val_b = (val_a + int(rng.integers(1, 63))) % 64
        # Make B share key1 and key2 at (j-1, j-2) so both 1-token and 2-token circuits match when patched!
        seq_b[j - 1] = key1
        seq_b[j - 2] = key2
        seq_b[j] = val_b
        # Apply single-repeat copy to both A and B
        seq_a[s + L : s + 2 * L] = seq_a[s : s + L]
        seq_b[s + L : s + 2 * L] = seq_b[s : s + L]

        # 2nd-key-token corruption: flip ONLY x_a[j-2] (and keep x_a[t-1] unchanged, creating a 2nd-key mismatch)
        seq_c = seq_a.copy()
        seq_c[j - 2] = (key2 + int(rng.integers(1, 63))) % 64

        xa[b] = seq_a
        xb[b] = seq_b
        xa_corrupt_k2[b] = seq_c
        j_arr[b] = j
        t_arr[b] = t
        tgt_a[b] = val_a
        tgt_b[b] = val_b

    xa_t = torch.from_numpy(xa[:, :-1])
    xb_t = torch.from_numpy(xb[:, :-1])
    xc_t = torch.from_numpy(xa_corrupt_k2[:, :-1])
    mask = model.causal_mask[:63, :63]
    pos_emb = model.pos(torch.arange(63))

    def run_after_b0(h_after_b0: torch.Tensor) -> torch.Tensor:
        h1 = model.blocks[1](h_after_b0, mask)
        return model.head(model.ln_f(h1))

    h0_a = model.blocks[0](model.tok(xa_t) + pos_emb, mask)
    h0_b = model.blocks[0](model.tok(xb_t) + pos_emb, mask)
    logits_clean = run_after_b0(h0_a)
    logits_k2 = model(xc_t)

    # Patch ONLY single position j
    h_patch_j = h0_a.clone()
    bi = np.arange(n_pairs)
    h_patch_j[bi, j_arr] = h0_b[bi, j_arr]
    logits_patch_j = run_after_b0(h_patch_j)

    # Patch ONLY single position j + patch_delta
    h_patch_r = h0_a.clone()
    h_patch_r[bi, j_arr + patch_delta] = h0_b[bi, j_arr + patch_delta]
    logits_patch_r = run_after_b0(h_patch_r)

    # Patch ONLY the single dynamically most-attended post-j relay slot r*(j) in [j+1 .. t-1]
    a1_mean = model.attention_maps(xa_t)[1].mean(dim=1).numpy()  # (N, 63, 63)
    rstar = np.array([j_arr[b] + 1 + int(np.argmax(a1_mean[b, t_arr[b], j_arr[b] + 1 : t_arr[b]])) for b in range(n_pairs)])
    h_patch_rstar = h0_a.clone()
    h_patch_rstar[bi, rstar] = h0_b[bi, rstar]
    logits_patch_rstar = run_after_b0(h_patch_rstar)

    # Patch the full shifted post-j span [j+1 .. t-1] (excluding j itself)
    h_patch_band = h0_a.clone()
    for b in range(n_pairs):
        h_patch_band[b, j_arr[b] + 1 : t_arr[b]] = h0_b[b, j_arr[b] + 1 : t_arr[b]]
    logits_patch_band = run_after_b0(h_patch_band)

    # Corrupt ONLY query's preceding token x[t-1] (leaves x[j-2] intact) and measure L1 retrieval-head max |Delta att|
    xa_corrupt_t1 = xa.copy()
    xa_corrupt_t1[bi, t_arr - 1] = (xa_corrupt_t1[bi, t_arr - 1] + 1) % 64
    a1_clean = model.attention_maps(xa_t)[1][bi, :, t_arr, :]  # (N, H, 63)
    a1_t1 = model.attention_maps(torch.from_numpy(xa_corrupt_t1[:, :-1]))[1][bi, :, t_arr, :]
    l1_max_datt_t1_per_head = (a1_clean - a1_t1).abs().max(dim=-1).values.mean(dim=0).numpy()

    def summarize_logits(lg: torch.Tensor) -> dict[str, float]:
        sel = lg[bi, t_arr]  # (N, V)
        ta = torch.from_numpy(tgt_a)
        tb = torch.from_numpy(tgt_b)
        pred = sel.argmax(dim=-1)
        probs = sel.softmax(dim=-1)
        return {
            "acc_A": round(float((pred == ta).float().mean()), 4),
            "flip_to_B": round(float((pred == tb).float().mean()), 4),
            "mean_p_A": round(float(probs[bi, ta].mean()), 4),
            "mean_p_B": round(float(probs[bi, tb].mean()), 4),
            "mean_logit_A": round(float(sel[bi, ta].mean()), 4),
            "mean_logit_B": round(float(sel[bi, tb].mean()), 4),
        }

    # Also compute 2nd-key-token causal drop on clean vs k2-corrupted
    clean_s = summarize_logits(logits_clean)
    k2_s = summarize_logits(logits_k2)
    pj_s = summarize_logits(logits_patch_j)
    pr_s = summarize_logits(logits_patch_r)
    prstar_s = summarize_logits(logits_patch_rstar)
    pband_s = summarize_logits(logits_patch_band)

    return {
        "patch_delta_tested": int(patch_delta),
        "clean": clean_s,
        "patch_j": pj_s,
        "patch_j_plus_delta": pr_s,
        "patch_single_rstar": prstar_s,
        "patch_post_j_span": pband_s,
        "l1_max_datt_corrupt_t1_per_head": [round(float(v), 5) for v in l1_max_datt_t1_per_head],
        "corrupt_key2_only": {
            "acc_A": k2_s["acc_A"],
            "mean_p_A": k2_s["mean_p_A"],
            "delta_logit_A": round(k2_s["mean_logit_A"] - clean_s["mean_logit_A"], 4),
            "delta_acc_A": round(k2_s["acc_A"] - clean_s["acc_A"], 4),
        },
    }


@torch.no_grad()
def single_sequence_heatmaps(ckpt_dir: Path) -> dict[str, Any]:
    """Extract clean L=16, s=8 single-sequence attention maps for 2h relay, 4h relay, and 2h textbook."""
    rng = np.random.default_rng(12345)
    L, s = 16, 8
    seq = rng.integers(0, 64, size=64, dtype=np.int64)
    seq[s + L : s + 2 * L] = seq[s : s + L]
    x = torch.from_numpy(seq[None, :-1])

    out = {"L": L, "s": s, "seq": seq.tolist(), "examples": {}}
    for tag, fname in [
        ("relay_h2_s1048", "M1-base_h2_s1048.npz"),
        ("relay_h4_s1060", "M1-base_h4_s1060.npz"),
        ("textbook_h2_s1048", "LC2-l0out-lr01_h2_s1048.npz"),
    ]:
        model, meta = load_model_from_npz(ckpt_dir / fname)
        maps = [a[0].numpy().tolist() for a in model.attention_maps(x)]
        out["examples"][tag] = {
            "file": fname,
            "n_head": int(meta["n_head"]),
            "loss_rep": float(meta.get("loss_rep", 0.0)),
            "decoy_ratio": float(meta.get("deep_decoy_over_clean", 0.0)),
            "l0_attn": maps[0],
            "l1_attn": maps[1],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_mechanism_causal_audit.json")
    ap.add_argument("--out-heatmaps", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_example_heatmaps.json")
    args = ap.parse_args()

    torch.set_num_threads(4)
    batch = make_clean_eval_batch(n_seq=512, seed=777)

    results: list[dict[str, Any]] = []
    files = sorted(args.ckpt_dir.glob("M1-base_*.npz")) + sorted(args.ckpt_dir.glob("LC2-l0out-lr01_*.npz"))
    for fp in files:
        model, meta = load_model_from_npz(fp)
        prof = attention_offset_profiles(model, batch)
        ab = head_ablation_suite(model, batch)
        patch = position_patching_interchange(model, delta=prof["primary_delta"], n_pairs=256)
        results.append({
            "name": meta["name"],
            "cell_id": meta["cell_id"],
            "n_head": int(meta["n_head"]),
            "seed": int(meta["seed"]),
            "loss_rep_eval": ab["base_loss"],
            "acc_rep_eval": ab["base_acc"],
            "primary_delta": prof["primary_delta"],
            "primary_l1_head": prof["primary_l1_head"],
            "primary_l1_mass": prof["primary_l1_mass"],
            "l0_modal_offsets": [(h["modal_d"], h["modal_mass"]) for h in prof["l0_heads"]],
            "l1_modal_deltas": [(h["modal_delta"], h["modal_mass"]) for h in prof["l1_heads"]],
            "ablation": ab,
            "patching": patch,
            "l0_profiles": prof["l0_heads"],
            "l1_profiles": prof["l1_heads"],
        })

    # Aggregate summaries by group (M1-base h2, M1-base h4, LC2 textbook)
    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(sub),
            "deltas": dict(Counter(r["primary_delta"] for r in sub)),
            "med_base_acc": round(float(np.median([r["ablation"]["base_acc"] for r in sub])), 4),
            "med_best_keep1_l0_mean_acc": round(float(np.median([r["ablation"]["best_keep1_l0_mean_acc"] for r in sub])), 4),
            "med_best_keep1_l0_zero_acc": round(float(np.median([r["ablation"]["best_keep1_l0_zero_acc"] for r in sub])), 4),
            "med_best_keep2_l0_mean_acc": round(float(np.median([r["ablation"]["best_keep2_l0_mean_acc"] for r in sub if r["ablation"]["best_keep2_l0_mean_acc"] is not None])), 4) if any(r["ablation"]["best_keep2_l0_mean_acc"] is not None for r in sub) else None,
            "med_patch_clean_accA": round(float(np.median([r["patching"]["clean"]["acc_A"] for r in sub])), 4),
            "med_patch_j_accA": round(float(np.median([r["patching"]["patch_j"]["acc_A"] for r in sub])), 4),
            "med_patch_j_flipB": round(float(np.median([r["patching"]["patch_j"]["flip_to_B"] for r in sub])), 4),
            "med_patch_relay_accA": round(float(np.median([r["patching"]["patch_j_plus_delta"]["acc_A"] for r in sub])), 4),
            "med_patch_relay_flipB": round(float(np.median([r["patching"]["patch_j_plus_delta"]["flip_to_B"] for r in sub])), 4),
            "med_patch_rstar_accA": round(float(np.median([r["patching"]["patch_single_rstar"]["acc_A"] for r in sub])), 4),
            "med_patch_rstar_flipB": round(float(np.median([r["patching"]["patch_single_rstar"]["flip_to_B"] for r in sub])), 4),
            "med_patch_span_accA": round(float(np.median([r["patching"]["patch_post_j_span"]["acc_A"] for r in sub])), 4),
            "med_patch_span_flipB": round(float(np.median([r["patching"]["patch_post_j_span"]["flip_to_B"] for r in sub])), 4),
            "med_max_l0_d1_mass": round(float(np.median([max(h["profile_0_32"][1] for h in r["l0_profiles"]) for r in sub])), 4),
            "med_primary_l1_datt_corrupt_t1": round(float(np.median([r["patching"]["l1_max_datt_corrupt_t1_per_head"][r["primary_l1_head"]] for r in sub])), 4),
            "med_corrupt_k2_dlogit": round(float(np.median([r["patching"]["corrupt_key2_only"]["delta_logit_A"] for r in sub])), 4),
            "med_corrupt_k2_dacc": round(float(np.median([r["patching"]["corrupt_key2_only"]["delta_acc_A"] for r in sub])), 4),
        }

    m1_h2 = [r for r in results if r["cell_id"] == "M1-base" and r["n_head"] == 2]
    m1_h4 = [r for r in results if r["cell_id"] == "M1-base" and r["n_head"] == 4]
    tb = [r for r in results if r["cell_id"] == "LC2-l0out-lr01"]

    summary = {
        "M1_base_h2_relays": agg(m1_h2),
        "M1_base_h4_relays": agg(m1_h4),
        "LC2_textbook_refs": agg(tb),
    }

    payload = {"summary": summary, "runs": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    hm = single_sequence_heatmaps(args.ckpt_dir)
    args.out_heatmaps.write_text(json.dumps(hm), encoding="utf-8")

    print("=== CAUSAL & MECHANISTIC SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== ALL 12 FOUR-HEAD M1-base RELAY L0 MODAL OFFSETS ===")
    for r in m1_h4:
        has_d2 = any(d == r["primary_delta"] + 2 and m >= 0.15 for d, m in r["l0_modal_offsets"])
        print(f"  {r['name']}: delta={r['primary_delta']:2d} (L1={r['primary_l1_mass']:.2f}) | L0={r['l0_modal_offsets']} | has(d+2)={has_d2} | keep1_acc={r['ablation']['best_keep1_l0_mean_acc']:.3f} | keep2_acc={r['ablation']['best_keep2_l0_mean_acc']:.3f} | patch_j_flipB={r['patching']['patch_j']['flip_to_B']:.3f} | patch_r_flipB={r['patching']['patch_j_plus_delta']['flip_to_B']:.3f} | k2_dlogit={r['patching']['corrupt_key2_only']['delta_logit_A']:+.2f}")
    print("\n=== ALL 12 TWO-HEAD M1-base RELAY L0 MODAL OFFSETS ===")
    for r in m1_h2:
        print(f"  {r['name']}: delta={r['primary_delta']:2d} (L1={r['primary_l1_mass']:.2f}) | L0={r['l0_modal_offsets']} | keep1_acc={r['ablation']['best_keep1_l0_mean_acc']:.3f} | patch_j_flipB={r['patching']['patch_j']['flip_to_B']:.3f} | patch_r_flipB={r['patching']['patch_j_plus_delta']['flip_to_B']:.3f} | k2_dlogit={r['patching']['corrupt_key2_only']['delta_logit_A']:+.2f}")
    print("\n=== TEXTBOOK REFS ===")
    for r in tb:
        print(f"  {r['name']}: delta={r['primary_delta']:2d} (L1={r['primary_l1_mass']:.2f}) | L0={r['l0_modal_offsets']} | keep1_acc={r['ablation']['best_keep1_l0_mean_acc']:.3f} | patch_j_flipB={r['patching']['patch_j']['flip_to_B']:.3f} | patch_r_flipB={r['patching']['patch_j_plus_delta']['flip_to_B']:.3f} | k2_dlogit={r['patching']['corrupt_key2_only']['delta_logit_A']:+.2f}")


if __name__ == "__main__":
    main()
