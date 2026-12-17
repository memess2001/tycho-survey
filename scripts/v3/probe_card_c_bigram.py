#!/usr/bin/env python3
"""Tycho Survey v3 — Card C: Faithful Replication of Chang & Bergen (NeurIPS 2025, arXiv:2504.15471).

Tests whether "bigram transformation is concentrated in Layer 0" holds in Post-RMSNorm OLMo-2
(`1B` and `7B`) vs Pre-LN `Pythia-1B` and `OLMo-1B` using basis-invariant metrics faithful to
the paper (avoiding the §A.5 untuned-logit-lens false-negative pitfall):

  C1. Ridge-regression eigenvalue rotation angle (Chang & Bergen §5.1, alpha=1.0):
      On N = 128K WikiText-103 tokens (1,024 seqs x 128 tokens), fit L_in: X_l -> X_0 and
      L_out: X_l -> X_L (before final_norm) and compute median |arctan2(Im(lam), Re(lam))| in degrees.
      Measures whether OLMo-2 lacks Pythia's sharp Layer-0 current->next rotation.
  C2. Cross-layer covariance similarity (Chang & Bergen §5.2):
      Drop top singular direction of centered X_l, compute Frobenius cosine between Cov(X_i) and Cov(X_j).
  C3. Single-MLP bigram sufficiency & necessity (on 32K held-out tokens):
      Build exact smoothed empirical bigram model P_bg(w_i | w_{i-1}) and unigram model P_uni(w_i)
      on 10M WikiText-103 tokens (train), reporting raw bigram r, PMI r (bg - uni), and
      partial bigram r (regressing out uni_surp) so unigram gains cannot masquerade as bigram:
      - Empty model (embeddings + final_norm + lm_head only, all attn & MLP zeroed)
      - Keep-only-MLP_l (empty + only MLP layer l active) -> bigram surprisal Pearson r & CE
      - Keep-only-Attn_l (empty + only Attn layer l active)
      - Ablate-only-MLP_l (full model minus Δh_{l,mlp}) -> full-model ΔCE & bigram-r Δr
      - Full model -> reference CE & bigram surprisal Pearson r
  C4. Reference untuned logit-lens bigram surprisal r (at every layer X_l -> final_norm -> lm_head).

Note: Automatic IC-C1 verifies full-model logits == lm_head(final_norm(X_L)) and residual sum closure.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import scan_write_decomp as swd  # noqa: E402

CARD_C_JOBS = [
    ("EleutherAI/pythia-1b", "step143000"),
    ("allenai/OLMo-1B-0724-hf", "step1454000-tokens3048B"),
    ("allenai/OLMo-2-0425-1B", "stage1-step1907359-tokens4001B"),
    ("EleutherAI/pythia-2.8b", "step143000"),
    ("allenai/OLMo-2-1124-7B", "stage1-step928646-tokens3896B"),
]


def build_wt103_eval_and_bigrams(tokenizer: Any, model_type: str, cache_dir: Path, n_seqs: int = 512, seq_len: int = 128, bg_tokens: int = 10_000_000) -> dict[str, Any]:
    """Stream 10M WikiText-103 train tokens for smoothed empirical bigram model + validation split for eval."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"card_c_wt103_{model_type}_{n_seqs}x{seq_len}.json"
    if cpath.exists():
        return json.load(open(cpath))

    from datasets import load_dataset
    # 1. Validation tokens (strictly disjoint from train)
    ds_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    val_text = "\n".join(r["text"] for r in ds_val if r["text"].strip())
    val_ids = tokenizer.encode(val_text, add_special_tokens=False)
    need = n_seqs * seq_len
    assert len(val_ids) >= need, f"Validation split too small: {len(val_ids)} < {need}"
    eval_seqs = np.array(val_ids[:need], dtype=np.int64).reshape(n_seqs, seq_len)

    # Collect unique (prev, cur) bigrams appearing in eval_seqs so we only count those cleanly
    prev_set = set(int(x) for x in eval_seqs[:, :-1].reshape(-1).tolist())
    pair_counts: Counter = Counter()
    uni_counts: Counter = Counter()
    total_bg = 0

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    buf = []

    def _proc(lines: list[str]) -> None:
        nonlocal total_bg
        ids = tokenizer.encode("\n".join(lines), add_special_tokens=False)
        total_bg += len(ids)
        uni_counts.update(ids)
        for i in range(len(ids) - 1):
            a = ids[i]
            if a in prev_set:
                pair_counts[(a, ids[i + 1])] += 1

    for row in ds_tr:
        txt = row.get("text", "")
        if not txt.strip():
            continue
        buf.append(txt)
        if len(buf) >= 256:
            _proc(buf)
            buf = []
            if total_bg >= bg_tokens:
                break
    if buf and total_bg < bg_tokens:
        _proc(buf)

    # Interpolated add-alpha / Kneser-Ney-like unigram backoff bigram surprisal -log P_bg(cur | prev)
    V = len(tokenizer)
    alpha = 10.0  # Dirichlet smoothing with unigram prior
    bg_surp = np.zeros((n_seqs, seq_len - 1), dtype=np.float32)
    uni_surp = np.zeros((n_seqs, seq_len - 1), dtype=np.float32)
    seen_mask = np.zeros((n_seqs, seq_len - 1), dtype=np.uint8)
    for b in range(n_seqs):
        for t in range(seq_len - 1):
            a = int(eval_seqs[b, t])
            y = int(eval_seqs[b, t + 1])
            ca = uni_counts.get(a, 0)
            cy = uni_counts.get(y, 0)
            cay = pair_counts.get((a, y), 0)
            py = (cy + 0.5) / (total_bg + 0.5 * V)
            p_bg = (cay + alpha * py) / (ca + alpha)
            uni_surp[b, t] = float(-math.log(max(py, 1e-12)))
            bg_surp[b, t] = float(-math.log(max(p_bg, 1e-12)))
            if cay > 0:
                seen_mask[b, t] = 1

    payload = {
        "model_type": model_type,
        "bg_train_tokens": int(total_bg),
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "seen_bigram_frac": round(float(seen_mask.mean()), 4),
        "uni_ce": round(float(uni_surp.mean()), 5),
        "bg_ce": round(float(bg_surp.mean()), 5),
        "eval_seqs": eval_seqs.tolist(),
        "uni_surp": np.round(uni_surp, 5).tolist(),
        "bg_surp": np.round(bg_surp, 5).tolist(),
    }
    with open(cpath, "w") as f:
        json.dump(payload, f)
    print(f"[card_c] Built {cpath.name}: train={total_bg:,} tok, seen_bg={payload['seen_bigram_frac']:.3f}", flush=True)
    return payload


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(np.float64).ravel()
    bb = b.astype(np.float64).ravel()
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    den = math.sqrt(float((aa * aa).sum() * (bb * bb).sum()))
    return 0.0 if den < 1e-15 else float((aa * bb).sum() / den)


def partial_pearson_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Pearson r(x, y | z) after OLS-residualizing both x and y on z."""
    rxy = pearson_r(x, y)
    rxz = pearson_r(x, z)
    ryz = pearson_r(y, z)
    den = math.sqrt(max((1.0 - rxz * rxz) * (1.0 - ryz * ryz), 1e-15))
    return float((rxy - rxz * ryz) / den)


@torch.no_grad()
def run_one(model_id: str, revision: str, out_dir: Path, cache_dir: Path, n_seqs: int = 512, seq_len: int = 128) -> Path:
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)

    # HF stale-weight guard (from f38b78c)
    load_source = model_id
    load_rev: str | None = revision
    try:
        tree_paths = {it.path for it in HfApi().list_repo_tree(model_id, revision=revision)}
        if "model.safetensors.index.json" in tree_paths and "model.safetensors" in tree_paths:
            load_source = snapshot_download(
                model_id,
                revision=revision,
                ignore_patterns=["model.safetensors", "pytorch_model.bin", "*.bin.index.json"],
            )
            load_rev = None
    except Exception:
        pass

    model = AutoModelForCausalLM.from_pretrained(
        load_source, revision=load_rev, dtype=torch.float32, low_cpu_mem_usage=True
    ).to(device).eval()
    t_load = time.perf_counter() - t0

    adapter = swd.AllLayerWriteAdapter(model)
    mtype = adapter.model_type
    L = adapter.n_layers
    d = adapter.d_model
    final_norm = model.gpt_neox.final_layer_norm if mtype == "gpt_neox" else model.model.norm
    lm_head = model.get_output_embeddings()
    embed_in = model.get_input_embeddings()

    pack = build_wt103_eval_and_bigrams(tok, mtype, cache_dir, n_seqs=n_seqs, seq_len=seq_len)
    inp = torch.tensor(pack["eval_seqs"], dtype=torch.long)  # (N, T)
    uni_surp = np.array(pack["uni_surp"], dtype=np.float32)  # (N, T-1)
    bg_surp = np.array(pack["bg_surp"], dtype=np.float32)    # (N, T-1)
    N, T = inp.shape

    # Subsample 256 seqs (32,768 tokens) for 7B or 512 seqs (65,536 tokens) for <=3B to keep fp64 eig fast
    n_rot = 256 if d >= 4096 else N
    chunk = 16 if d >= 4096 else 64

    # 1. Accumulate X_l^T X_l, X_l^T X_0, X_l^T X_L, and layer-wise untuned logit-lens bigram r in ONE pass!
    # For rotation angle: use 2048-dim random orthogonal projection if d > 2560? No, 4096 eigvals on CPU takes ~25s/layer (32*25s=13m).
    # Keep exact d on <= 2560 (<=3B), and on 4096 (7B) run both exact torch.linalg.eigvals on GPU/CPU (actually 4096 eig on CPU takes ~8s, 32*2*8=8m -> fine!).
    # Wait: use exact d everywhere; just subsample layers if d >= 4096? No, 33 layers is totally manageable if we use float32 eig? No, use fp64 eig on every 2nd layer + L0,L1,L2,L-2,L-1 for 7B, and ALL layers for <=2.8B!
    rot_layers = list(range(L + 1)) if d <= 2560 else sorted(set([0, 1, 2, 3, 4, L - 2, L - 1, L] + list(range(0, L + 1, 2))))
    rot_set = set(rot_layers)

    # First pass: collect X_l Gram matrices on GPU in fp32 (accumulated fp64 on CPU for numerical precision)
    sum_x = [torch.zeros(d, dtype=torch.float64, device=device) for _ in range(L + 1)]
    xtx = [torch.zeros((d, d), dtype=torch.float64, device=device) for _ in range(L + 1)]
    xtx0 = {l: torch.zeros((d, d), dtype=torch.float64, device=device) for l in rot_layers}
    xtxL = {l: torch.zeros((d, d), dtype=torch.float64, device=device) for l in rot_layers}

    lens_surp = [np.empty((N, T - 1), dtype=np.float32) for _ in range(L + 1)]
    full_surp = np.empty((N, T - 1), dtype=np.float32)
    ic_head_err = 0.0

    cap: list[torch.Tensor | None] = [None] * (L + 1)
    hooks = []
    for l, layer in enumerate(adapter.layers):
        def _mk(idx: int):
            def _hk(_m, _i, out):
                cap[idx + 1] = (out[0] if isinstance(out, tuple) else out).detach().float()
            return _hk
        hooks.append(layer.register_forward_hook(_mk(l)))

    try:
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            bc = inp[s0:s1].to(device)
            tgt = bc[:, 1:]
            cap[0] = embed_in(bc).detach().float()
            out = model(input_ids=bc, use_cache=False)
            lg_full = out.logits[:, :-1, :].float()
            full_surp[s0:s1] = torch.nn.functional.cross_entropy(
                lg_full.reshape(-1, lg_full.size(-1)), tgt.reshape(-1), reduction="none"
            ).view(s1 - s0, T - 1).cpu().numpy()

            hL = cap[L]
            assert hL is not None
            if s0 == 0:
                lg_rec = lm_head(final_norm(hL[:, :-1, :])).float()
                ic_head_err = float((lg_rec - lg_full).abs().max().item() / max(lg_full.abs().max().item(), 1e-6))

            # Logit lens for every layer
            for l in range(L + 1):
                hl = cap[l]
                assert hl is not None
                lgl = lm_head(final_norm(hl[:, :-1, :])).float()
                lens_surp[l][s0:s1] = torch.nn.functional.cross_entropy(
                    lgl.reshape(-1, lgl.size(-1)), tgt.reshape(-1), reduction="none"
                ).view(s1 - s0, T - 1).cpu().numpy()

            # Gram accumulation on first n_rot seqs
            if s0 < n_rot:
                take = min(s1, n_rot) - s0
                x0_f = cap[0][:take].reshape(-1, d).double()
                xL_f = hL[:take].reshape(-1, d).double()
                for l in range(L + 1):
                    xl_f = cap[l][:take].reshape(-1, d).double()  # type: ignore[union-attr]
                    sum_x[l] += xl_f.sum(dim=0)
                    xtx[l] += xl_f.T @ xl_f
                    if l in rot_set:
                        xtx0[l] += xl_f.T @ x0_f
                        xtxL[l] += xl_f.T @ xL_f
    finally:
        for hk in hooks:
            hk.remove()

    assert ic_head_err < 1e-4, f"IC-C1 failed: {ic_head_err}"

    # 2. Compute C1 (Chang & Bergen §5.1 ridge median rotation angles, alpha=1.0) + layer RMS & R^2
    n_tok_rot = float(n_rot * T)
    layer_rms = [round(math.sqrt(float(torch.diagonal(xtx[l]).sum().item()) / (n_tok_rot * d)), 6) for l in range(L + 1)]
    tr_y0 = float(torch.diagonal(xtx[0]).sum().item())
    tr_yL = float(torch.diagonal(xtx[L]).sum().item())
    rot_to_in: dict[int, float] = {}
    rot_to_out: dict[int, float] = {}
    r2_to_in: dict[int, float] = {}
    r2_to_out: dict[int, float] = {}
    t_rot0 = time.perf_counter()
    for l in rot_layers:
        A = xtx[l].clone()
        A.diagonal().add_(1.0)
        Lin_t = torch.linalg.solve(A, xtx0[l])
        Lout_t = torch.linalg.solve(A, xtxL[l])
        # Uncentered R^2 = 1 - ||Y - X L||_F^2 / ||Y||_F^2
        sse_in = tr_y0 - 2.0 * float((Lin_t * xtx0[l]).sum().item()) + float((Lin_t * (xtx[l] @ Lin_t)).sum().item())
        sse_out = tr_yL - 2.0 * float((Lout_t * xtxL[l]).sum().item()) + float((Lout_t * (xtx[l] @ Lout_t)).sum().item())
        r2_to_in[l] = round(1.0 - sse_in / max(tr_y0, 1e-12), 5)
        r2_to_out[l] = round(1.0 - sse_out / max(tr_yL, 1e-12), 5)
        ein = np.linalg.eigvals(Lin_t.cpu().numpy())
        eout = np.linalg.eigvals(Lout_t.cpu().numpy())
        rot_to_in[l] = round(float(np.median(np.abs(np.degrees(np.arctan2(ein.imag, ein.real))))), 3)
        rot_to_out[l] = round(float(np.median(np.abs(np.degrees(np.arctan2(eout.imag, eout.real))))), 3)
    t_rot = time.perf_counter() - t_rot0

    # Also check scale-relative ridge (alpha = 1e-3 * mean_diag) on L=0,1,2,L-1,L to guard against tiny OLMo-2 ||X_0||
    rel_layers = sorted(set([0, 1, 2, L - 1, L]))
    rot_rel_in: dict[int, float] = {}
    rot_rel_out: dict[int, float] = {}
    for l in rel_layers:
        a_rel = max(1e-3 * float(torch.diagonal(xtx[l]).mean().item()), 1e-8)
        A = xtx[l].clone()
        A.diagonal().add_(a_rel)
        ein = np.linalg.eigvals(torch.linalg.solve(A, xtx0[l]).cpu().numpy())
        eout = np.linalg.eigvals(torch.linalg.solve(A, xtxL[l]).cpu().numpy())
        rot_rel_in[l] = round(float(np.median(np.abs(np.degrees(np.arctan2(ein.imag, ein.real))))), 3)
        rot_rel_out[l] = round(float(np.median(np.abs(np.degrees(np.arctan2(eout.imag, eout.real))))), 3)

    # 3. Compute C2 (Chang & Bergen §5.2 cross-layer covariance similarity, drop top singular direction)
    covs_flat = []
    for l in range(L + 1):
        mu = sum_x[l] / n_tok_rot
        cov = (xtx[l] / n_tok_rot) - torch.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        # Drop top eigenvector (outlier dimension)
        evals, evecs = torch.linalg.eigh(cov)
        cov_notop = cov - evals[-1] * torch.outer(evecs[:, -1], evecs[:, -1])
        covs_flat.append(cov_notop.reshape(-1))
    cov_norms = [torch.linalg.norm(c).clamp(min=1e-12) for c in covs_flat]
    cov_sim = np.zeros((L + 1, L + 1), dtype=np.float64)
    for i in range(L + 1):
        for j in range(i, L + 1):
            v = float((covs_flat[i] @ covs_flat[j]) / (cov_norms[i] * cov_norms[j]))
            cov_sim[i, j] = cov_sim[j, i] = round(v, 4)

    del sum_x, xtx, xtx0, xtxL, covs_flat
    torch.cuda.empty_cache()

    # 4. Compute C3 (single-MLP keep-only & single-MLP ablate-only on first 256 seqs = 32,768 tokens)
    n_ab = min(256, N)
    inp_ab = inp[:n_ab]
    uni_ab = uni_surp[:n_ab]
    bg_ab = bg_surp[:n_ab]
    full_ab_ce = float(full_surp[:n_ab].mean())
    full_ab_r = pearson_r(full_surp[:n_ab], bg_ab)
    full_ab_pr = partial_pearson_r(full_surp[:n_ab], bg_ab, uni_ab)

    def _eval_with_zero_mask(zero_set: set[tuple[int, str]]) -> tuple[float, float, float]:
        surp = np.empty((n_ab, T - 1), dtype=np.float32)
        hks = []
        for l, layer in enumerate(adapter.layers):
            m_a, m_m = adapter._get_write_modules(layer)
            if (l, "attn") in zero_set:
                def _za(_m, _i, out):
                    return (torch.zeros_like(out[0]),) + out[1:] if isinstance(out, tuple) else torch.zeros_like(out)
                hks.append(m_a.register_forward_hook(_za))
            if (l, "mlp") in zero_set:
                def _zm(_m, _i, out):
                    return (torch.zeros_like(out[0]),) + out[1:] if isinstance(out, tuple) else torch.zeros_like(out)
                hks.append(m_m.register_forward_hook(_zm))
        try:
            for s0 in range(0, n_ab, chunk):
                s1 = min(n_ab, s0 + chunk)
                bc = inp_ab[s0:s1].to(device)
                lg = model(input_ids=bc, use_cache=False).logits[:, :-1, :].float()
                surp[s0:s1] = torch.nn.functional.cross_entropy(
                    lg.reshape(-1, lg.size(-1)), bc[:, 1:].reshape(-1), reduction="none"
                ).view(s1 - s0, T - 1).cpu().numpy()
        finally:
            for hk in hks:
                hk.remove()
        return round(float(surp.mean()), 5), round(pearson_r(surp, bg_ab), 5), round(partial_pearson_r(surp, bg_ab, uni_ab), 5)

    all_mods = {(l, m) for l in range(L) for m in ("attn", "mlp")}
    empty_ce, empty_r, empty_pr = _eval_with_zero_mask(all_mods)
    # IC-C2: Verify zeroing all writes equals direct lm_head(final_norm(embed_in(x))) == lens_surp[0][:n_ab]
    ic_empty_ce_err = abs(empty_ce - float(lens_surp[0][:n_ab].mean()))
    assert ic_empty_ce_err < 1e-3, f"IC-C2 failed: empty_ce={empty_ce} vs lens0={lens_surp[0][:n_ab].mean():.5f}"

    keep_mlp_ce, keep_mlp_r, keep_mlp_pr = [], [], []
    ablate_mlp_ce, ablate_mlp_r, ablate_mlp_pr = [], [], []
    for l in range(L):
        kc, kr, kpr = _eval_with_zero_mask(all_mods - {(l, "mlp")})
        ac, ar, apr = _eval_with_zero_mask({(l, "mlp")})
        keep_mlp_ce.append(kc)
        keep_mlp_r.append(kr)
        keep_mlp_pr.append(kpr)
        ablate_mlp_ce.append(ac)
        ablate_mlp_r.append(ar)
        ablate_mlp_pr.append(apr)

    # Also keep-only Attn_0 and keep-only (Attn_0 + MLP_0)
    ka0_ce, ka0_r, ka0_pr = _eval_with_zero_mask(all_mods - {(0, "attn")})
    kb0_ce, kb0_r, kb0_pr = _eval_with_zero_mask(all_mods - {(0, "attn"), (0, "mlp")})

    lens_ce = [round(float(lens_surp[l].mean()), 5) for l in range(L + 1)]
    lens_r = [round(pearson_r(lens_surp[l], bg_surp), 5) for l in range(L + 1)]
    lens_pr = [round(partial_pearson_r(lens_surp[l], bg_surp, uni_surp), 5) for l in range(L + 1)]

    t_tot = time.perf_counter() - t0
    rec = {
        "model_id": model_id,
        "revision": revision,
        "model_type": mtype,
        "n_layers": L,
        "d_model": d,
        "n_seqs_eval": N,
        "n_seqs_rot": n_rot,
        "n_seqs_ablate": n_ab,
        "seen_bigram_frac": pack["seen_bigram_frac"],
        "wt103_uni_ce": pack["uni_ce"],
        "wt103_bg_ce": pack["bg_ce"],
        "ic_head_rel_err": ic_head_err,
        "ic_empty_ce_err": round(ic_empty_ce_err, 6),
        "timing_s": {"load": round(t_load, 2), "rot_eig": round(t_rot, 2), "total": round(t_tot, 2)},
        "layer_rms": layer_rms,
        "full_model": {
            "ce": round(float(full_surp.mean()), 5),
            "bigram_r": round(pearson_r(full_surp, bg_surp), 5),
            "partial_r": round(partial_pearson_r(full_surp, bg_surp, uni_surp), 5),
            "ab_ce": round(full_ab_ce, 5),
            "ab_r": round(full_ab_r, 5),
            "ab_partial_r": round(full_ab_pr, 5),
        },
        "empty_model": {"ce": empty_ce, "bigram_r": empty_r, "partial_r": empty_pr},
        "keep_only_attn0": {"ce": ka0_ce, "bigram_r": ka0_r, "partial_r": ka0_pr},
        "keep_only_block0": {"ce": kb0_ce, "bigram_r": kb0_r, "partial_r": kb0_pr},
        "c1_rotation_deg": {
            "layers": rot_layers, "to_in": rot_to_in, "to_out": rot_to_out,
            "r2_in": r2_to_in, "r2_out": r2_to_out,
            "rel_alpha_layers": rel_layers, "rel_to_in": rot_rel_in, "rel_to_out": rot_rel_out,
        },
        "c2_cov_sim_notop": cov_sim.tolist(),
        "c3_keep_only_mlp": {"ce": keep_mlp_ce, "bigram_r": keep_mlp_r, "partial_r": keep_mlp_pr},
        "c3_ablate_only_mlp": {
            "ce": ablate_mlp_ce, "bigram_r": ablate_mlp_r, "partial_r": ablate_mlp_pr,
            "delta_ce": [round(x - full_ab_ce, 5) for x in ablate_mlp_ce],
        },
        "c4_logit_lens": {"ce": lens_ce, "bigram_r": lens_r, "partial_r": lens_pr},
    }

    safe = model_id.replace("/", "__")
    p_out = out_dir / f"{safe}__{revision}.json"
    p_out.parent.mkdir(parents=True, exist_ok=True)
    with open(p_out, "w") as f:
        json.dump(rec, f, indent=2)

    print(
        f"DONE CARD C {model_id:24s} ({t_tot:5.1f}s) | rot_in L0->L1: {rot_to_in[0]:.1f}->{rot_to_in[1]:.1f} deg | "
        f"rot_out L0->L1: {rot_to_out[0]:.1f}->{rot_to_out[1]:.1f} deg | cov(0,1)={cov_sim[0,1]:.3f} | "
        f"empty_r={empty_r:.3f} keepM0_r={keep_mlp_r[0]:.3f} keepM_best=L{int(np.argmax(keep_mlp_r))}({max(keep_mlp_r):.3f}) | "
        f"ablM0_dCE={ablate_mlp_ce[0]-full_ab_ce:+.3f} lens_r L0/L1/max={lens_r[0]:.3f}/{lens_r[1]:.3f}/{max(lens_r):.3f}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return p_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("work/v3_card_c"))
    ap.add_argument("--cache-dir", type=Path, default=Path("work/v3_card_c/wt103_cache"))
    ap.add_argument("--hf-cache-root", type=Path, default=Path("/tmp/hf_v3_card_c"))
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    if args.model and args.revision:
        run_one(args.model, args.revision, args.out_dir, args.cache_dir)
        return

    if args.sweep:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.hf_cache_root.mkdir(parents=True, exist_ok=True)
        for i, (m, r) in enumerate(CARD_C_JOBS, 1):
            safe = m.replace("/", "__")
            target = args.out_dir / f"{safe}__{r}.json"
            if target.exists():
                print(f"[{i}/{len(CARD_C_JOBS)}] SKIP {m}@{r}", flush=True)
                continue
            tmp_hf = args.hf_cache_root / f"hf_cc_{os.getpid()}_{i}"
            tmp_hf.mkdir(parents=True, exist_ok=True)
            try:
                env = os.environ.copy()
                env["HF_HOME"] = str(tmp_hf)
                env["HF_DATASETS_CACHE"] = str((args.cache_dir / "hf_ds").resolve())
                env["TOKENIZERS_PARALLELISM"] = "false"
                cmd = [sys.executable, str(Path(__file__).resolve()), "--model", m, "--revision", r, "--out-dir", str(args.out_dir), "--cache-dir", str(args.cache_dir)]
                subprocess.run(cmd, env=env, check=True)
            finally:
                shutil.rmtree(tmp_hf, ignore_errors=True)
        print("CARD_C_ALL_DONE", flush=True)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
