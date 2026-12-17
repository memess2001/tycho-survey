#!/usr/bin/env python3
"""Tycho Survey v3 — Card A: Attention-Head Role Lock-In & Hand-Off Scanner (GPU fp32).

Tests the hypothesis (`notes/v3_hypothesis_first_plan_2026-12-17.md` §2, Card A):
  "Which Layer-0 heads become positional heads locks in early during training and does not swap thereafter."

For EVERY checkpoint in the 314-checkpoint Sensor #1 grid (15 models: Pythia 70M/160M/410M x 4 seeds
[incl. 410M-seed3 reset positive control], Pythia-1B, OLMo-1B, OLMo-2-1B), extracts across ALL L layers
and ALL H heads on the frozen Sensor #1 batches (`D_core_bos`, `D_alt_bos`, `D_rand_bos`, 32 x 128):
  1. Primary role vector `p_lag[L, H, 34]` (exact probability simplex over query positions i in [32, T-1]):
       - bin 0:     exact <BOS> attention (j = 0)
       - bins 1..32: exact relative offsets Delta = 0..31 (j = i - Delta >= 1, disjoint from <BOS>)
       - bin 33:    non-BOS tail Delta >= 32 (1 <= j <= i - 32)
  2. Position-agnostic null control #1 `p_cat[L, H, 8]` (exact probability simplex over 8 structural
     key-token buckets on `D_core_bos` and `D_alt_bos`: BOS, whitespace/newline, punctuation, digit,
     capitalized word, closed-class lowercase function word, other lowercase space-word, subword/other).
  3. Position-agnostic null control #2 — per-head scalars `[L, H]`:
       - `ent_norm`:        mean H(A[i, :i+1]) / log(i+1)
       - `ent_nonbos_norm`: mean H(A_nonbos[i, 1:i+1]) / log(i)
       - `content_mad`:     mean |A[b,h,i,i-Delta] - p_lag[l,h,1+Delta]| over Delta=0..31
       - `copy_self`:       mean attention on exact prior occurrences x[j] == x[i] (1 <= j < i)
       - `ind_score`:       mean attention on j+1 where x[j] == x[i] (1 <= j <= i-2)
       - `out_write_rms`:   exact per-head o_proj/dense output RMS norm sqrt(mean ||z_h W_O_h^T||^2)
  4. Batch-independent weight-space per-head norms `[L, H]`:
       - `w_q_fro`, `w_k_fro`, `w_v_fro`, `w_o_fro`, `w_qk_fro` (||Wq^T Wk||_F), `w_ov_fro` (||Wo Wv||_F)
  5. Aggregate behavioral mean cross-entropy loss `loss_ce` on `D_core_bos` and `D_alt_bos`.

Automatic integrity checks (fail-fast):
  - `IC-A0`: frozen input SHA-256 hashes match `handle_probe_inputs.compute_all_input_hashes()`
  - `IC-A1`: eager attention rows sum to 1.0 (< 1e-5) and strictly causal (< 1e-6 above diagonal)
  - `IC-A2`: `p_lag` and `p_cat` simplices sum to 1.0 (< 1e-6) for every (l, h)
  - `IC-A3`: `sum_h z_h W_O_h^T + b_o == o_proj(z)` closure (< 1e-4 rel err) across all layers
  - HF stale-weight guard (from `f38b78c`): prefers sharded safetensors when a stale single-file copy coexists.

Usage:
  .venv_gpu/bin/python scripts/v3/scan_card_a_head_lockin.py --smoke-test
  .venv_gpu/bin/python scripts/v3/scan_card_a_head_lockin.py --sweep --workers 4 --out-dir work/v3_card_a
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import handle_probe_inputs as hpi  # noqa: E402
import scan_handle_probe as shp  # noqa: E402

SPEC_VERSION = "v3_card_a_head_lockin_v0.1"
Q_START = 32  # queries i in [32, T-1] so Delta=0..31 are strictly disjoint from BOS (j=0)
MAX_LAG = 31  # 32 offsets: 0..31 -> total 34 bins [BOS, d0..d31, tail>=32]

FUNC_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while", "as", "than", "that",
    "this", "these", "those", "of", "in", "on", "at", "to", "for", "with", "by", "from", "up", "down",
    "out", "off", "over", "under", "into", "onto", "about", "after", "before", "between", "through",
    "during", "without", "within", "along", "across", "against", "among", "around", "is", "am", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must", "not", "no", "nor", "so", "too", "very",
    "i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his", "she", "her", "hers", "it",
    "its", "we", "us", "our", "ours", "they", "them", "their", "theirs", "who", "whom", "whose",
    "which", "what", "where", "why", "how", "there", "here", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "only", "own", "same", "also", "just", "because", "until",
})


def classify_token_buckets(input_ids: torch.Tensor, tokenizer: Any) -> torch.Tensor:
    """Classify each token in input_ids (B, T) into 8 mutually exclusive structural buckets.
      0: BOS (position j == 0)
      1: whitespace/newline-only
      2: punctuation-only (no alnum)
      3: contains digit
      4: leading-space capitalized word
      5: leading-space lowercase closed-class function word
      6: leading-space lowercase other word
      7: subword continuation / other (no leading space)
    """
    B, T = input_ids.shape
    uniq = set(int(x) for x in input_ids.reshape(-1).tolist())
    id_to_b: dict[int, int] = {}
    for tid in uniq:
        s = tokenizer.decode([tid], skip_special_tokens=False)
        st = s.strip()
        if st == "":
            id_to_b[tid] = 1
        elif not any(ch.isalnum() for ch in st):
            id_to_b[tid] = 2
        elif any(ch.isdigit() for ch in st):
            id_to_b[tid] = 3
        elif s.startswith((" ", "\u2581")) and st[0].isupper():
            id_to_b[tid] = 4
        elif s.startswith((" ", "\u2581")) and st.lower() in FUNC_WORDS:
            id_to_b[tid] = 5
        elif s.startswith((" ", "\u2581")) and st.islower():
            id_to_b[tid] = 6
        else:
            id_to_b[tid] = 7
    out = torch.empty((B, T), dtype=torch.long)
    arr = input_ids.tolist()
    for b in range(B):
        out[b, 0] = 0
        for j in range(1, T):
            out[b, j] = id_to_b[arr[b][j]]
    return out


def compute_weight_norms(model: nn.Module) -> dict[str, list[list[float]]]:
    """Compute exact per-head weight Frobenius norms [L, H] via trace trick (no [d, d] allocation)."""
    mtype = str(model.config.model_type)
    H = int(model.config.num_attention_heads)
    H_kv = int(getattr(model.config, "num_key_value_heads", H) or H)
    d = int(model.config.hidden_size)
    layers = list(model.gpt_neox.layers) if mtype == "gpt_neox" else list(model.model.layers)

    keys = ("w_q_fro", "w_k_fro", "w_v_fro", "w_o_fro", "w_qk_fro", "w_ov_fro")
    res: dict[str, list[list[float]]] = {k: [] for k in keys}

    with torch.no_grad():
        for layer in layers:
            if mtype == "gpt_neox":
                dh = d // H
                W = layer.attention.query_key_value.weight.detach().float().view(H, 3, dh, d)
                Wq, Wk, Wv = W[:, 0], W[:, 1], W[:, 2]  # (H, dh, d)
                Wo = layer.attention.dense.weight.detach().float().view(d, H, dh).permute(1, 0, 2)  # (H, d, dh)
            else:
                sa = layer.self_attn
                dh = int(getattr(sa, "head_dim", d // H))
                Wq = sa.q_proj.weight.detach().float().view(H, dh, d)
                Wk = sa.k_proj.weight.detach().float().view(H_kv, dh, d)
                Wv = sa.v_proj.weight.detach().float().view(H_kv, dh, d)
                if H_kv != H:
                    rep = H // H_kv
                    Wk = Wk.repeat_interleave(rep, dim=0)
                    Wv = Wv.repeat_interleave(rep, dim=0)
                Wo = sa.o_proj.weight.detach().float().view(d, H, dh).permute(1, 0, 2)

            nq = torch.linalg.norm(Wq, dim=(-2, -1)).cpu().numpy()
            nk = torch.linalg.norm(Wk, dim=(-2, -1)).cpu().numpy()
            nv = torch.linalg.norm(Wv, dim=(-2, -1)).cpu().numpy()
            no = torch.linalg.norm(Wo, dim=(-2, -1)).cpu().numpy()

            # ||Wq^T Wk||_F = sqrt(sum((Wq @ Wq^T) * (Wk @ Wk^T)))
            gq = torch.bmm(Wq, Wq.transpose(-1, -2))
            gk = torch.bmm(Wk, Wk.transpose(-1, -2))
            nqk = torch.sqrt(torch.clamp((gq * gk).sum(dim=(-2, -1)), min=0.0)).cpu().numpy()

            # ||Wo Wv||_F = sqrt(sum((Wo^T @ Wo) * (Wv @ Wv^T)))
            go = torch.bmm(Wo.transpose(-1, -2), Wo)
            gv = torch.bmm(Wv, Wv.transpose(-1, -2))
            nov = torch.sqrt(torch.clamp((go * gv).sum(dim=(-2, -1)), min=0.0)).cpu().numpy()

            for k, arr in zip(keys, (nq, nk, nv, no, nqk, nov)):
                res[k].append([round(float(x), 5) for x in arr])
    return res


def round_nested(arr: np.ndarray, nd: int = 6) -> list:
    return np.round(arr.astype(np.float64), nd).tolist()


@torch.no_grad()
def eval_batch_all_layers(
    model: nn.Module,
    input_ids_cpu: torch.Tensor,
    buckets_cpu: torch.Tensor | None,
    device: torch.device,
    verify_out_closure: bool = False,
) -> dict[str, Any]:
    """Run one batched eager forward pass and compute all per-head metrics across all L layers."""
    mtype = str(model.config.model_type)
    H = int(model.config.num_attention_heads)
    d = int(model.config.hidden_size)
    layers = list(model.gpt_neox.layers) if mtype == "gpt_neox" else list(model.model.layers)
    L = len(layers)
    B, T = input_ids_cpu.shape
    Q = T - Q_START

    inp = input_ids_cpu.to(device)

    # Capture o_proj / dense inputs to compute exact per-head output write RMS norm (and IC-A3)
    out_rms = np.zeros((L, H), dtype=np.float64)
    ic_a3_max_rel = 0.0
    hooks = []

    for l, layer in enumerate(layers):
        oproj = layer.attention.dense if mtype == "gpt_neox" else layer.self_attn.o_proj
        dh = oproj.weight.shape[1] // H

        def make_hk(idx: int, mod: nn.Module, d_head: int):
            def _hk(_m, args, out):
                z = args[0].detach().float()  # (B, T, H*dh)
                zh = z.view(B, T, H, d_head)
                Wo = mod.weight.detach().float().view(d, H, d_head)  # (d, H, dh)
                # Gram G[h, c1, c2] = sum_d Wo[d, h, c1] Wo[d, h, c2] -> exact ||z_h W_O_h^T||^2
                G = torch.einsum("dha,dhb->hab", Wo, Wo)  # (H, dh, dh)
                zq = zh[:, Q_START:, :, :]  # (B, Q, H, dh)
                zG = torch.einsum("nqha,hab->nqhb", zq, G)
                sq = (zG * zq).sum(dim=-1).clamp(min=0.0)  # (B, Q, H)
                rms = torch.sqrt(sq.mean(dim=(0, 1))).cpu().numpy()
                out_rms[idx] = rms

                if verify_out_closure:
                    nonlocal ic_a3_max_rel
                    # Check exact sum_h z_h W_O_h^T + b == out on first 2 seqs
                    recon = torch.einsum("btha,dha->btd", zh[:2], Wo)
                    if mod.bias is not None:
                        recon = recon + mod.bias.detach().float()
                    ref = (out[0] if isinstance(out, tuple) else out)[:2].detach().float()
                    rel = float((recon - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6))
                    if rel > ic_a3_max_rel:
                        ic_a3_max_rel = rel
            return _hk

        hooks.append(oproj.register_forward_hook(make_hk(l, oproj, dh)))

    try:
        out = model(input_ids=inp, output_attentions=True, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()

    # Cross-entropy loss over positions i in [0, T-2] predicting i+1
    logits = out.logits[:, :-1, :].float()
    targets = inp[:, 1:]
    loss_ce = float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())

    attns = out.attentions
    assert attns is not None and len(attns) == L, f"Expected {L} attention tensors, got {None if attns is None else len(attns)}"

    # Precompute index grids on GPU for i in [Q_START, T-1]
    q_idx = torch.arange(Q_START, T, device=device)  # (Q,)
    k_idx = torch.arange(0, T, device=device)        # (T,)
    upper_mask = k_idx[None, :] > torch.arange(T, device=device)[:, None]  # (T, T) strictly above diag
    causal_q = k_idx[None, :] <= q_idx[:, None]      # (Q, T)
    nonbos_q = causal_q & (k_idx[None, :] >= 1)      # (Q, T)
    tail_mask = (k_idx[None, :] >= 1) & (k_idx[None, :] <= (q_idx[:, None] - (MAX_LAG + 1)))  # (Q, T)

    # Offset gather indices for Delta = 0..MAX_LAG: shape (Q, 32)
    lags = torch.arange(0, MAX_LAG + 1, device=device)
    lag_k = q_idx[:, None] - lags[None, :]  # (Q, 32), all >= 1

    # Exact log denominators for normalized entropy
    log_ip1 = torch.log((q_idx + 1).float())[:, None]  # (Q, 1)
    log_i = torch.log(q_idx.float())[:, None]          # (Q, 1)

    # Match masks for copy_self (x[j]==x[i], 1<=j<i) and induction (x[j-1]==x[i], 2<=j<i)
    ids_q = inp[:, Q_START:]  # (B, Q)
    eq_full = (ids_q[:, :, None] == inp[:, None, :])  # (B, Q, T)
    copy_mask = eq_full & (k_idx[None, None, :] >= 1) & (k_idx[None, None, :] < q_idx[None, :, None])
    has_copy = copy_mask.any(dim=-1)  # (B, Q)
    n_copy_q = int(has_copy.sum().item())

    # Induction: attend to key j (2 <= j < i) where x[j-1] == x[i] (so j follows a prior match of x[i])
    ind_mask = torch.zeros((B, Q, T), dtype=torch.bool, device=device)
    ind_mask[:, :, 2:] = (ids_q[:, :, None] == inp[:, None, 1:-1])
    ind_mask = ind_mask & (k_idx[None, None, :] < q_idx[None, :, None])
    has_ind = ind_mask.any(dim=-1)  # (B, Q)
    n_ind_q = int(has_ind.sum().item())

    # Bucket masks if provided: (B, T, 8) float
    buck_oh = None
    if buckets_cpu is not None:
        buck_oh = torch.nn.functional.one_hot(buckets_cpu.to(device), num_classes=8).float()  # (B, T, 8)

    p_lag_all = np.zeros((L, H, MAX_LAG + 3), dtype=np.float64)
    p_cat_all = np.zeros((L, H, 8), dtype=np.float64) if buck_oh is not None else None
    ent_norm_all = np.zeros((L, H), dtype=np.float64)
    ent_nb_all = np.zeros((L, H), dtype=np.float64)
    cmad_all = np.zeros((L, H), dtype=np.float64)
    copy_all = np.zeros((L, H), dtype=np.float64)
    ind_all = np.zeros((L, H), dtype=np.float64)

    ic_a1_row_err = 0.0
    ic_a1_causal_err = 0.0
    ic_a2_lag_err = 0.0
    ic_a2_cat_err = 0.0

    for l in range(L):
        A = attns[l].detach().float()  # (B, H, T, T)
        r_err = float((A.sum(dim=-1) - 1.0).abs().max().item())
        c_err = float(A[:, :, upper_mask].abs().max().item())
        ic_a1_row_err = max(ic_a1_row_err, r_err)
        ic_a1_causal_err = max(ic_a1_causal_err, c_err)

        Aq = A[:, :, Q_START:, :]  # (B, H, Q, T)

        # 34-bin lag simplex
        bos_m = Aq[:, :, :, 0].mean(dim=(0, 2))  # (H,)
        # Gather lags: (B, H, Q, 32)
        lag_vals = Aq.gather(dim=-1, index=lag_k[None, None, :, :].expand(B, H, Q, MAX_LAG + 1))
        lag_m = lag_vals.mean(dim=(0, 2))  # (H, 32)
        tail_m = (Aq * tail_mask[None, None, :, :].float()).sum(dim=-1).mean(dim=(0, 2))  # (H,)

        plag = torch.cat([bos_m[:, None], lag_m, tail_m[:, None]], dim=-1)  # (H, 34)
        ic_a2_lag_err = max(ic_a2_lag_err, float((plag.sum(dim=-1) - 1.0).abs().max().item()))
        p_lag_all[l] = plag.cpu().numpy()

        # Content MAD around lag mean over Delta=0..31
        cmad = (lag_vals - lag_m[None, :, None, :]).abs().mean(dim=(0, 2, 3))
        cmad_all[l] = cmad.cpu().numpy()

        # Normalized entropy (all causal keys)
        Ac = Aq.clamp(min=1e-12)
        ent = -(Aq * torch.log(Ac)).sum(dim=-1)  # (B, H, Q)
        ent_n = (ent / log_ip1.transpose(0, 1)[None, :, :]).mean(dim=(0, 2))
        ent_norm_all[l] = ent_n.cpu().numpy()

        # Non-BOS normalized entropy
        nb_sum = Aq[:, :, :, 1:].sum(dim=-1, keepdim=True).clamp(min=1e-12)
        Anb = Aq[:, :, :, 1:] / nb_sum
        ent_nb = -(Anb * torch.log(Anb.clamp(min=1e-12))).sum(dim=-1)
        ent_nb_n = (ent_nb / log_i.transpose(0, 1)[None, :, :]).mean(dim=(0, 2))
        ent_nb_all[l] = ent_nb_n.cpu().numpy()

        # Copy-self & induction scores (mean over queries that contain at least one prior match)
        if n_copy_q > 0:
            cs = (Aq * copy_mask[:, None, :, :].float()).sum(dim=-1)  # (B, H, Q)
            copy_all[l] = ((cs * has_copy[:, None, :].float()).sum(dim=(0, 2)) / n_copy_q).cpu().numpy()
        if n_ind_q > 0:
            is_ = (Aq * ind_mask[:, None, :, :].float()).sum(dim=-1)
            ind_all[l] = ((is_ * has_ind[:, None, :].float()).sum(dim=(0, 2)) / n_ind_q).cpu().numpy()

        # 8-bin structural token-category simplex
        if buck_oh is not None and p_cat_all is not None:
            # einsum b h q t, b t c -> h c
            pcat = torch.einsum("bhqt,btc->hc", Aq, buck_oh) / (B * Q)
            ic_a2_cat_err = max(ic_a2_cat_err, float((pcat.sum(dim=-1) - 1.0).abs().max().item()))
            p_cat_all[l] = pcat.cpu().numpy()

    return {
        "loss_ce": round(loss_ce, 6),
        "n_copy_queries": n_copy_q,
        "n_ind_queries": n_ind_q,
        "p_lag": round_nested(p_lag_all, 6),
        "p_cat": round_nested(p_cat_all, 6) if p_cat_all is not None else None,
        "scalars": {
            "ent_norm": round_nested(ent_norm_all, 5),
            "ent_nonbos_norm": round_nested(ent_nb_all, 5),
            "content_mad": round_nested(cmad_all, 6),
            "copy_self": round_nested(copy_all, 6),
            "ind_score": round_nested(ind_all, 6),
            "out_write_rms": round_nested(out_rms, 5),
        },
        "ic": {
            "row_sum_err": ic_a1_row_err,
            "causal_err": ic_a1_causal_err,
            "lag_simplex_err": ic_a2_lag_err,
            "cat_simplex_err": ic_a2_cat_err,
            "out_closure_rel_err": ic_a3_max_rel,
        },
    }


def out_json_path(out_dir: Path, model_id: str, revision: str) -> Path:
    safe = model_id.replace("/", "__")
    return out_dir / "checkpoints" / safe / f"{safe}__{revision}.json"


def run_single_checkpoint(model_id: str, revision: str, out_dir: Path) -> Path:
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hashes = shp.verify_input_hashes()

    # Load tokenizer from main (identical across revisions, avoids duplicate fetches)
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

    kwargs: dict[str, Any] = {
        "dtype": torch.float32,
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
    }
    if load_rev is not None:
        kwargs["revision"] = load_rev
    model = AutoModelForCausalLM.from_pretrained(load_source, **kwargs)
    model.to(device)
    model.eval()
    t_load = time.perf_counter() - t0

    mtype = str(model.config.model_type)
    L = int(model.config.num_hidden_layers)
    H = int(model.config.num_attention_heads)
    d = int(model.config.hidden_size)
    sep_id, _, _ = hpi.D_RAND_VOCAB_RANGES[mtype]
    T = hpi.SEQ_LEN

    core_ids = shp.tokenize_passages(tok, hpi.CORE_PASSAGES, sep_id, T)
    alt_ids = shp.tokenize_passages(tok, hpi.ALT_PASSAGES, sep_id, T)
    rand_ids = torch.tensor(hpi.generate_d_rand_bos(mtype, hpi.D_RAND_N_SEQS, T), dtype=torch.long)

    core_buck = classify_token_buckets(core_ids, tok)
    alt_buck = classify_token_buckets(alt_ids, tok)

    w_norms = compute_weight_norms(model)
    res_core = eval_batch_all_layers(model, core_ids, core_buck, device, verify_out_closure=True)
    res_alt = eval_batch_all_layers(model, alt_ids, alt_buck, device, verify_out_closure=False)
    res_rand = eval_batch_all_layers(model, rand_ids, None, device, verify_out_closure=False)

    # Aggregate IC assertions
    max_row = max(r["ic"]["row_sum_err"] for r in (res_core, res_alt, res_rand))
    max_causal = max(r["ic"]["causal_err"] for r in (res_core, res_alt, res_rand))
    max_lag = max(r["ic"]["lag_simplex_err"] for r in (res_core, res_alt, res_rand))
    max_cat = max(r["ic"]["cat_simplex_err"] for r in (res_core, res_alt))
    max_out = res_core["ic"]["out_closure_rel_err"]

    ic_pass = (max_row < 1e-5) and (max_causal < 1e-6) and (max_lag < 1e-6) and (max_cat < 1e-6) and (max_out < 1e-4)
    if not ic_pass:
        raise RuntimeError(
            f"IC FAILED on {model_id}@{revision}: row={max_row:.2e} causal={max_causal:.2e} "
            f"lag={max_lag:.2e} cat={max_cat:.2e} out={max_out:.2e}"
        )

    for r in (res_core, res_alt, res_rand):
        r.pop("ic")

    t_tot = time.perf_counter() - t0
    rec = {
        "spec_version": SPEC_VERSION,
        "model_id": model_id,
        "revision": revision,
        "model_type": mtype,
        "n_layers": L,
        "n_heads": H,
        "d_model": d,
        "q_start": Q_START,
        "max_lag": MAX_LAG,
        "input_hashes": hashes,
        "timing_s": {"load": round(t_load, 2), "total": round(t_tot, 2)},
        "ic": {
            "row_sum_err": max_row,
            "causal_err": max_causal,
            "lag_simplex_err": max_lag,
            "cat_simplex_err": max_cat,
            "out_closure_rel_err": max_out,
            "all_pass": True,
        },
        "weight_norms": w_norms,
        "batches": {
            "D_core_bos": res_core,
            "D_alt_bos": res_alt,
            "D_rand_bos": res_rand,
        },
    }

    p_out = out_json_path(out_dir, model_id, revision)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = p_out.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f, separators=(",", ":"))
    os.replace(tmp, p_out)

    print(
        f"DONE {model_id:30s}@{revision:30s} | {t_tot:5.1f}s | loss={res_core['loss_ce']:.3f} "
        f"| L0_bos={np.mean([x[0] for x in res_core['p_lag'][0]]):.3f} "
        f"| ic_out={max_out:.1e} | sz={p_out.stat().st_size//1024}KB",
        flush=True,
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return p_out


def load_314_jobs() -> list[tuple[str, str]]:
    csv_p = REPO_ROOT / "docs" / "results" / "v3_stage1_handle" / "handle_probe_results_314.csv"
    jobs = []
    with open(csv_p) as f:
        for r in csv.DictReader(f):
            jobs.append((r["model_id"], r["revision"]))
    return jobs


def run_worker_isolated(idx: int, total: int, model_id: str, revision: str, out_dir: Path, cache_root: Path) -> tuple[bool, str]:
    target = out_json_path(out_dir, model_id, revision)
    if target.exists():
        return True, f"[{idx}/{total}] SKIP {model_id}@{revision}"

    last_err = ""
    for attempt in range(1, 4):
        tmp_hf = cache_root / f"hf_ca_{os.getpid()}_{idx}_{int(time.time()*1000)}"
        tmp_hf.mkdir(parents=True, exist_ok=True)
        try:
            env = os.environ.copy()
            env["HF_HOME"] = str(tmp_hf)
            env["TOKENIZERS_PARALLELISM"] = "false"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--model", model_id,
                "--revision", revision,
                "--out-dir", str(out_dir),
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
            if res.returncode == 0 and target.exists():
                done_line = [ln for ln in res.stdout.strip().splitlines() if ln.startswith("DONE ")]
                msg = done_line[-1] if done_line else f"DONE {model_id}@{revision}"
                return True, f"[{idx}/{total}] {msg}"
            last_err = (res.stderr or res.stdout or f"rc={res.returncode}")[-800:]
        except Exception as e:
            last_err = repr(e)
        finally:
            shutil.rmtree(tmp_hf, ignore_errors=True)
        if attempt < 3:
            time.sleep(8 * attempt)
    return False, f"[{idx}/{total}] FAILED {model_id}@{revision}: {last_err}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="work/v3_card_a")
    ap.add_argument("--cache-root", type=str, default="/tmp/hf_v3_card_a")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache_root = Path(args.cache_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    if args.model and args.revision:
        run_single_checkpoint(args.model, args.revision, out_dir)
        return

    if args.smoke_test:
        jobs = [
            ("EleutherAI/pythia-1b", "step143000"),
            ("allenai/OLMo-1B-0724-hf", "step1454000-tokens3048B"),
            ("allenai/OLMo-2-0425-1B", "stage1-step1907359-tokens4001B"),
        ]
        n_w = 1
    elif args.sweep:
        jobs = load_314_jobs()
        n_w = args.workers
    else:
        ap.print_help()
        return

    print(f"Starting Card A sweep: {len(jobs)} checkpoints, workers={n_w}", flush=True)
    t_start = time.perf_counter()
    ok_cnt = 0
    failed = []
    if n_w == 1:
        for i, (m, r) in enumerate(jobs, 1):
            ok, msg = run_worker_isolated(i, len(jobs), m, r, out_dir, cache_root)
            print(msg, flush=True)
            if ok:
                ok_cnt += 1
            else:
                failed.append(msg)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as ex:
            futs = {
                ex.submit(run_worker_isolated, i, len(jobs), m, r, out_dir, cache_root): (m, r)
                for i, (m, r) in enumerate(jobs, 1)
            }
            for fut in concurrent.futures.as_completed(futs):
                ok, msg = fut.result()
                print(msg, flush=True)
                if ok:
                    ok_cnt += 1
                else:
                    failed.append(msg)

    dt = time.perf_counter() - t_start
    print(f"CARD A COMPLETE: {ok_cnt}/{len(jobs)} ok, failed={len(failed)}, elapsed={dt:.1f}s", flush=True)
    if failed:
        for fmsg in failed[:20]:
            print("  ERR:", fmsg, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
