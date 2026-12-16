#!/usr/bin/env python3
"""Tycho Survey v3 — Candidate W1 Narrowed Dissection (Option A, per 84be531 §3).

Runs on GPU (`s7`, RTX PRO 6000 96 GB, pure fp32) to test the two decisive questions for W1
(late-mid ~62-73% depth MLP token-identity `s_tok` resurgence):

  1. 3-Readout Projection Test (what is the peak-layer MLP `alpha_v` component writing?):
     Evaluated at EVERY layer l = 0..L-1 (giving L0_mlp as built-in bigram positive control
     and mid-layer trough as negative control) via `lm_head(final_norm(alpha_v))` (primary),
     differential `lm_head(final_norm(h_mean + alpha_v)) - lm_head(final_norm(h_mean))`,
     and linear `lm_head(alpha_v)`:
       - Readout 1 (Bigram Prediction): median Spearman(projected logits, log(C(x->y)+1))
         over the top 1,000 corpus tokens >= 0.30 (using empirical WikiText-103 bigrams,
         plus PMI Spearman secondary check).
       - Readout 2 (Self-Suppression): median vocabulary percentile rank of projected logit
         on token x itself <= 0.01 (lowest 1% of vocab). Also checked on `rand_pure`.
       - Readout 3 (Input-Embedding Re-Injection): cosine of `alpha_v` with centered input
         embedding `E[x] - E_mean` vs random-token baseline, z-score, and retrieval rank.
         Also checked on `rand_pure`.
     Plus exact top-5 promoted and top-5 suppressed token strings at L0 and L_peak2.

  2. Scale Test (does the ~2/3-depth MLP s_tok peak hold at 1.4B, 2.8B, 6.9B, and OLMo-2-7B?):
     Runs the exact same balanced 4-way write decomposition (`core_pref`, `alt_pref`,
     `rand_pref`, `rand_pure`, `raw / trimmed / zdim` + IC-W1..W4) AND 3-readout projection on:
       - 3 x 1B final anchors (Pythia-1B, OLMo-1B, OLMo-2-1B)
       - Pythia-1.4B (L=24): step4000, step16000, step64000, step143000
       - Pythia-2.8B (L=32): step4000, step16000, step64000, step143000
       - Pythia-6.9B (L=32): step4000, step16000, step64000, step143000
       - OLMo-2-1124-7B (L=32): 42B, 298B, 999B, 3896B (final)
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
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import handle_probe_inputs as hpi  # noqa: E402
import scan_write_decomp as swd  # noqa: E402
import write_decomp_inputs as wdi  # noqa: E402


SPEC_VERSION = "v3_w1_dissection_v0.1"

# Exact 19-checkpoint dissection grid (3 x 1B anchors + 4 scale models x 4 checkpoints)
DISSECTION_JOBS: list[tuple[str, str]] = [
    # 3 flagship 1B final anchors (for exact 3-readout projection + L0 positive control)
    ("EleutherAI/pythia-1b", "step143000"),
    ("allenai/OLMo-1B-0724-hf", "step1454000-tokens3048B"),
    ("allenai/OLMo-2-0425-1B", "stage1-step1907359-tokens4001B"),
    # Scale model 1: Pythia-1.4B (L=24)
    ("EleutherAI/pythia-1.4b", "step4000"),
    ("EleutherAI/pythia-1.4b", "step16000"),
    ("EleutherAI/pythia-1.4b", "step64000"),
    ("EleutherAI/pythia-1.4b", "step143000"),
    # Scale model 2: Pythia-2.8B (L=32) — note HF step64000 is an exact duplicate of step143000; use step72000
    ("EleutherAI/pythia-2.8b", "step4000"),
    ("EleutherAI/pythia-2.8b", "step16000"),
    ("EleutherAI/pythia-2.8b", "step72000"),
    ("EleutherAI/pythia-2.8b", "step143000"),
    # Scale model 3: Pythia-6.9B (L=32)
    ("EleutherAI/pythia-6.9b", "step4000"),
    ("EleutherAI/pythia-6.9b", "step16000"),
    ("EleutherAI/pythia-6.9b", "step64000"),
    ("EleutherAI/pythia-6.9b", "step143000"),
    # Scale model 4: OLMo-2-1124-7B (L=32)
    ("allenai/OLMo-2-1124-7B", "stage1-step10000-tokens42B"),
    ("allenai/OLMo-2-1124-7B", "stage1-step71000-tokens298B"),
    ("allenai/OLMo-2-1124-7B", "stage1-step238000-tokens999B"),
    ("allenai/OLMo-2-1124-7B", "stage1-step928646-tokens3896B"),
]

SAMPLE_INSPECT_WORDS = [" the", " water", " system", " year"]


# ---------------------------------------------------------------------------
# Reference Corpus Bigram Table (WikiText-103, cached per model_type)
# ---------------------------------------------------------------------------

def build_or_load_bigram_table(
    tokenizer: Any,
    model_type: str,
    target_ids: list[int],
    bigram_cache_dir: Path,
    max_tokens: int = 5_000_000,
) -> dict[str, Any]:
    """Build empirical next-token bigram counts C(x -> y) over top 1,000 corpus tokens."""
    bigram_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = bigram_cache_dir / f"bigram_wt103_{model_type}_5m.json"
    if cache_file.exists():
        data = json.load(open(cache_file))
        if data.get("target_ids") == target_ids:
            return data

    # Fetch WikiText-103 raw text via HF hub parquet/datasets (fast, ~100MB total, take first ~5M tok)
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    target_set = set(target_ids)

    unigram = Counter()
    bigrams: dict[int, Counter] = {tid: Counter() for tid in target_ids}
    total_toks = 0
    buf: list[str] = []

    def process_buf(lines: list[str]) -> None:
        nonlocal total_toks
        text = "\n".join(lines)
        ids = tokenizer.encode(text, add_special_tokens=False)
        total_toks += len(ids)
        unigram.update(ids)
        for i in range(len(ids) - 1):
            a = ids[i]
            if a in target_set:
                bigrams[a][ids[i + 1]] += 1

    for row in ds:
        txt = row.get("text", "")
        if not txt or not txt.strip():
            continue
        buf.append(txt)
        if len(buf) >= 256:
            process_buf(buf)
            buf = []
            if total_toks >= max_tokens:
                break
    if buf and total_toks < max_tokens:
        process_buf(buf)

    # Top 1,000 non-special tokens in corpus
    top1000 = [tid for tid, _cnt in unigram.most_common(1200) if tid not in special][:1000]
    assert len(top1000) == 1000

    # Build log_freq[v, j] = log(C(target[v] -> top1000[j]) + 1) and PMI matrix
    V = len(target_ids)
    unigram_probs = np.array([unigram[y] / max(total_toks, 1) for y in top1000], dtype=np.float64)
    log_freq = np.zeros((V, 1000), dtype=np.float64)
    pmi = np.zeros((V, 1000), dtype=np.float64)
    target_counts = []
    for v, tid in enumerate(target_ids):
        cx = max(unigram[tid], 1)
        target_counts.append(int(unigram[tid]))
        bc = bigrams[tid]
        for j, y in enumerate(top1000):
            cxy = bc.get(y, 0)
            log_freq[v, j] = math.log(cxy + 1.0)
            # Smoothed PMI: log( (cxy + 0.5) / (cx * P(y) + 0.5) )
            pmi[v, j] = math.log((cxy + 0.5) / (cx * unigram_probs[j] + 0.5))

    payload = {
        "corpus": "Salesforce/wikitext:wikitext-103-raw-v1:train",
        "model_type": model_type,
        "total_tokens": int(total_toks),
        "target_ids": list(target_ids),
        "target_counts": target_counts,
        "top1000_ids": [int(x) for x in top1000],
        "log_freq": log_freq.tolist(),
        "pmi": pmi.tolist(),
    }
    with open(cache_file, "w") as f:
        json.dump(payload, f)
    print(f"[bigram] Built {cache_file.name}: {total_toks:,} tokens, min target count={min(target_counts)}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# GPU-Accelerated All-Layer Adapter + Final Norm / Unembedding Extraction
# ---------------------------------------------------------------------------

class GPUDissectionAdapter(swd.AllLayerWriteAdapter):
    """Extends AllLayerWriteAdapter with CUDA execution + final_norm / W_U / W_E access."""

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        super().__init__(model)
        self.device = device
        self.embed_in = model.get_input_embeddings()
        self.lm_head = model.get_output_embeddings()
        if self.model_type == "gpt_neox":
            self.final_norm = model.gpt_neox.final_layer_norm
        elif self.model_type in ("olmo", "olmo2"):
            self.final_norm = model.model.norm
        else:
            raise ValueError(f"Unsupported model_type={self.model_type!r}")

    @torch.no_grad()
    def verify_residual_and_head_closure(self, sample_ids: torch.Tensor) -> dict[str, Any]:
        """IC-W1 + IC-P1: Verify residual write closure AND lm_head(final_norm(h_L)) == logits."""
        sample_dev = sample_ids.to(self.device)
        ic_w1 = self.verify_residual_closure(sample_dev)

        h_last: list[torch.Tensor] = []

        def _cap(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            h_last.append(t.detach().float())

        hk = self.layers[-1].register_forward_hook(_cap)
        try:
            out = self.model(input_ids=sample_dev, use_cache=False)
        finally:
            hk.remove()

        logits_hf = out.logits.detach().float()
        logits_recon = self.lm_head(self.final_norm(h_last[0].to(self.device))).detach().float()
        head_abs_err = float((logits_hf - logits_recon).abs().max().item())
        head_rel_err = head_abs_err / max(float(logits_hf.abs().max().item()), 1e-6)
        head_pass = (head_rel_err < 1e-4) and (head_abs_err < 1e-2)
        return {
            "ic_w1": ic_w1,
            "ic_p1_head_abs_err": head_abs_err,
            "ic_p1_head_rel_err": head_rel_err,
            "ic_p1_pass": bool(head_pass),
        }

    @torch.no_grad()
    def extract_writes_and_final_h(
        self, input_ids: torch.Tensor, positions: list[int], chunk_size: int = 32
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Extract per-layer (attn_writes, mlp_writes) and final residual h_L at probe positions on GPU."""
        N = input_ids.shape[0]
        P = len(positions)
        pos_t = torch.tensor(positions, dtype=torch.long, device=self.device)

        attn_bufs = [np.empty((N, P, self.d_model), dtype=np.float32) for _ in range(self.n_layers)]
        mlp_bufs = [np.empty((N, P, self.d_model), dtype=np.float32) for _ in range(self.n_layers)]
        h_final_buf = np.empty((N, P, self.d_model), dtype=np.float32)

        cur_slice = [0, 0]
        hooks = []
        for l, layer in enumerate(self.layers):
            m_attn, m_mlp = self._get_write_modules(layer)

            def make_hook(buf_list: list[np.ndarray], idx: int):
                def _hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    s0, s1 = cur_slice
                    buf_list[idx][s0:s1] = t[:, pos_t, :].detach().float().cpu().numpy()
                return _hook

            hooks.append(m_attn.register_forward_hook(make_hook(attn_bufs, l)))
            hooks.append(m_mlp.register_forward_hook(make_hook(mlp_bufs, l)))

        def _cap_last(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            s0, s1 = cur_slice
            h_final_buf[s0:s1] = t[:, pos_t, :].detach().float().cpu().numpy()

        hooks.append(self.layers[-1].register_forward_hook(_cap_last))

        try:
            for s0 in range(0, N, chunk_size):
                s1 = min(N, s0 + chunk_size)
                cur_slice[0], cur_slice[1] = s0, s1
                _ = self.model(input_ids=input_ids[s0:s1].to(self.device), use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()

        return attn_bufs, mlp_bufs, h_final_buf

    @torch.no_grad()
    def eval_behavioral_anchor_gpu(self, anchor_batches: dict[int, dict[str, Any]], chunk_size: int = 32) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, batch in sorted(anchor_batches.items()):
            inp = torch.tensor(batch["input_ids"], dtype=torch.long)
            tgts = torch.tensor(batch["targets"], dtype=torch.long, device=self.device)
            N = inp.shape[0]
            losses = []
            correct = 0
            for s0 in range(0, N, chunk_size):
                s1 = min(N, s0 + chunk_size)
                logits = self.model(input_ids=inp[s0:s1].to(self.device), use_cache=False).logits[:, -1, :].float()
                ce = torch.nn.functional.cross_entropy(logits, tgts[s0:s1], reduction="none")
                losses.append(ce.cpu().numpy())
                correct += int((logits.argmax(dim=-1) == tgts[s0:s1]).sum().item())
            all_ce = np.concatenate(losses, axis=0)
            out[f"loss_k{k}"] = round(float(all_ce.mean()), 6)
            out[f"acc1_k{k}"] = round(float(correct / N), 6)
        out["gain_1_to_8"] = round(out["loss_k1"] - out["loss_k8"], 6)
        out["gain_8_to_64"] = round(out["loss_k8"] - out["loss_k64"], 6)
        out["gain_1_to_64"] = round(out["loss_k1"] - out["loss_k64"], 6)
        return out

    @torch.no_grad()
    def evaluate_3readouts_for_alpha(
        self,
        alpha_np: np.ndarray,  # (V, D) centered token main effect of MLP_l
        target_ids: list[int],
        h_final_mean_np: np.ndarray,  # (D,) empirical mean of final residual stream
        E_centered: torch.Tensor,     # (Vocab, D) on GPU
        rand_vocab_ids: list[int],
        bigram_pack: dict[str, Any] | None = None,
        tokenizer: Any | None = None,
        inspect_words: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute Claude's exact 3 pre-committed readouts on alpha_v (V, D)."""
        V, D = alpha_np.shape
        alpha_t = torch.tensor(alpha_np, dtype=torch.float32, device=self.device)
        h_mean_t = torch.tensor(h_final_mean_np, dtype=torch.float32, device=self.device)

        # Projection 1 (Primary per 84be531 §3.1): lm_head(final_norm(alpha_v))
        logits_direct = self.lm_head(self.final_norm(alpha_t)).detach().float()  # (V, Vocab)
        # Projection 1b (De-biased primary: removes token-invariant final_norm.bias unigram offset)
        logits_direct_c = logits_direct - logits_direct.mean(dim=0, keepdim=True)
        # Projection 2 (Secondary differential): lm_head(final_norm(h_mean + alpha_v)) - lm_head(final_norm(h_mean))
        base_logit = self.lm_head(self.final_norm(h_mean_t.unsqueeze(0))).detach().float()
        logits_diff = self.lm_head(self.final_norm(h_mean_t.unsqueeze(0) + alpha_t)).detach().float() - base_logit
        # Projection 3 (Linear W_U control, no norm): lm_head(alpha_v)
        logits_linear = self.lm_head(alpha_t).detach().float()

        vocab_size = logits_direct.shape[-1]

        def score_logits(L_mat: torch.Tensor) -> dict[str, Any]:
            L_np = L_mat.cpu().numpy()
            # Readout 2: Self-suppression rank on x itself
            self_pcts = []
            self_z = []
            for v, tid in enumerate(target_ids):
                row = L_np[v]
                val = row[tid]
                pct = float(np.mean(row < val))
                z = float((val - row.mean()) / max(row.std(), 1e-12))
                self_pcts.append(pct)
                self_z.append(z)

            res: dict[str, Any] = {
                "self_pct_med": round(float(np.median(self_pcts)), 5),
                "self_pct_mean": round(float(np.mean(self_pcts)), 5),
                "self_pct_le001_frac": round(float(np.mean([p <= 0.01 for p in self_pcts])), 4),
                "self_pct_ge099_frac": round(float(np.mean([p >= 0.99 for p in self_pcts])), 4),
                "self_z_med": round(float(np.median(self_z)), 4),
            }

            # Readout 1: Bigram prediction over top 1,000 corpus tokens (if bigram_pack provided)
            if bigram_pack is not None:
                top1000 = np.array(bigram_pack["top1000_ids"], dtype=np.int64)
                log_f = np.array(bigram_pack["log_freq"], dtype=np.float64)
                pmi_m = np.array(bigram_pack["pmi"], dtype=np.float64)
                rhos_lf = []
                rhos_pmi = []
                rhos_lf_wrong = []
                rhos_pmi_wrong = []
                for v in range(V):
                    sub = L_np[v, top1000]
                    r1 = spearmanr(sub, log_f[v]).statistic
                    r2 = spearmanr(sub, pmi_m[v]).statistic
                    rhos_lf.append(0.0 if np.isnan(r1) else float(r1))
                    rhos_pmi.append(0.0 if np.isnan(r2) else float(r2))
                    # Wrong-token negative control (separates true token-specific bigram from unigram bias)
                    w_lf = []
                    w_pm = []
                    for vp in range(V):
                        if vp == v:
                            continue
                        rw1 = spearmanr(sub, log_f[vp]).statistic
                        rw2 = spearmanr(sub, pmi_m[vp]).statistic
                        w_lf.append(0.0 if np.isnan(rw1) else float(rw1))
                        w_pm.append(0.0 if np.isnan(rw2) else float(rw2))
                    rhos_lf_wrong.append(float(np.mean(w_lf)))
                    rhos_pmi_wrong.append(float(np.mean(w_pm)))
                res["bigram_spearman_logfreq_med"] = round(float(np.median(rhos_lf)), 4)
                res["bigram_spearman_logfreq_mean"] = round(float(np.mean(rhos_lf)), 4)
                res["bigram_spearman_logfreq_ge03_frac"] = round(float(np.mean([r >= 0.30 for r in rhos_lf])), 4)
                res["bigram_spearman_logfreq_wrong_med"] = round(float(np.median(rhos_lf_wrong)), 4)
                res["bigram_spearman_logfreq_excess_med"] = round(
                    float(np.median(np.array(rhos_lf) - np.array(rhos_lf_wrong))), 4
                )
                res["bigram_spearman_pmi_med"] = round(float(np.median(rhos_pmi)), 4)
                res["bigram_spearman_pmi_ge03_frac"] = round(float(np.mean([r >= 0.30 for r in rhos_pmi])), 4)
                res["bigram_spearman_pmi_wrong_med"] = round(float(np.median(rhos_pmi_wrong)), 4)
                res["bigram_spearman_pmi_excess_med"] = round(
                    float(np.median(np.array(rhos_pmi) - np.array(rhos_pmi_wrong))), 4
                )
            return res

        out_direct = score_logits(logits_direct)
        out_direct_c = score_logits(logits_direct_c)
        out_diff = score_logits(logits_diff)
        out_linear = score_logits(logits_linear)

        # Readout 3: Re-injection (cosine with centered input embedding E[x] - E_mean)
        a_norm = torch.nn.functional.normalize(alpha_t, dim=-1)  # (V, D)
        E_norm = torch.nn.functional.normalize(E_centered, dim=-1)  # (Vocab, D)
        all_cos = (a_norm @ E_norm.T).cpu().numpy()  # (V, Vocab)
        rand_idx = np.array(rand_vocab_ids, dtype=np.int64)
        tgt_idx = np.array(target_ids, dtype=np.int64)

        cos_self_list = []
        cos_rand_means = []
        z_list = []
        rank_pcts = []
        top1_16_hits = 0
        for v, tid in enumerate(target_ids):
            c_self = float(all_cos[v, tid])
            c_rand = all_cos[v, rand_idx]
            rm = float(c_rand.mean())
            rs = max(float(c_rand.std(ddof=1)), 1e-12)
            cos_self_list.append(c_self)
            cos_rand_means.append(rm)
            z_list.append((c_self - rm) / rs)
            rank_pcts.append(float(np.mean(all_cos[v] < c_self)))
            sub16 = all_cos[v, tgt_idx]
            if int(np.argmax(sub16)) == v:
                top1_16_hits += 1

        readout3 = {
            "cos_emb_self_med": round(float(np.median(cos_self_list)), 5),
            "cos_emb_self_mean": round(float(np.mean(cos_self_list)), 5),
            "cos_emb_rand_mean": round(float(np.mean(cos_rand_means)), 5),
            "cos_emb_z_med": round(float(np.median(z_list)), 3),
            "cos_emb_vocab_pct_med": round(float(np.median(rank_pcts)), 5),
            "cos_emb_top1_of_V_acc": round(float(top1_16_hits / V), 4),
        }

        # Optional human-readable top-5 promoted / suppressed tokens for sample words (de-biased direct_norm)
        samples = None
        if tokenizer is not None and inspect_words is not None:
            L_np = logits_direct_c.cpu().numpy()
            L_raw_np = logits_direct.cpu().numpy()
            samples = {}
            for w_str in inspect_words:
                if w_str in wdi.TARGET_WORDS:
                    v = wdi.TARGET_WORDS.index(w_str)
                    row = L_np[v]
                    top5 = np.argsort(row)[-5:][::-1]
                    bot5 = np.argsort(row)[:5]
                    tid = target_ids[v]
                    samples[w_str] = {
                        "self_pct_centered": round(float(np.mean(row < row[tid])), 5),
                        "self_pct_direct": round(float(np.mean(L_raw_np[v] < L_raw_np[v, tid])), 5),
                        "top5": [tokenizer.decode([int(i)]) for i in top5],
                        "bot5": [tokenizer.decode([int(i)]) for i in bot5],
                    }

        return {
            "direct_norm": out_direct,
            "direct_norm_centered": out_direct_c,
            "diff_norm": out_diff,
            "linear_wu": out_linear,
            "reinject_emb": readout3,
            "samples": samples,
        }


# ---------------------------------------------------------------------------
# End-to-End Single-Checkpoint Runner
# ---------------------------------------------------------------------------

def out_json_path(out_dir: Path, model_id: str, revision: str) -> Path:
    safe = model_id.replace("/", "__")
    return out_dir / "checkpoints" / safe / f"{safe}__{revision}.json"


def run_single_checkpoint_gpu(
    model_id: str,
    revision: str,
    out_dir: Path,
    bigram_cache_dir: Path,
    device_str: str = "cuda",
) -> Path:
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)

    # Guard against HF repos (e.g., EleutherAI/pythia-2.8b step4000/step16000) that contain
    # a stale single-file `model.safetensors` alongside the true sharded `model.safetensors.index.json`.
    load_source = model_id
    load_rev: str | None = revision
    try:
        tree_paths = {it.path for it in HfApi().list_repo_tree(model_id, revision=revision)}
        if "model.safetensors.index.json" in tree_paths and "model.safetensors" in tree_paths:
            print(
                f"[hf-guard] {model_id}@{revision} has both sharded index and stale model.safetensors; "
                f"loading sharded safetensors only.",
                flush=True,
            )
            load_source = snapshot_download(
                model_id,
                revision=revision,
                ignore_patterns=["model.safetensors", "pytorch_model.bin", "*.bin.index.json"],
            )
            load_rev = None
    except Exception as e:
        print(f"[hf-guard] tree check skipped ({e}); falling back to standard from_pretrained", flush=True)

    load_kwargs: dict[str, Any] = {"dtype": torch.float32, "low_cpu_mem_usage": True}
    if load_rev is not None:
        load_kwargs["revision"] = load_rev
    model = AutoModelForCausalLM.from_pretrained(load_source, **load_kwargs)
    model.to(device)
    model.eval()
    t_load = time.perf_counter() - t0

    adapter = GPUDissectionAdapter(model, device=device)
    mtype = adapter.model_type
    pack = wdi.build_all_suites_for_model(tok, mtype)
    bigram_pack = build_or_load_bigram_table(tok, mtype, pack["target_ids_real"], bigram_cache_dir)

    # IC-W1 + IC-P1 verification on 4 sequences
    sample4 = torch.tensor(pack["suites"]["core_pref"]["input_ids"][:4], dtype=torch.long)
    ic_check = adapter.verify_residual_and_head_closure(sample4)
    if not (ic_check["ic_w1"]["pass"] and ic_check["ic_p1_pass"]):
        raise RuntimeError(f"IC-W1/P1 FAILED on {model_id}@{revision}: {ic_check}")

    # Centered input embedding matrix (excluding special tokens from mean) + W_E vs W_U alignment check
    E_raw = adapter.embed_in.weight.detach().float()  # (Vocab, D) on GPU
    U_raw = adapter.lm_head.weight.detach().float()   # (Vocab, D) on GPU
    _, lo, hi = hpi.D_RAND_VOCAB_RANGES[mtype]
    valid_hi = min(hi + 1, E_raw.shape[0])
    E_mean = E_raw[lo:valid_hi].mean(dim=0, keepdim=True)
    E_centered = E_raw - E_mean
    U_mean = U_raw[lo:min(hi + 1, U_raw.shape[0])].mean(dim=0, keepdim=True)
    U_centered = U_raw - U_mean
    tgt_t = torch.tensor(pack["target_ids_real"], dtype=torch.long, device=device)
    we_wu_cos = torch.nn.functional.cosine_similarity(E_centered[tgt_t], U_centered[tgt_t], dim=-1).cpu().numpy()
    we_wu_diag_med = round(float(np.median(we_wu_cos)), 5)
    del U_raw, U_mean, U_centered

    rng = np.random.default_rng(20261217)
    rand_vocab_ids = rng.integers(lo, valid_hi, size=512).tolist()

    # Run all 4 suites + store MLP alpha_v for projection on core_pref & rand_pure
    suite_results: dict[str, Any] = {}
    core_mlp_alphas: list[np.ndarray] = []
    rand_pure_mlp_alphas: list[np.ndarray] = []
    h_final_mean_core: np.ndarray | None = None
    h_final_mean_randpure: np.ndarray | None = None
    max_plug_err = 0.0
    max_u_err = 0.0
    max_orth_err = 0.0

    for sname in ("core_pref", "alt_pref", "rand_pref", "rand_pure"):
        sd = pack["suites"][sname]
        inp_t = torch.tensor(sd["input_ids"], dtype=torch.long)
        V, P, K = sd["V"], sd["P"], sd["K"]
        gather = np.array(sd["gather_seq_idx"], dtype=np.int64)
        p_idx = np.arange(P, dtype=np.int64)[None, :, None]

        # Chunk size 32 for <=3B, 16 for 6.9B/7B to stay super clean on VRAM
        chunk = 16 if adapter.d_model >= 4096 else 32
        attn_bufs, mlp_bufs, h_fin = adapter.extract_writes_and_final_h(inp_t, sd["positions"], chunk_size=chunk)

        if sname == "core_pref":
            h_final_mean_core = h_fin.astype(np.float64).mean(axis=(0, 1))
        elif sname == "rand_pure":
            h_final_mean_randpure = h_fin.astype(np.float64).mean(axis=(0, 1))

        layers_out = []
        for l in range(adapter.n_layers):
            Y_attn = attn_bufs[l][gather, p_idx, :]
            Y_mlp = mlp_bufs[l][gather, p_idx, :]

            if sname == "core_pref":
                Y64 = Y_mlp.astype(np.float64)
                alpha_v = Y64.mean(axis=(1, 2)) - Y64.mean(axis=(0, 1, 2))[None, :]
                core_mlp_alphas.append(alpha_v)
            elif sname == "rand_pure":
                Y64 = Y_mlp.astype(np.float64)
                alpha_v = Y64.mean(axis=(1, 2)) - Y64.mean(axis=(0, 1, 2))[None, :]
                rand_pure_mlp_alphas.append(alpha_v)

            dec_a = swd.decompose_three_views(Y_attn)
            dec_m = swd.decompose_three_views(Y_mlp)
            for dec in (dec_a, dec_m):
                ic_sub = dec.pop("_ic")
                max_plug_err = max(max_plug_err, ic_sub["max_plug_err"])
                max_u_err = max(max_u_err, ic_sub["max_u_err"])
                max_orth_err = max(max_orth_err, ic_sub["max_orth_err"])

            # Slim per-layer summary (keep raw, trimmed, zdim)
            layers_out.append({"layer": l, "attn": dec_a, "mlp": dec_m})

        suite_results[sname] = {"V": V, "P": P, "K": K, "layers": layers_out}

    ic_w2_pass = (max_plug_err < 1e-5) and (max_u_err < 1e-6) and (max_orth_err < 1e-6)
    if not ic_w2_pass:
        raise RuntimeError(f"IC-W2 FAILED on {model_id}@{revision}: {max_plug_err}, {max_u_err}, {max_orth_err}")

    # Identify W1 peak layer (zdim, core_pref) so we capture sample top-5/bot-5 tokens at L0 and L_peak2
    L = adapter.n_layers
    core_zd_stok = [suite_results["core_pref"]["layers"][l]["mlp"]["zdim"]["s_tok"] for l in range(L)]
    tr_l = min(range(1, max(2, int(0.6 * L))), key=lambda l: core_zd_stok[l])
    pk_l = max(range(tr_l + 1, L - 1), key=lambda l: core_zd_stok[l]) if tr_l + 1 < L - 1 else L - 1
    bump_zd = core_zd_stok[pk_l] - core_zd_stok[tr_l]

    # Run 3-readout projection on EVERY layer l = 0..L-1 (core_pref + rand_pure)
    assert h_final_mean_core is not None and h_final_mean_randpure is not None
    proj_core_by_layer = []
    proj_randpure_by_layer = []

    def _alpha_cos_to_l0(a_cur: np.ndarray, a_l0: np.ndarray) -> float:
        n1 = np.linalg.norm(a_cur, axis=-1)
        n0 = np.linalg.norm(a_l0, axis=-1)
        valid = (n1 > 1e-12) & (n0 > 1e-12)
        if not np.any(valid):
            return 0.0
        dots = np.sum(a_cur[valid] * a_l0[valid], axis=-1) / (n1[valid] * n0[valid])
        return round(float(np.median(dots)), 5)

    for l in range(L):
        insp = SAMPLE_INSPECT_WORDS if l in (0, tr_l, pk_l, L - 1) else None
        p_c = adapter.evaluate_3readouts_for_alpha(
            core_mlp_alphas[l],
            pack["target_ids_real"],
            h_final_mean_core,
            E_centered,
            rand_vocab_ids,
            bigram_pack=bigram_pack,
            tokenizer=tok if insp else None,
            inspect_words=insp,
        )
        p_c["layer"] = l
        p_c["cos_with_L0_alpha_med"] = _alpha_cos_to_l0(core_mlp_alphas[l], core_mlp_alphas[0])
        proj_core_by_layer.append(p_c)

        p_r = adapter.evaluate_3readouts_for_alpha(
            rand_pure_mlp_alphas[l],
            pack["target_ids_rand"],
            h_final_mean_randpure,
            E_centered,
            rand_vocab_ids,
            bigram_pack=None,
            tokenizer=None,
            inspect_words=None,
        )
        p_r["layer"] = l
        p_r["cos_with_L0_alpha_med"] = _alpha_cos_to_l0(rand_pure_mlp_alphas[l], rand_pure_mlp_alphas[0])
        proj_randpure_by_layer.append(p_r)

    # Behavioral anchor
    anchor_res = adapter.eval_behavioral_anchor_gpu(pack["anchor"], chunk_size=16 if adapter.d_model >= 4096 else 32)
    t_total = time.perf_counter() - t0

    record = {
        "spec_version": SPEC_VERSION,
        "model_id": model_id,
        "revision": revision,
        "model_type": mtype,
        "n_layers": L,
        "d_model": adapter.d_model,
        "tie_word_embeddings": bool(getattr(model.config, "tie_word_embeddings", False)),
        "we_wu_self_cos_med": we_wu_diag_med,
        "timing_s": {"load": round(t_load, 2), "total": round(t_total, 2)},
        "ic": {
            "IC_W1": ic_check["ic_w1"],
            "IC_P1_head_abs_err": ic_check["ic_p1_head_abs_err"],
            "IC_P1_head_rel_err": ic_check["ic_p1_head_rel_err"],
            "IC_P1_pass": ic_check["ic_p1_pass"],
            "IC_W2_max_plug_err": max_plug_err,
            "IC_W2_max_unbiased_err": max_u_err,
            "IC_W2_max_orth_err": max_orth_err,
            "IC_W2_pass": bool(ic_w2_pass),
            "all_pass": bool(ic_check["ic_w1"]["pass"] and ic_check["ic_p1_pass"] and ic_w2_pass),
        },
        "w1_peak_summary": {
            "trough_layer": tr_l,
            "trough_s_tok_zdim": round(core_zd_stok[tr_l], 5),
            "peak2_layer": pk_l,
            "peak2_rel_depth_l_over_Lm1": round(pk_l / (L - 1), 4),
            "peak2_s_tok_zdim": round(core_zd_stok[pk_l], 5),
            "bump_zdim": round(bump_zd, 5),
            "L0_s_tok_zdim": round(core_zd_stok[0], 5),
            "Lend_s_tok_zdim": round(core_zd_stok[-1], 5),
            "peak2_E_tok_over_trough_raw": round(
                (suite_results["core_pref"]["layers"][pk_l]["mlp"]["raw"]["E_tot"]
                 * suite_results["core_pref"]["layers"][pk_l]["mlp"]["raw"]["s_tok"])
                / max(
                    suite_results["core_pref"]["layers"][tr_l]["mlp"]["raw"]["E_tot"]
                    * suite_results["core_pref"]["layers"][tr_l]["mlp"]["raw"]["s_tok"],
                    1e-12,
                ),
                3,
            ),
        },
        "behavioral_anchor": anchor_res,
        "projection_core_by_layer": proj_core_by_layer,
        "projection_randpure_by_layer": proj_randpure_by_layer,
        "suites": suite_results,
    }

    p_out = out_json_path(out_dir, model_id, revision)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = p_out.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f, separators=(",", ":"))
    os.replace(tmp, p_out)

    # Compact live status line (shows de-biased direct_norm_centered + raw direct_norm)
    l0_p = proj_core_by_layer[0]
    pk_p = proj_core_by_layer[pk_l]
    print(
        f"DONE {model_id:24s}@{revision:28s} | {t_total:5.1f}s | L={L:2d} "
        f"W1: L{tr_l}({core_zd_stok[tr_l]:.2f})->L{pk_l}({100*pk_l/(L-1):2.0f}%)={core_zd_stok[pk_l]:.2f}(+{bump_zd:.2f}) | "
        f"L0[bg={l0_p['direct_norm_centered']['bigram_spearman_logfreq_med']:+.2f}(ex{l0_p['direct_norm_centered']['bigram_spearman_logfreq_excess_med']:+.2f}),self={l0_p['direct_norm_centered']['self_pct_med']:.3f},emb={l0_p['reinject_emb']['cos_emb_self_med']:+.3f}] | "
        f"L{pk_l}[bg={pk_p['direct_norm_centered']['bigram_spearman_logfreq_med']:+.2f}(ex{pk_p['direct_norm_centered']['bigram_spearman_logfreq_excess_med']:+.2f}),self={pk_p['direct_norm_centered']['self_pct_med']:.3f},emb={pk_p['reinject_emb']['cos_emb_self_med']:+.3f},cL0={pk_p['cos_with_L0_alpha_med']:+.3f}]",
        flush=True,
    )

    del model, adapter, E_raw, E_centered
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return p_out


def run_all_isolated(out_dir: Path, cache_root: Path, bigram_cache_dir: Path, jobs: list[tuple[str, str]]) -> None:
    """Run each checkpoint in an isolated HF_HOME subprocess and wipe weights after completion."""
    cache_root.mkdir(parents=True, exist_ok=True)
    bigram_cache_dir.mkdir(parents=True, exist_ok=True)

    # Pre-build bigram tables once (reuses small tokenizer downloads)
    print(f"Starting W1 Dissection Sweep: {len(jobs)} checkpoints on GPU", flush=True)
    failed = []
    for idx, (m_id, rev) in enumerate(jobs):
        target = out_json_path(out_dir, m_id, rev)
        if target.exists():
            print(f"[{idx+1}/{len(jobs)}] SKIP {m_id}@{rev}", flush=True)
            continue

        ok = False
        last_err = ""
        for attempt in range(1, 4):
            tmp_cache = cache_root / f"hf_w1_{os.getpid()}_{int(time.time()*1000)}"
            tmp_cache.mkdir(parents=True, exist_ok=True)
            try:
                env = os.environ.copy()
                env["HF_HOME"] = str(tmp_cache)
                env["TOKENIZERS_PARALLELISM"] = "false"
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--model", m_id,
                    "--revision", rev,
                    "--out-dir", str(out_dir),
                    "--bigram-cache", str(bigram_cache_dir),
                ]
                res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
                if res.returncode == 0 and target.exists():
                    for line in res.stdout.strip().splitlines():
                        if line.startswith("DONE ") or line.startswith("[bigram]"):
                            print(f"[{idx+1}/{len(jobs)}] {line}", flush=True)
                    ok = True
                    break
                last_err = (res.stderr or res.stdout or f"rc={res.returncode}")[-1000:]
            except Exception as e:
                last_err = repr(e)
            finally:
                shutil.rmtree(tmp_cache, ignore_errors=True)
            if attempt < 3:
                time.sleep(10 * attempt)

        if not ok:
            failed.append({"model_id": m_id, "revision": rev, "error": last_err})
            print(f"[{idx+1}/{len(jobs)}] FAILED {m_id}@{rev}: {last_err}", flush=True)

    print(f"W1 DISSECTION COMPLETE: {len(jobs) - len(failed)}/{len(jobs)} ok, failed={len(failed)}", flush=True)
    if failed:
        print(json.dumps(failed, indent=2), flush=True)
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="work/v3_w1_dissection")
    ap.add_argument("--cache-root", type=str, default="/tmp/hf_v3_w1")
    ap.add_argument("--bigram-cache", type=str, default="work/v3_w1_dissection/bigram_cache")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--anchors-only", action="store_true", help="Run only the 3 x 1B final anchors first")
    ap.add_argument("--sweep", action="store_true", help="Run all 19 checkpoints")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    bigram_dir = Path(args.bigram_cache)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model and args.revision:
        run_single_checkpoint_gpu(args.model, args.revision, out_dir, bigram_dir)
        return

    if args.anchors_only:
        run_all_isolated(out_dir, Path(args.cache_root), bigram_dir, DISSECTION_JOBS[:3])
        return

    if args.sweep:
        run_all_isolated(out_dir, Path(args.cache_root), bigram_dir, DISSECTION_JOBS)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
