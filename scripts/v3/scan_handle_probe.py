"""Tycho Survey v3 Stage-1 Route-C Scanner: Layer-0 Content-Independent Handle (ε₀, Q/K H(t), S_h).

Implements `docs/v3_stage1_handle_spec.md` (v0.2.1) across Pythia (`gpt_neox`), OLMo-1 (`olmo`),
and OLMo-2 (`olmo2`) with exact Layer-0/1 forward extraction and built-in instrument integrity
checks IC-H1 through IC-H6 (including the noise-calibrated χ² Layer-0 RoPE identity check on
`D_rand_bos`).

Usage:
  # Single checkpoint:
  python scripts/v3/scan_handle_probe.py --model EleutherAI/pythia-70m --revision step1000 --out-dir work/v3_handle

  # 4-checkpoint smoke test (includes step0 + trained checkpoints across all 3 families):
  python scripts/v3/scan_handle_probe.py --smoke-test --out-dir work/v3_handle_smoke

  # Full 314-checkpoint NUMA-aware CPU sweep (only AFTER advisor signs off on smoke-test IC):
  python scripts/v3/scan_handle_probe.py --sweep --out-dir work/v3_handle --workers 4 --threads-per-worker 22
"""
from __future__ import annotations

import argparse
import concurrent.futures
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
import torch.nn.functional as F
from scipy.stats import chi2 as scipy_chi2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import handle_probe_inputs as hpi  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen SHA-256 Digests from docs/v3_stage1_handle_spec.md (v0.2.1)
# ---------------------------------------------------------------------------

EXPECTED_INPUT_HASHES: dict[str, str] = {
    "CORE_PASSAGES_sha256": "22a459a3da5f2b9cb0f5c1f00d5d576a917e99bd3dab8e5ed18ad01a2033ce43",
    "ALT_PASSAGES_sha256": "2be2645d4280052c2805169f0ca364011eb7b2e4b4d96945503c97820ab29074",
    "D_rand_bos_gpt_neox_sha256": "44e0668268b708f85a7783cd5e5256b1a147d12963edabd4639c39d08e9b1537",
    "D_rand_bos_olmo_sha256": "940f3e394778c09ce97f4e3f93cf132321b88ce2c0c65c5e03778638f2f2f428",
    "D_rand_bos_olmo2_sha256": "b58205b80fc7daa0c46570b0c45b4d3df9a6f0282e1d91962f91d4d1a532cfa7",
}

# Frozen Checkpoint Grids (Total = 314 checkpoints, spec §2.2)
PYTHIA_26 = [
    "step0", "step1", "step2", "step4", "step8", "step16", "step32", "step64", "step128", "step256", "step512",
    "step1000", "step2000", "step3000", "step4000", "step6000", "step8000", "step12000", "step16000",
    "step25000", "step40000", "step64000", "step80000", "step96000", "step128000", "step143000",
]

PYTHIA_18 = [
    "step0", "step4", "step16", "step64", "step128", "step256", "step512",
    "step1000", "step2000", "step4000", "step8000", "step16000", "step32000",
    "step64000", "step80000", "step96000", "step128000", "step143000",
]

OLMO1_28 = [
    "step0-tokens0B", "step1000-tokens2B", "step2000-tokens4B", "step3000-tokens6B",
    "step4000-tokens8B", "step5000-tokens10B", "step6000-tokens12B", "step8000-tokens16B",
    "step10000-tokens20B", "step12000-tokens25B", "step16000-tokens33B", "step20000-tokens41B",
    "step25000-tokens52B", "step32000-tokens67B", "step40000-tokens83B", "step50000-tokens104B",
    "step64000-tokens134B", "step80000-tokens167B", "step96000-tokens201B", "step112000-tokens234B",
    "step128000-tokens268B", "step143000-tokens299B", "step200000-tokens419B", "step300000-tokens628B",
    "step500000-tokens1048B", "step750000-tokens1572B", "step1000000-tokens2096B", "step1454000-tokens3048B",
]

OLMO2_20 = [
    "stage1-step0-tokens0B", "stage1-step300-tokens1B", "stage1-step10000-tokens21B",
    "stage1-step20000-tokens42B", "stage1-step23100-tokens49B", "stage1-step30000-tokens63B",
    "stage1-step40000-tokens84B", "stage1-step50000-tokens105B", "stage1-step60000-tokens126B",
    "stage1-step70000-tokens147B", "stage1-step80000-tokens168B", "stage1-step100000-tokens210B",
    "stage1-step120000-tokens252B", "stage1-step140000-tokens294B", "stage1-step200000-tokens420B",
    "stage1-step300000-tokens630B", "stage1-step500000-tokens1049B", "stage1-step1000000-tokens2098B",
    "stage1-step1500000-tokens3146B", "stage1-step1907359-tokens4001B",
]

SMOKE_JOBS: list[tuple[str, str]] = [
    ("EleutherAI/pythia-70m", "step0"),
    ("EleutherAI/pythia-70m", "step1000"),
    ("EleutherAI/pythia-70m", "step143000"),
    ("allenai/OLMo-1B-0724-hf", "step1000-tokens2B"),
    ("allenai/OLMo-2-0425-1B", "stage1-step300-tokens1B"),
]

FULL_SWEEP_MODELS: list[tuple[str, list[str]]] = [
    ("EleutherAI/pythia-70m", PYTHIA_26),
    ("EleutherAI/pythia-160m", PYTHIA_26),
    ("EleutherAI/pythia-410m", PYTHIA_26),
    ("EleutherAI/pythia-1b", PYTHIA_26),
    ("EleutherAI/pythia-70m-seed1", PYTHIA_18),
    ("EleutherAI/pythia-70m-seed2", PYTHIA_18),
    ("EleutherAI/pythia-70m-seed3", PYTHIA_18),
    ("EleutherAI/pythia-160m-seed1", PYTHIA_18),
    ("EleutherAI/pythia-160m-seed2", PYTHIA_18),
    ("EleutherAI/pythia-160m-seed3", PYTHIA_18),
    ("EleutherAI/pythia-410m-seed1", PYTHIA_18),
    ("EleutherAI/pythia-410m-seed2", PYTHIA_18),
    ("EleutherAI/pythia-410m-seed3", PYTHIA_18),
    ("allenai/OLMo-1B-0724-hf", OLMO1_28),
    ("allenai/OLMo-2-0425-1B", OLMO2_20),
]

assert sum(len(revs) for _, revs in FULL_SWEEP_MODELS) == 314


def verify_input_hashes() -> dict[str, str]:
    actual = hpi.compute_all_input_hashes()
    for k, exp in EXPECTED_INPUT_HASHES.items():
        if actual.get(k) != exp:
            raise RuntimeError(f"Input hash mismatch for {k}: got {actual.get(k)}, expected {exp}")
    return actual


# ---------------------------------------------------------------------------
# RoPE Helper (Exact HF rotate_half convention across GPTNeoX, Olmo, Olmo2)
# ---------------------------------------------------------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_exact(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact HF apply_rotary_pos_emb for (B, H, T, d_h) and cos/sin (B, T, d_rot)."""
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    d_rot = cos_u.shape[-1]
    q_rot, q_pass = q[..., :d_rot], q[..., d_rot:]
    k_rot, k_pass = k[..., :d_rot], k[..., d_rot:]
    q_e = (q_rot * cos_u) + (rotate_half(q_rot) * sin_u)
    k_e = (k_rot * cos_u) + (rotate_half(k_rot) * sin_u)
    if q_pass.shape[-1] > 0:
        q_e = torch.cat([q_e, q_pass], dim=-1)
        k_e = torch.cat([k_e, k_pass], dim=-1)
    return q_e, k_e


# ---------------------------------------------------------------------------
# Architecture-Unified Layer-0 / Layer-1 Handle Extractor
# ---------------------------------------------------------------------------

class HandleAdapter:
    """Exact fp32 extractor for Pythia (gpt_neox), OLMo-1 (olmo), and OLMo-2 (olmo2)."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.model_type = str(getattr(model.config, "model_type", "unknown"))
        self.embed = model.get_input_embeddings()
        if self.model_type == "gpt_neox":
            self.layers = list(model.gpt_neox.layers)
            self.rotary_emb = model.gpt_neox.rotary_emb
            self.n_heads = int(model.config.num_attention_heads)
            self.d_model = int(model.config.hidden_size)
            self.d_head = self.d_model // self.n_heads
            self.scaling = float(self.layers[0].attention.scaling)
        elif self.model_type == "olmo":
            self.layers = list(model.model.layers)
            self.rotary_emb = model.model.rotary_emb
            self.n_heads = int(model.config.num_attention_heads)
            self.d_model = int(model.config.hidden_size)
            self.d_head = int(self.layers[0].self_attn.head_dim)
            self.scaling = float(self.layers[0].self_attn.scaling)
        elif self.model_type == "olmo2":
            self.layers = list(model.model.layers)
            self.rotary_emb = model.model.rotary_emb
            self.n_heads = int(model.config.num_attention_heads)
            self.d_model = int(model.config.hidden_size)
            self.d_head = int(self.layers[0].self_attn.head_dim)
            self.scaling = float(self.layers[0].self_attn.scaling)
        else:
            raise ValueError(f"Unsupported model_type={self.model_type!r}")
        self.n_layers = len(self.layers)
        self.sep_id, _, _ = hpi.D_RAND_VOCAB_RANGES[self.model_type]

    def get_attn_input_and_components(self, h_in: torch.Tensor, layer_idx: int) -> dict[str, torch.Tensor]:
        """Return exact Layer-l attention input x_in = u_nobias + beta (all fp32)."""
        h32 = h_in.float()
        layer = self.layers[layer_idx]
        if self.model_type == "gpt_neox":
            ln = layer.input_layernorm
            x_in = ln(h_in).float()
            beta = ln.bias.detach().float() if ln.bias is not None else torch.zeros(self.d_model, dtype=torch.float32)
            # Zero-bias normalized embedding u = x_in - beta (exact by LayerNorm linearity)
            w = ln.weight.detach().float() if ln.weight is not None else torch.ones(self.d_model, dtype=torch.float32)
            eps = float(getattr(ln, "eps", 1e-5))
            u = F.layer_norm(h32, (self.d_model,), w, None, eps=eps)
            return {"x_in": x_in, "u_nobias": u, "beta": beta}
        elif self.model_type == "olmo":
            x_in = layer.input_layernorm(h_in).float()
            beta = torch.zeros(self.d_model, dtype=torch.float32)
            return {"x_in": x_in, "u_nobias": x_in, "beta": beta}
        elif self.model_type == "olmo2":
            # Post-RMSNorm: raw residual stream h_in enters self_attn directly
            beta = torch.zeros(self.d_model, dtype=torch.float32)
            return {"x_in": h32, "u_nobias": h32, "beta": beta}
        raise AssertionError

    def compute_l0_pre_rope_qk(self, h0: torch.Tensor, x_in: torch.Tensor, u_nobias: torch.Tensor, beta: torch.Tensor) -> dict[str, Any]:
        """Compute exact pre-RoPE Q, K (B, H, T, d_h) in fp32 + architecture-specific source splits."""
        B, T, _ = x_in.shape
        H, dh = self.n_heads, self.d_head
        layer0 = self.layers[0]
        if self.model_type == "gpt_neox":
            attn = layer0.attention
            W = attn.query_key_value.weight.detach().float()  # (3*H*dh, d)
            b = attn.query_key_value.bias.detach().float() if attn.query_key_value.bias is not None else torch.zeros(3 * H * dh)
            qkv = (x_in @ W.t() + b).view(B, T, H, 3 * dh).transpose(1, 2)
            q, k, _ = qkv.chunk(3, dim=-1)  # (B, H, T, dh)

            # Exact 3-way linear split: q = q_emb + q_lnbias + q_qkvbias
            W_h = W.view(H, 3, dh, self.d_model)
            b_h = b.view(H, 3, dh)
            Wq = W_h[:, 0]  # (H, dh, d)
            Wk = W_h[:, 1]  # (H, dh, d)
            mu_u = u_nobias[:, 1:, :].mean(dim=(0, 1))  # (d,)
            q_bar_emb = torch.einsum("hcd,d->hc", Wq, mu_u)
            k_bar_emb = torch.einsum("hcd,d->hc", Wk, mu_u)
            q_bar_lnb = torch.einsum("hcd,d->hc", Wq, beta)
            k_bar_lnb = torch.einsum("hcd,d->hc", Wk, beta)
            q_bar_qkvb = b_h[:, 0]  # (H, dh)
            k_bar_qkvb = b_h[:, 1]  # (H, dh)
            return {
                "q": q,
                "k": k,
                "d_rot": int(attn.rotary_ndims),
                "pythia_split": {
                    "q_bar_emb": q_bar_emb,
                    "k_bar_emb": k_bar_emb,
                    "q_bar_lnbias": q_bar_lnb,
                    "k_bar_lnbias": k_bar_lnb,
                    "q_bar_qkvbias": q_bar_qkvb,
                    "k_bar_qkvbias": k_bar_qkvb,
                },
            }
        elif self.model_type == "olmo":
            attn = layer0.self_attn
            Wq = attn.q_proj.weight.detach().float()
            Wk = attn.k_proj.weight.detach().float()
            q_lin = x_in @ Wq.t()
            k_lin = x_in @ Wk.t()
            clip = getattr(attn.config, "clip_qkv", None)
            if clip is not None:
                q_lin = q_lin.clamp(min=-clip, max=clip)
                k_lin = k_lin.clamp(min=-clip, max=clip)
            q = q_lin.view(B, T, H, dh).transpose(1, 2)
            k = k_lin.view(B, T, H, dh).transpose(1, 2)
            return {"q": q, "k": k, "d_rot": dh, "clip_qkv": clip}
        elif self.model_type == "olmo2":
            attn = layer0.self_attn
            Wq = attn.q_proj.weight.detach().float()
            Wk = attn.k_proj.weight.detach().float()
            qn_w = attn.q_norm.weight.detach().float()
            kn_w = attn.k_norm.weight.detach().float()
            q_eps = float(attn.q_norm.variance_epsilon)
            k_eps = float(attn.k_norm.variance_epsilon)

            q_pre = x_in @ Wq.t()  # (B, T, H*dh)
            k_pre = x_in @ Wk.t()
            q_rms = torch.sqrt(q_pre.pow(2).mean(dim=-1, keepdim=True) + q_eps)
            k_rms = torch.sqrt(k_pre.pow(2).mean(dim=-1, keepdim=True) + k_eps)
            q_post = (q_pre / q_rms) * qn_w
            k_post = (k_pre / k_rms) * kn_w
            q = q_post.view(B, T, H, dh).transpose(1, 2)
            k = k_post.view(B, T, H, dh).transpose(1, 2)

            # Counterfactual 1: H_lin_only (freeze per-token RMS denom at interior median scalar)
            q_rms_med = float(q_rms[:, 1:, :].median().item())
            k_rms_med = float(k_rms[:, 1:, :].median().item())
            q_lin_only = ((q_pre / q_rms_med) * qn_w).view(B, T, H, dh).transpose(1, 2)
            k_lin_only = ((k_pre / k_rms_med) * kn_w).view(B, T, H, dh).transpose(1, 2)

            # Counterfactual 2: H_demean (zero interior embedding mean BEFORE W_Q/q_norm & W_K/k_norm)
            mu_e = h0[:, 1:, :].float().mean(dim=(0, 1), keepdim=True)
            h0_dm = h0.float() - mu_e
            q_dm_pre = h0_dm @ Wq.t()
            k_dm_pre = h0_dm @ Wk.t()
            q_dm = (q_dm_pre / torch.sqrt(q_dm_pre.pow(2).mean(dim=-1, keepdim=True) + q_eps)) * qn_w
            k_dm = (k_dm_pre / torch.sqrt(k_dm_pre.pow(2).mean(dim=-1, keepdim=True) + k_eps)) * kn_w
            q_demean = q_dm.view(B, T, H, dh).transpose(1, 2)
            k_demean = k_dm.view(B, T, H, dh).transpose(1, 2)

            return {
                "q": q,
                "k": k,
                "d_rot": dh,
                "olmo2_split": {
                    "q_pre_heads": q_pre.view(B, T, H, dh).transpose(1, 2),
                    "k_pre_heads": k_pre.view(B, T, H, dh).transpose(1, 2),
                    "q_lin_only": q_lin_only,
                    "k_lin_only": k_lin_only,
                    "q_demean": q_demean,
                    "k_demean": k_demean,
                    "q_rms_med": q_rms_med,
                    "k_rms_med": k_rms_med,
                },
            }
        raise AssertionError

    def get_rope_cos_sin(self, T: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Get exact (1, T, d_rot) fp32 cos, sin from the model's own rotary_emb module."""
        pos_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0)
        dummy = torch.zeros((1, 1, T, self.d_head), device=device, dtype=torch.float32)
        cos, sin = self.rotary_emb(dummy, pos_ids)
        return cos.float(), sin.float()


# ---------------------------------------------------------------------------
# Exact Metric Computations
# ---------------------------------------------------------------------------

def compute_input_handle_metrics(
    x_in: torch.Tensor,
    u_nobias: torch.Tensor,
    beta: torch.Tensor,
    h0: torch.Tensor,
    embed_weight: torch.Tensor | None,
    has_bos: bool,
) -> dict[str, Any]:
    """Compute ε₀^{int}, unbiased ε̂₀^{int}, closed 3-way decomposition, and IC-H1 closure."""
    B, T, d = x_in.shape
    x_int = x_in[:, 1:, :] if has_bos else x_in
    u_int = u_nobias[:, 1:, :] if has_bos else u_nobias
    h_int = h0[:, 1:, :].float() if has_bos else h0.float()

    E_int = float(x_int.pow(2).sum(dim=-1).mean().item())
    E_all = float(x_in.pow(2).sum(dim=-1).mean().item())

    # Plug-in interior handle share
    mu_int = x_int.mean(dim=(0, 1))
    eps0_int_plugin = float(mu_int.pow(2).sum().item()) / max(E_int, 1e-30)

    # Unbiased cross-passage U-statistic estimator (zero 1/B & autocorrelation bias)
    x_seq_means = x_int.mean(dim=1)  # (B, d)
    sum_m = x_seq_means.sum(dim=0)
    sum_sq = x_seq_means.pow(2).sum().item()
    cross_dot = (float(sum_m.pow(2).sum().item()) - sum_sq) / max(B * (B - 1), 1)
    eps0_int_unbiased = cross_dot / max(E_int, 1e-30)

    # Exact closed 3-term interior split: x_in = u_nobias + beta
    mu_u = u_int.mean(dim=(0, 1))
    mu_u_sq = float(mu_u.pow(2).sum().item())
    beta_sq = float(beta.pow(2).sum().item())
    cross_ub = float(2.0 * (mu_u * beta).sum().item())
    s_emb_int = mu_u_sq / max(E_int, 1e-30)
    s_bias_int = beta_sq / max(E_int, 1e-30)
    s_cross_int = cross_ub / max(E_int, 1e-30)
    ic_h1_int_err = abs(eps0_int_plugin - (s_emb_int + s_bias_int + s_cross_int))

    f_bias = beta_sq / max(mu_u_sq + beta_sq, 1e-30)
    cos_ub = float((mu_u * beta).sum().item() / (math.sqrt(mu_u_sq * beta_sq) + 1e-30)) if beta_sq > 0 else 0.0

    # Raw pre-norm embedding mean share (corpus & unweighted full vocab)
    E_raw = float(h_int.pow(2).sum(dim=-1).mean().item())
    mu_raw = h_int.mean(dim=(0, 1))
    eps_raw_emb_corpus = float(mu_raw.pow(2).sum().item()) / max(E_raw, 1e-30)
    eps_raw_emb_vocab = None
    if embed_weight is not None:
        ew = embed_weight.detach().float()
        E_v = float(ew.pow(2).sum(dim=-1).mean().item())
        mu_v = ew.mean(dim=0)
        eps_raw_emb_vocab = float(mu_v.pow(2).sum().item()) / max(E_v, 1e-30)

    # Source 3: <BOS> position (p = 0) and exact all-position partition
    x_bos = x_in[:, 0, :].mean(dim=0)
    x_bos_sq = float(x_bos.pow(2).sum().item())
    r_bos = x_bos_sq / max(E_int, 1e-30)
    s_bos_all = (x_bos_sq / T) / max(E_all, 1e-30)
    s_int_all = ((T - 1) * E_int / (T * max(E_all, 1e-30))) * eps0_int_plugin
    eps0_all_closed = s_int_all + s_bos_all
    # Verify exact all-position partition directly against position-0 + global interior energy
    # (T-1)/T * ||mu_int||^2 + 1/T * ||x_bos||^2 divided by E_all
    eps0_all_direct = (((T - 1) * float(mu_int.pow(2).sum().item()) + x_bos_sq) / T) / max(E_all, 1e-30)
    ic_h1_all_err = abs(eps0_all_closed - eps0_all_direct)

    # Unbiased position-by-position estimator across all p = 0..T-1
    sum_p = x_in.sum(dim=0)  # (T, d)
    sum_sq_p = x_in.pow(2).sum(dim=0)  # (T, d)
    u_pos = ((sum_p.pow(2) - sum_sq_p).sum(dim=-1) / max(B * (B - 1), 1))  # (T,)
    eps0_posall_unbiased = float(u_pos.mean().item()) / max(E_all, 1e-30)
    eps0_posint_unbiased = float(u_pos[1:].mean().item()) / max(E_int, 1e-30) if has_bos else eps0_posall_unbiased

    # Outlier ratios at h0 (pos=0 vs interior)
    h0_abs = h0.float().abs()
    outlier_pos0 = float(h0_abs[:, 0, :].max().item() / (h0_abs[:, 0, :].median().item() + 1e-8))
    outlier_int = float(h0_abs[:, 1:, :].max().item() / (h0_abs[:, 1:, :].median().item() + 1e-8))

    return {
        "E_int": E_int,
        "E_all": E_all,
        "eps0_int_unbiased": eps0_int_unbiased,
        "eps0_int_plugin": eps0_int_plugin,
        "s_emb_int": s_emb_int,
        "s_bias_int": s_bias_int,
        "s_cross_int": s_cross_int,
        "f_bias": f_bias,
        "cos_mu_u_beta": cos_ub,
        "eps_raw_emb_corpus": eps_raw_emb_corpus,
        "eps_raw_emb_vocab": eps_raw_emb_vocab,
        "r_bos": r_bos,
        "s_bos_all": s_bos_all,
        "eps0_all_closed": eps0_all_closed,
        "eps0_posall_unbiased": eps0_posall_unbiased,
        "eps0_posint_unbiased": eps0_posint_unbiased,
        "outlier_pos0_h": outlier_pos0,
        "outlier_interior_h": outlier_int,
        "ic_h1_int_err": ic_h1_int_err,
        "ic_h1_all_err": ic_h1_all_err,
    }


def analytic_handle_lag_curve(
    q_bar: torch.Tensor,
    k_bar: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scaling: float,
    max_lag: int = 31,
) -> torch.Tensor:
    """Compute exact s_handle(h, Δ) = scaling * q_bar_h^T R(Δ) k_bar_h for Δ = 1..max_lag.

    Uses the model's exact (cos, sin) at query pos = max_lag and key pos = max_lag - Δ,
    guaranteeing exact sign and rotary_dim parity with HF apply_rotary_pos_emb.
    Returns tensor of shape (H, max_lag) for Δ = 1..max_lag (rotary dims only, since non-rotary
    contribution is constant in Δ and vanishes upon lag centering).
    """
    H, dh = q_bar.shape
    d_rot = cos.shape[-1]
    # Prepare (1, H, max_lag + 1, d_rot)
    q_b = q_bar[:, :d_rot].view(1, H, 1, d_rot).expand(1, H, max_lag + 1, d_rot).contiguous()
    k_b = k_bar[:, :d_rot].view(1, H, 1, d_rot).expand(1, H, max_lag + 1, d_rot).contiguous()
    cos_sub = cos[:, : max_lag + 1, :]
    sin_sub = sin[:, : max_lag + 1, :]
    q_rot, k_rot = apply_rope_exact(q_b, k_b, cos_sub, sin_sub)
    # Query at pos = max_lag; keys at pos = max_lag - 1, ..., 0 correspond to Δ = 1, ..., max_lag
    q_anchor = q_rot[0, :, max_lag, :]  # (H, d_rot)
    k_lags = torch.flip(k_rot[0, :, :max_lag, :], dims=[1])  # (H, max_lag, d_rot), index 0 => Δ=1
    s_handle = scaling * torch.einsum("hd,hld->hl", q_anchor, k_lags)
    return s_handle  # (H, max_lag)


def compute_qk_and_attention_metrics(
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scaling: float,
    d_rot: int,
    has_bos: bool,
    compute_ic_h6: bool = False,
) -> dict[str, Any]:
    """Compute exact scaled attention scores, attention weights, H(t), S_h, KL decomposition, and IC-H6."""
    B, H, T, dh = q_pre.shape
    q_rot, k_rot = apply_rope_exact(q_pre, k_pre, cos, sin)
    # Scaled attention logits: (B, H, T, T)
    scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * scaling

    # Causal softmax attention weights
    causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=scores.device), diagonal=1)
    scores_masked = scores.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
    attn = torch.softmax(scores_masked, dim=-1)  # (B, H, T, T)

    # 1. Pre-RoPE Q, K interior constant energy share (unbiased cross-passage, rotary vs non-rotary)
    q_int = q_pre[:, :, 1:, :] if has_bos else q_pre
    k_int = k_pre[:, :, 1:, :] if has_bos else k_pre

    def _unbiased_share(z: torch.Tensor) -> float:
        # z: (B, H, T_int, dim)
        if z.shape[-1] == 0:
            return 0.0
        E = float(z.pow(2).sum(dim=-1).mean().item())
        zm = z.mean(dim=2)  # (B, H, dim)
        sm = zm.sum(dim=0)
        sq = zm.pow(2).sum(dim=0)
        u = float(((sm.pow(2) - sq).sum(dim=-1) / max(B * (B - 1), 1)).mean().item())
        return u / max(E, 1e-30)

    eps_q_all = _unbiased_share(q_int)
    eps_k_all = _unbiased_share(k_int)
    eps_q_rot = _unbiased_share(q_int[..., :d_rot])
    eps_k_rot = _unbiased_share(k_int[..., :d_rot])
    eps_q_nonrot = _unbiased_share(q_int[..., d_rot:]) if d_rot < dh else 0.0
    eps_k_nonrot = _unbiased_share(k_int[..., d_rot:]) if d_rot < dh else 0.0

    # 2. Lag-profile scores over Δ = 1..31 using queries t in [32, T-1] (80 queries per seq at T=112)
    max_lag = 31
    t_start = 32
    n_q_lag = T - t_start
    t_idx = torch.arange(t_start, T, device=scores.device)
    lag_scores_seq = torch.empty((B, H, max_lag), dtype=torch.float32)
    for lag in range(1, max_lag + 1):
        # scores[:, :, t, t - lag]
        lag_scores_seq[:, :, lag - 1] = scores[:, :, t_idx, t_idx - lag].mean(dim=-1)

    # Center each sequence's lag curve over Δ = 1..31 (removes Δ-independent unrotated C_nr)
    lag_centered_seq = lag_scores_seq - lag_scores_seq.mean(dim=-1, keepdim=True)  # (B, H, 31)
    s_emp_centered = lag_centered_seq.mean(dim=0)  # (H, 31)
    se_emp = lag_centered_seq.std(dim=0, unbiased=True) / math.sqrt(B)  # (H, 31)

    # Analytic Q/K handle curve from interior means q_bar, k_bar
    q_bar = q_int.mean(dim=(0, 2))  # (H, dh)
    k_bar = k_int.mean(dim=(0, 2))  # (H, dh)
    s_handle_raw = analytic_handle_lag_curve(q_bar, k_bar, cos, sin, scaling, max_lag=max_lag)  # (H, 31)
    s_handle_centered = s_handle_raw - s_handle_raw.mean(dim=-1, keepdim=True)

    # H_h(t) = Var_Δ(s_handle) and S_h(t) = sum_h Var_Δ(s_handle) / sum_h Var_Δ(s_emp)
    var_handle_h = s_handle_centered.pow(2).mean(dim=-1)  # (H,)
    var_emp_h = s_emp_centered.pow(2).mean(dim=-1)  # (H,)
    noise_var_h = se_emp.pow(2).mean(dim=-1)  # (H,)
    var_emp_debiased_h = (var_emp_h - noise_var_h).clamp_min(1e-8)
    var_resid_h = (s_emp_centered - s_handle_centered).pow(2).mean(dim=-1)

    H_mean = float(var_handle_h.mean().item())
    H_max = float(var_handle_h.max().item())
    sum_var_handle = float(var_handle_h.sum().item())
    sum_var_emp = float(var_emp_h.sum().item())
    sum_var_emp_deb = float(var_emp_debiased_h.sum().item())
    sum_var_resid = float(var_resid_h.sum().item())

    S_h = sum_var_handle / max(sum_var_emp, 1e-12)
    S_h_debiased = sum_var_handle / max(sum_var_emp_deb, 1e-12)
    R2_handle = 1.0 - (sum_var_resid / max(sum_var_emp, 1e-12))

    # Head-averaged cosine and per-head median S_h on active heads (var_emp >= 0.05)
    cos_h = (s_handle_centered * s_emp_centered).sum(dim=-1) / (
        s_handle_centered.norm(dim=-1) * s_emp_centered.norm(dim=-1) + 1e-12
    )
    active_mask = var_emp_h >= 0.05
    if bool(active_mask.any()):
        S_h_active_med = float((var_handle_h[active_mask] / var_emp_h[active_mask]).median().item())
        cos_active_mean = float(cos_h[active_mask].mean().item())
    else:
        S_h_active_med = None
        cos_active_mean = float(cos_h.mean().item())

    # IC-H6 (only evaluated on D_rand_bos per spec v0.2.1 §5)
    ic_h6 = None
    if compute_ic_h6:
        diff = s_emp_centered - s_handle_centered  # (H, 31)
        chi2_vals = ((diff / (se_emp + 1e-12)).pow(2)).sum(dim=-1).cpu().numpy()  # (H,)
        p_vals = [float(scipy_chi2.sf(float(c), df=max_lag - 1)) for c in chi2_vals]
        bonf_alpha = 0.001 / H
        chi2_pass = all(p >= bonf_alpha for p in p_vals)

        sig_std = s_handle_centered.std(dim=-1, unbiased=False)  # (H,)
        mean_se = se_emp.mean(dim=-1)  # (H,)
        high_snr_mask = (sig_std >= 10.0 * mean_se) & (sig_std > 1e-6)
        r_vals = []
        high_snr_r = []
        for hi in range(H):
            a_v = s_emp_centered[hi]
            b_v = s_handle_centered[hi]
            r = float((a_v * b_v).sum().item() / (a_v.norm().item() * b_v.norm().item() + 1e-12))
            r_vals.append(r)
            if bool(high_snr_mask[hi]):
                high_snr_r.append(r)
        r_pass = all(r >= 0.98 for r in high_snr_r)
        ic_h6 = {
            "pass": bool(chi2_pass and r_pass),
            "chi2_pass": bool(chi2_pass),
            "high_snr_r_pass": bool(r_pass),
            "bonf_alpha": bonf_alpha,
            "min_p_chi2": min(p_vals),
            "max_chi2_df30": float(np.max(chi2_vals)),
            "median_chi2_df30": float(np.median(chi2_vals)),
            "n_high_snr_heads": len(high_snr_r),
            "min_high_snr_r": min(high_snr_r) if high_snr_r else None,
            "per_head_chi2": [round(float(x), 3) for x in chi2_vals],
            "per_head_p": [float(f"{p:.4e}") for p in p_vals],
            "per_head_sig_over_se": [round(float(sig_std[i] / (mean_se[i] + 1e-12)), 2) for i in range(H)],
            "per_head_r": [round(r, 4) for r in r_vals],
        }

    # 3. Attention KL Pythagorean decomposition over interior queries t in [16, T-1]
    q_lo = 16
    k_lo = 1 if has_bos else 0
    I_tot_h = torch.zeros(H, dtype=torch.float64)
    I_pos_h = torch.zeros(H, dtype=torch.float64)
    I_con_h = torch.zeros(H, dtype=torch.float64)
    # Also unbiased pre-softmax logit positional variance share (relay continuity)
    logit_tot_sum = 0.0
    logit_pos_unb_sum = 0.0
    # Offset-band accumulators & 0..31 offset profile (renormalized non-BOS & raw)
    offset_prof = torch.zeros((H, 32), dtype=torch.float64)
    offset_cnt = torch.zeros(32, dtype=torch.float64)
    self_sum = prev1_sum = loc14_sum = mid515_sum = far16_sum = 0.0
    bos_head_sum = torch.zeros(H, dtype=torch.float64)

    n_queries = T - q_lo
    for t in range(q_lo, T):
        a_row_raw = attn[:, :, t, : t + 1]  # (B, H, t+1)
        if has_bos:
            bos_head_sum += a_row_raw[:, :, 0].double().mean(dim=0)
        a_sub = a_row_raw[:, :, k_lo : t + 1].double()  # (B, H, n_k)
        n_k = a_sub.shape[-1]
        denom_sub = a_sub.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        a_tilde = a_sub / denom_sub  # (B, H, n_k)
        a_bar = a_tilde.mean(dim=0)  # (H, n_k)

        log_nk = math.log(n_k)
        # KL(p || U) = log(n_k) + sum p log p
        kl_tot = log_nk + (a_tilde * torch.log(a_tilde.clamp_min(1e-12))).sum(dim=-1).mean(dim=0)
        kl_pos = log_nk + (a_bar * torch.log(a_bar.clamp_min(1e-12))).sum(dim=-1)
        kl_con = (a_tilde * (torch.log(a_tilde.clamp_min(1e-12)) - torch.log(a_bar.clamp_min(1e-12)).unsqueeze(0))).sum(dim=-1).mean(dim=0)
        I_tot_h += kl_tot
        I_pos_h += kl_pos
        I_con_h += kl_con

        # Unbiased cross-passage pre-softmax logit positional variance over k in [k_lo, t]
        s_sub = scores[:, :, t, k_lo : t + 1].double()  # (B, H, n_k)
        s_rowc = s_sub - s_sub.mean(dim=-1, keepdim=True)  # remove per-query shift
        tot_v = float(s_rowc.pow(2).mean().item())
        sm_r = s_rowc.sum(dim=0)  # (H, n_k)
        sq_r = s_rowc.pow(2).sum(dim=0)
        pos_v_unb = float(((sm_r.pow(2) - sq_r) / max(B * (B - 1), 1)).mean().item())
        logit_tot_sum += tot_v
        logit_pos_unb_sum += pos_v_unb

        # Offset bands on renormalized non-BOS attention (keys k in [k_lo..t], lag d = t - k)
        # Index from end: lag d corresponds to key index n_k - 1 - d
        self_sum += float(a_tilde[:, :, -1].mean().item())
        prev1_sum += float(a_tilde[:, :, -2].mean().item())
        loc14_sum += float(a_tilde[:, :, -5:-1].sum(dim=-1).mean().item())
        mid515_sum += float(a_tilde[:, :, max(0, n_k - 16) : n_k - 5].sum(dim=-1).mean().item())
        if n_k > 16:
            far16_sum += float(a_tilde[:, :, : n_k - 16].sum(dim=-1).mean().item())
        max_d_here = min(31, n_k - 1)
        for d_off in range(max_d_here + 1):
            offset_prof[:, d_off] += a_bar[:, n_k - 1 - d_off]
            offset_cnt[d_off] += 1.0

    I_tot_h /= n_queries
    I_pos_h /= n_queries
    I_con_h /= n_queries
    ic_h3_max_err = float((I_tot_h - (I_pos_h + I_con_h)).abs().max().item())

    offset_prof = offset_prof / offset_cnt.clamp_min(1.0).unsqueeze(0)  # (H, 32)
    bos_head = (bos_head_sum / n_queries).cpu().numpy() if has_bos else np.zeros(H)

    return {
        "attn_4seq": attn[:4].detach(),  # used for IC-H2 verification
        "offset_prof_0_31": offset_prof.cpu().numpy(),  # (H, 32) for real-vs-rand corr
        "eps_q_all": eps_q_all,
        "eps_k_all": eps_k_all,
        "eps_q_rot": eps_q_rot,
        "eps_k_rot": eps_k_rot,
        "eps_q_nonrot": eps_q_nonrot,
        "eps_k_nonrot": eps_k_nonrot,
        "H_mean": H_mean,
        "H_max": H_max,
        "H_per_head": [round(float(x), 6) for x in var_handle_h.tolist()],
        "var_emp_mean": float(var_emp_h.mean().item()),
        "S_h": S_h,
        "S_h_debiased": S_h_debiased,
        "S_h_active_med": S_h_active_med,
        "R2_handle": R2_handle,
        "cos_handle_real_mean": cos_active_mean,
        "I_total_nonbos_l0": float(I_tot_h.mean().item()),
        "I_pos_nonbos_l0": float(I_pos_h.mean().item()),
        "I_pos_nonbos_l0_max": float(I_pos_h.max().item()),
        "I_content_nonbos_l0": float(I_con_h.mean().item()),
        "pos_kl_share_nonbos_l0": float(I_pos_h.sum().item() / max(I_tot_h.sum().item(), 1e-12)),
        "pos_logit_share_nonbos_l0": float(logit_pos_unb_sum / max(logit_tot_sum, 1e-12)),
        "frac_heads_Ipos_ge05": float((I_pos_h >= 0.5).double().mean().item()),
        "self_l0": self_sum / n_queries,
        "prev1_l0": prev1_sum / n_queries,
        "local_1_4_l0": loc14_sum / n_queries,
        "mid_5_15_l0": mid515_sum / n_queries,
        "far_16plus_l0": far16_sum / n_queries,
        "bos_attn_l0_mean": float(np.mean(bos_head)),
        "bos_attn_l0_max": float(np.max(bos_head)),
        "bos_head_frac_l0_gt03": float(np.mean(bos_head > 0.30)),
        "bos_head_frac_l0_gt05": float(np.mean(bos_head > 0.50)),
        "ic_h3_max_err": ic_h3_max_err,
        "ic_h6": ic_h6,
    }


def tokenize_passages(tokenizer: Any, passages: list[str], sep_id: int | None, seq_len: int) -> torch.Tensor:
    rows: list[list[int]] = []
    for text in passages:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if sep_id is not None:
            ids = [sep_id] + ids
        if len(ids) < seq_len:
            raise RuntimeError(f"Passage tokenized to {len(ids)} < {seq_len} (unexpected wrapping!)")
        rows.append(ids[:seq_len])
    return torch.tensor(rows, dtype=torch.long)


# ---------------------------------------------------------------------------
# Full Single-Checkpoint Scan
# ---------------------------------------------------------------------------

@torch.no_grad()
def scan_one_checkpoint(model_id: str, revision: str, threads: int = 8) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.set_num_threads(threads)
    hashes = verify_input_hashes()

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    # Load in fp32 on CPU for exact numerical verification (no bf16 rounding noise in IC-H1/H2/H6)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    t_load = time.perf_counter() - t0

    adapter = HandleAdapter(model)
    mtype = adapter.model_type
    sep_id, lo, hi = hpi.D_RAND_VOCAB_RANGES[mtype]

    # Verify special-token disjointness on live tokenizer
    spec_overlap = [x for x in tokenizer.all_special_ids if lo <= x <= hi]
    if spec_overlap:
        raise RuntimeError(f"Special token overlap with D_rand range [{lo}, {hi}]: {spec_overlap}")

    # Build all 4 frozen batches
    T = hpi.SEQ_LEN
    batches: dict[str, tuple[torch.Tensor, bool]] = {
        "D_core_bos": (tokenize_passages(tokenizer, hpi.CORE_PASSAGES, sep_id, T), True),
        "D_core_nobos": (tokenize_passages(tokenizer, hpi.CORE_PASSAGES, None, T), False),
        "D_alt_bos": (tokenize_passages(tokenizer, hpi.ALT_PASSAGES, sep_id, T), True),
        "D_rand_bos": (torch.tensor(hpi.generate_d_rand_bos(mtype, hpi.D_RAND_N_SEQS, T), dtype=torch.long), True),
    }

    cos_full, sin_full = adapter.get_rope_cos_sin(T, device=torch.device("cpu"))
    embed_w = adapter.embed.weight

    batch_results: dict[str, Any] = {}
    prof_store: dict[str, np.ndarray] = {}
    attn4_core: torch.Tensor | None = None

    for bname, (ids, has_bos) in batches.items():
        h0 = adapter.embed(ids)  # (B, T, d)
        l0_inp = adapter.get_attn_input_and_components(h0, layer_idx=0)
        inp_m = compute_input_handle_metrics(
            l0_inp["x_in"], l0_inp["u_nobias"], l0_inp["beta"], h0, embed_w if bname == "D_core_bos" else None, has_bos
        )
        qk_bundle = adapter.compute_l0_pre_rope_qk(h0, l0_inp["x_in"], l0_inp["u_nobias"], l0_inp["beta"])
        qk_m = compute_qk_and_attention_metrics(
            qk_bundle["q"],
            qk_bundle["k"],
            cos_full,
            sin_full,
            adapter.scaling,
            qk_bundle["d_rot"],
            has_bos=has_bos,
            compute_ic_h6=(bname == "D_rand_bos"),
        )
        if bname == "D_core_bos":
            attn4_core = qk_m.pop("attn_4seq")
        else:
            qk_m.pop("attn_4seq")
        prof_store[bname] = qk_m.pop("offset_prof_0_31")

        # Architecture-specific Q/K handle source attributions (on D_core_bos and D_alt_bos)
        source_attr: dict[str, Any] = {}
        if bname in ("D_core_bos", "D_alt_bos"):
            if "pythia_split" in qk_bundle:
                ps = qk_bundle["pythia_split"]
                q_bar_actual = qk_bundle["q"][:, :, 1:, :].mean(dim=(0, 2))
                k_bar_actual = qk_bundle["k"][:, :, 1:, :].mean(dim=(0, 2))
                q_sum = ps["q_bar_emb"] + ps["q_bar_lnbias"] + ps["q_bar_qkvbias"]
                k_sum = ps["k_bar_emb"] + ps["k_bar_lnbias"] + ps["k_bar_qkvbias"]
                vec_closure_abs_err = float(
                    max((q_bar_actual - q_sum).abs().max().item(), (k_bar_actual - k_sum).abs().max().item())
                )
                vec_scale = float(max(q_bar_actual.abs().max().item(), k_bar_actual.abs().max().item(), 1.0))
                vec_closure_rel_err = vec_closure_abs_err / vec_scale
                # Single-source counterfactual H(t)
                def _H_from(qb: torch.Tensor, kb: torch.Tensor) -> float:
                    sc = analytic_handle_lag_curve(qb, kb, cos_full, sin_full, adapter.scaling)
                    sc = sc - sc.mean(dim=-1, keepdim=True)
                    return float(sc.pow(2).mean(dim=-1).mean().item())

                source_attr = {
                    "type": "pythia_3way_linear",
                    "vec_closure_abs_err": vec_closure_abs_err,
                    "vec_closure_rel_err": vec_closure_rel_err,
                    "q_rot_norm_sq_emb": float(ps["q_bar_emb"][:, : qk_bundle["d_rot"]].pow(2).sum().item()),
                    "q_rot_norm_sq_lnbias": float(ps["q_bar_lnbias"][:, : qk_bundle["d_rot"]].pow(2).sum().item()),
                    "q_rot_norm_sq_qkvbias": float(ps["q_bar_qkvbias"][:, : qk_bundle["d_rot"]].pow(2).sum().item()),
                    "k_rot_norm_sq_emb": float(ps["k_bar_emb"][:, : qk_bundle["d_rot"]].pow(2).sum().item()),
                    "k_rot_norm_sq_lnbias": float(ps["k_bar_lnbias"][:, : qk_bundle["d_rot"]].pow(2).sum().item()),
                    "k_rot_norm_sq_qkvbias": float(ps["k_bar_qkvbias"][:, : qk_bundle["d_rot"]].pow(2).sum().item()),
                    "H_emb_only": _H_from(ps["q_bar_emb"], ps["k_bar_emb"]),
                    "H_lnbias_only": _H_from(ps["q_bar_lnbias"], ps["k_bar_lnbias"]),
                    "H_qkvbias_only": _H_from(ps["q_bar_qkvbias"], ps["k_bar_qkvbias"]),
                    "H_ln_plus_qkv_bias": _H_from(
                        ps["q_bar_lnbias"] + ps["q_bar_qkvbias"], ps["k_bar_lnbias"] + ps["k_bar_qkvbias"]
                    ),
                }
            elif "olmo2_split" in qk_bundle:
                os_ = qk_bundle["olmo2_split"]

                def _H_from_qk(qt: torch.Tensor, kt: torch.Tensor) -> float:
                    qb = qt[:, :, 1:, :].mean(dim=(0, 2))
                    kb = kt[:, :, 1:, :].mean(dim=(0, 2))
                    sc = analytic_handle_lag_curve(qb, kb, cos_full, sin_full, adapter.scaling)
                    sc = sc - sc.mean(dim=-1, keepdim=True)
                    return float(sc.pow(2).mean(dim=-1).mean().item())

                def _unb_share_qk(qt: torch.Tensor) -> float:
                    zi = qt[:, :, 1:, :]
                    E = float(zi.pow(2).sum(dim=-1).mean().item())
                    zm = zi.mean(dim=2)
                    sm = zm.sum(dim=0)
                    sq = zm.pow(2).sum(dim=0)
                    return float(((sm.pow(2) - sq).sum(dim=-1) / max(zi.shape[0] * (zi.shape[0] - 1), 1)).mean().item()) / max(E, 1e-30)

                source_attr = {
                    "type": "olmo2_nonadditive_counterfactuals",
                    "note": "H_lin_only and H_demean are non-additive counterfactuals",
                    "H_full": qk_m["H_mean"],
                    "H_lin_only": _H_from_qk(os_["q_lin_only"], os_["k_lin_only"]),
                    "H_demean": _H_from_qk(os_["q_demean"], os_["k_demean"]),
                    "eps_q_pre_norm": _unb_share_qk(os_["q_pre_heads"]),
                    "eps_k_pre_norm": _unb_share_qk(os_["k_pre_heads"]),
                    "eps_q_post_norm": qk_m["eps_q_all"],
                    "eps_k_post_norm": qk_m["eps_k_all"],
                    "q_rms_med": os_["q_rms_med"],
                    "k_rms_med": os_["k_rms_med"],
                }
            else:
                source_attr = {"type": "olmo1_linear_no_bias", "clip_qkv": qk_bundle.get("clip_qkv")}

        batch_results[bname] = {
            "input_handle": inp_m,
            "qk_and_attn": qk_m,
            "source_attr": source_attr,
        }

    # Profile correlation between real text and IID random tokens on offsets d = 0..31
    def _prof_corr(a: np.ndarray, b: np.ndarray) -> float:
        af = a.reshape(-1)
        bf = b.reshape(-1)
        af = af - af.mean()
        bf = bf - bf.mean()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    corr_core_rand = _prof_corr(prof_store["D_core_bos"], prof_store["D_rand_bos"])
    corr_alt_rand = _prof_corr(prof_store["D_alt_bos"], prof_store["D_rand_bos"])
    corr_core_alt = _prof_corr(prof_store["D_core_bos"], prof_store["D_alt_bos"])

    # Full-model forward pass on 16 sequences of D_core_bos for:
    # (a) IC-H2 verification (first 4 seqs vs HF internal attns[0]),
    # (b) Secondary context: Layer-1 input ε̂₁^{int}, bos_attn_l1_mean, bos_attn_deep_mean (l >= 2), h1 outliers.
    core_ids = batches["D_core_bos"][0]
    sub16 = core_ids[:16]
    h1_buf: list[torch.Tensor] = []

    def _cap_h1(_mod, args, _out):
        h1_buf.append(args[0].detach())

    hook_l1 = adapter.layers[1].register_forward_hook(_cap_h1)
    try:
        out_full = model(input_ids=sub16, use_cache=False, output_attentions=True)
    finally:
        hook_l1.remove()

    hf_attn0_4 = out_full.attentions[0][:4].float()
    assert attn4_core is not None
    ic_h2_max_abs_err = float((hf_attn0_4 - attn4_core).abs().max().item())

    # Secondary context: Layer-1 input handle & multi-layer BOS attention
    h1_16 = h1_buf[0]
    l1_inp = adapter.get_attn_input_and_components(h1_16, layer_idx=1)
    l1_m = compute_input_handle_metrics(
        l1_inp["x_in"], l1_inp["u_nobias"], l1_inp["beta"], h1_16, None, has_bos=True
    )
    bos_by_layer = [float(a.float()[:, :, 16:, 0].mean().item()) for a in out_full.attentions]
    secondary_context = {
        "eps1_int_unbiased": l1_m["eps0_int_unbiased"],
        "eps1_int_plugin": l1_m["eps0_int_plugin"],
        "l1_s_emb_int": l1_m["s_emb_int"],
        "l1_s_bias_int": l1_m["s_bias_int"],
        "l1_r_bos": l1_m["r_bos"],
        "outlier_pos0_h1": l1_m["outlier_pos0_h"],
        "outlier_interior_h1": l1_m["outlier_interior_h"],
        "bos_attn_l0_mean_16seq": bos_by_layer[0],
        "bos_attn_l1_mean_16seq": bos_by_layer[1],
        "bos_attn_deep_mean_16seq": float(np.mean(bos_by_layer[2:])) if len(bos_by_layer) > 2 else None,
        "bos_attn_by_layer_16seq": [round(x, 5) for x in bos_by_layer],
    }

    # IC-H4: Determinism check (repeat D_core_bos Layer-0 forward pass) + synthetic zero-mean Gaussian U-stat check
    h0_rep = adapter.embed(core_ids)
    l0_rep = adapter.get_attn_input_and_components(h0_rep, layer_idx=0)
    inp_rep = compute_input_handle_metrics(l0_rep["x_in"], l0_rep["u_nobias"], l0_rep["beta"], h0_rep, None, True)
    ic_h4_det_diff = abs(inp_rep["eps0_int_unbiased"] - batch_results["D_core_bos"]["input_handle"]["eps0_int_unbiased"])

    g_rng = torch.Generator().manual_seed(20261215)
    z_null = torch.randn((32, T, adapter.d_model), generator=g_rng, dtype=torch.float32)
    z_seq_m = z_null[:, 1:, :].mean(dim=1)
    z_E = float(z_null[:, 1:, :].pow(2).sum(dim=-1).mean().item())
    ic_h4_null_eps = float(((z_seq_m.sum(dim=0).pow(2).sum() - z_seq_m.pow(2).sum()) / (32 * 31)).item()) / z_E

    # Assemble IC-H1..H6 summary
    ic_h1_max_err = max(
        max(v["input_handle"]["ic_h1_int_err"], v["input_handle"]["ic_h1_all_err"])
        for v in batch_results.values()
    )
    pythia_vec_err = batch_results["D_core_bos"]["source_attr"].get("vec_closure_rel_err", 0.0)
    ic_h1_max_err = max(ic_h1_max_err, pythia_vec_err)
    ic_h3_max_err = max(v["qk_and_attn"]["ic_h3_max_err"] for v in batch_results.values())
    ic_h6 = batch_results["D_rand_bos"]["qk_and_attn"]["ic_h6"]

    c_inp = batch_results["D_core_bos"]["input_handle"]
    a_inp = batch_results["D_alt_bos"]["input_handle"]
    c_qk = batch_results["D_core_bos"]["qk_and_attn"]
    a_qk = batch_results["D_alt_bos"]["qk_and_attn"]

    ic_h5 = {
        "diff_eps0_int_unbiased": abs(c_inp["eps0_int_unbiased"] - a_inp["eps0_int_unbiased"]),
        "diff_H_mean": abs(c_qk["H_mean"] - a_qk["H_mean"]),
        "diff_S_h": abs(c_qk["S_h"] - a_qk["S_h"]),
        "diff_I_pos_nonbos_l0": abs(c_qk["I_pos_nonbos_l0"] - a_qk["I_pos_nonbos_l0"]),
        "corr_core_alt_offset_prof": corr_core_alt,
    }

    ic_summary = {
        "IC_H1_max_closure_err": ic_h1_max_err,
        "IC_H1_pass": bool(ic_h1_max_err < 1e-6),
        "IC_H2_hf_attn0_max_abs_err": ic_h2_max_abs_err,
        "IC_H2_pass": bool(ic_h2_max_abs_err < 1e-4),
        "IC_H3_kl_pythagorean_max_err": ic_h3_max_err,
        "IC_H3_pass": bool(ic_h3_max_err < 1e-5),
        "IC_H4_determinism_diff": ic_h4_det_diff,
        "IC_H4_gaussian_null_eps": ic_h4_null_eps,
        "IC_H4_pass": bool(ic_h4_det_diff == 0.0 and abs(ic_h4_null_eps) < 0.002),
        "IC_H5_dual_corpus": ic_h5,
        "IC_H6_rand_rope_identity": ic_h6,
        "IC_H6_pass": bool(ic_h6 is not None and ic_h6["pass"]),
    }
    ic_summary["all_pass"] = bool(
        ic_summary["IC_H1_pass"]
        and ic_summary["IC_H2_pass"]
        and ic_summary["IC_H3_pass"]
        and ic_summary["IC_H4_pass"]
        and ic_summary["IC_H6_pass"]
    )

    wall_total = time.perf_counter() - t0
    result = {
        "spec_version": "v0.2.1",
        "model_id": model_id,
        "revision": revision,
        "model_type": mtype,
        "n_layers": adapter.n_layers,
        "d_model": adapter.d_model,
        "n_heads": adapter.n_heads,
        "d_head": adapter.d_head,
        "seq_len": T,
        "sep_id": sep_id,
        "input_hashes": hashes,
        "timing_s": {"load": round(t_load, 2), "total": round(wall_total, 2)},
        "ic": ic_summary,
        "profile_correlations": {
            "corr_core_rand_0_31": corr_core_rand,
            "corr_alt_rand_0_31": corr_alt_rand,
            "corr_core_alt_0_31": corr_core_alt,
        },
        "batches": batch_results,
        "secondary_context": secondary_context,
    }

    del model, out_full
    gc.collect()
    return result


# ---------------------------------------------------------------------------
# Multi-Worker NUMA-Aware Orchestrator (Disk-Evicting HF Cache)
# ---------------------------------------------------------------------------

def out_json_path(out_dir: Path, model_id: str, revision: str) -> Path:
    slug = model_id.replace("/", "__")
    return out_dir / slug / f"{slug}__{revision}.json"


def is_done(out_dir: Path, model_id: str, revision: str) -> bool:
    p = out_json_path(out_dir, model_id, revision)
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text())
        return bool(d.get("ic", {}).get("all_pass", False))
    except Exception:
        return False


def run_worker_job(
    worker_id: int,
    model_id: str,
    revision: str,
    out_dir: Path,
    *,
    python_exe: str,
    threads: int,
    numa_cores: str | None,
    cache_root: Path,
    max_retries: int = 3,
) -> dict[str, Any]:
    if is_done(out_dir, model_id, revision):
        return {"model": model_id, "revision": revision, "status": "skipped", "wall_s": 0.0}

    t0 = time.perf_counter()
    last_err = ""
    for attempt in range(1, max_retries + 1):
        tmp_cache = cache_root / f"hf_h_w{worker_id}_{os.getpid()}_{int(time.time()*1000)}"
        tmp_cache.mkdir(parents=True, exist_ok=True)
        try:
            env = os.environ.copy()
            env["HF_HOME"] = str(tmp_cache)
            env["OMP_NUM_THREADS"] = str(threads)
            env["MKL_NUM_THREADS"] = str(threads)
            env["OPENBLAS_NUM_THREADS"] = str(threads)
            env["TOKENIZERS_PARALLELISM"] = "false"

            cmd = [
                python_exe,
                str(Path(__file__).resolve()),
                "--model", model_id,
                "--revision", revision,
                "--out-dir", str(out_dir),
                "--threads", str(threads),
            ]
            if numa_cores and shutil.which("taskset"):
                cmd = ["taskset", "-c", numa_cores] + cmd

            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
            if res.returncode == 0 and is_done(out_dir, model_id, revision):
                return {
                    "model": model_id,
                    "revision": revision,
                    "status": "ok",
                    "attempt": attempt,
                    "wall_s": round(time.perf_counter() - t0, 2),
                }
            last_err = (res.stderr or res.stdout or f"rc={res.returncode}")[-800:]
        except Exception as e:
            last_err = repr(e)
        finally:
            shutil.rmtree(tmp_cache, ignore_errors=True)
        if attempt < max_retries:
            time.sleep(10 * (2 ** (attempt - 1)))

    return {
        "model": model_id,
        "revision": revision,
        "status": "failed",
        "wall_s": round(time.perf_counter() - t0, 2),
        "error": last_err,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Tycho v3 Stage-1 Route-C Layer-0 Handle Probe")
    ap.add_argument("--model", help="Single HF model ID")
    ap.add_argument("--revision", help="Single HF revision")
    ap.add_argument("--smoke-test", action="store_true", help="Run 4-checkpoint smoke test across all 3 families")
    ap.add_argument("--sweep", action="store_true", help="Run full 314-checkpoint sweep")
    ap.add_argument("--out-dir", default="work/v3_stage1_handle")
    ap.add_argument("--cache-root", default="/tmp/hf_v3_handle")
    ap.add_argument("--threads", type=int, default=22)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=22)
    ap.add_argument("--numa-slices", nargs="*", default=["0-21", "22-43", "44-65", "66-87"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model and args.revision:
        res = scan_one_checkpoint(args.model, args.revision, threads=args.threads)
        p = out_json_path(out_dir, args.model, args.revision)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        ic = res["ic"]
        print(
            f"[handle] {args.model}@{args.revision} | all_pass={ic['all_pass']} "
            f"H1={ic['IC_H1_max_closure_err']:.2e} H2={ic['IC_H2_hf_attn0_max_abs_err']:.2e} "
            f"H3={ic['IC_H3_kl_pythagorean_max_err']:.2e} H4_null={ic['IC_H4_gaussian_null_eps']:.2e} "
            f"H6_pass={ic['IC_H6_pass']} (min_p={ic['IC_H6_rand_rope_identity']['min_p_chi2']:.3e}, "
            f"max_chi2={ic['IC_H6_rand_rope_identity']['max_chi2_df30']:.2f}) | {res['timing_s']['total']}s",
            flush=True,
        )
        return 0 if ic["all_pass"] else 2

    if args.smoke_test or args.sweep:
        jobs = SMOKE_JOBS if args.smoke_test else [(m, r) for m, revs in FULL_SWEEP_MODELS for r in revs]
        pending = [(m, r) for (m, r) in jobs if not is_done(out_dir, m, r)]
        print(f"[orchestrator] mode={'smoke' if args.smoke_test else 'sweep'} total={len(jobs)} pending={len(pending)}", flush=True)
        cache_root = Path(args.cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.jsonl"
        n_workers = min(args.workers, max(1, len(pending)))
        slices = args.numa_slices if args.numa_slices else [None] * n_workers

        failures = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = []
            for idx, (m, r) in enumerate(pending):
                wid = idx % n_workers
                ns = slices[wid] if wid < len(slices) else None
                futs.append(
                    ex.submit(
                        run_worker_job,
                        wid,
                        m,
                        r,
                        out_dir,
                        python_exe=sys.executable,
                        threads=args.threads_per_worker,
                        numa_cores=ns,
                        cache_root=cache_root,
                    )
                )
            for fut in concurrent.futures.as_completed(futs):
                row = fut.result()
                with manifest_path.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(row) + "\n")
                print(f"[done] {row['model']}@{row['revision']} -> {row['status']} ({row['wall_s']}s)", flush=True)
                if row["status"] == "failed":
                    failures += 1
                    print("  ERROR:", row.get("error", ""), flush=True)
        return 0 if failures == 0 else 1

    ap.error("Specify --model + --revision, --smoke-test, or --sweep")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
