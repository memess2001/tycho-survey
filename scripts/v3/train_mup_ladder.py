#!/usr/bin/env python3
"""
Controlled μP Scale-Ladder Trainer for Modern Small LMs (Project Dynamics × Tycho v3).

Implements a clean Pre-RMSNorm + QK-Norm + RoPE + SwiGLU Transformer with exact
Yang et al. (2022) Maximal Update Parameterization (μP) + optional SP control,
built-in automated Coordinate Check (IC-μP1), cosine + linear-annealing LR schedule,
dense compact bf16 checkpoints, and online multi-channel developmental probes:
  - Validation loss decomposed by context length: pos=1 (bigram), 4..8, 32..64, 256..512
  - Synthetic repeated-segment induction/copy emergence probe (accuracy & CE loss)
  - Weight-space norms, Kosson equilibrium ratios, and anchor retention R/cos

Widths (fixed n_layers=12, head_dim=64, d_ff=2.5*d_model -> exact 1:2:4:6 ratio):
  d=128 (~15M), d=256 (~35M, d_base), d=512 (~88M), d=768 (~159M)

μP rules (m = d_model / d_base, AdamW):
  - embed_tokens: init std = σ_base,       lr = η_base,     wd = 0.0
  - RMSNorm γ:    init = 1.0,              lr = η_base,     wd = 0.0
  - Hidden mats:  init std = σ_base / √m,  lr = η_base / m, wd = wd_base * m (indep) or wd_base (const)
    (o_proj & down_proj additionally scaled by 1/√(2*n_layers) constant across widths)
  - lm_head:      init = 0.0,              lr = η_base / m, wd = 0.0
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_short_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Architecture: Pre-RMSNorm + QK-Norm + RoPE + SwiGLU with exact μP / SP modes
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


@dataclass
class MuPConfig:
    param_mode: str = "mup"       # "mup" or "sp"
    wd_mode: str = "indep"        # "indep" (lr*wd=const across width) or "const" (wd=wd_base)
    vocab_size: int = 50257
    n_layers: int = 12
    d_model: int = 256
    d_base: int = 256
    head_dim: int = 64
    ff_mult: float = 2.5          # exact 1:2:4:6 for d=128,256,512,768 -> d_ff=320,640,1280,1920
    seq_len: int = 512
    base_init_std: float = 0.02
    emb_init_std: float = 0.02
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    @property
    def width_mult(self) -> float:
        return float(self.d_model) / float(self.d_base)

    @property
    def n_heads(self) -> int:
        assert self.d_model % self.head_dim == 0
        return self.d_model // self.head_dim

    @property
    def d_ff(self) -> int:
        val = int(round(self.d_model * self.ff_mult))
        assert val % 32 == 0, f"d_ff={val} not divisible by 32"
        return val


class MuPAttention(nn.Module):
    def __init__(self, cfg: MuPConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_norm(self.q_proj(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MuPSwiGLU(nn.Module):
    def __init__(self, cfg: MuPConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MuPBlock(nn.Module):
    def __init__(self, cfg: MuPConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = MuPAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = MuPSwiGLU(cfg)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        record: Optional[Dict[str, list]] = None,
    ) -> torch.Tensor:
        da = self.attn(self.attn_norm(h), cos, sin)
        h_mid = h + da
        dm = self.mlp(self.mlp_norm(h_mid))
        h_out = h_mid + dm
        if record is not None:
            record["da_rms"].append(float(da.float().pow(2).mean().sqrt().item()))
            record["dm_rms"].append(float(dm.float().pow(2).mean().sqrt().item()))
            record["h_rms"].append(float(h_out.float().pow(2).mean().sqrt().item()))
        return h_out


class MuPTransformer(nn.Module):
    def __init__(self, cfg: MuPConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([MuPBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = precompute_rope(cfg.head_dim, cfg.seq_len + 16, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        cfg = self.cfg
        m = cfg.width_mult
        res_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)

        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=cfg.emb_init_std)
        if cfg.param_mode == "mup":
            # Exact Yang et al. (2022) μP initialization:
            # hidden fan_in scales as m -> std = base_init_std / sqrt(m); lm_head = 0
            hid_std = cfg.base_init_std / math.sqrt(m)
            nn.init.zeros_(self.lm_head.weight)
        else:
            # Standard Parameterization (SP): fixed init_std regardless of width
            hid_std = cfg.base_init_std
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=cfg.base_init_std)

        for blk in self.layers:
            for lin in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj, blk.mlp.gate_proj, blk.mlp.up_proj):
                nn.init.normal_(lin.weight, mean=0.0, std=hid_std)
            for lin in (blk.attn.o_proj, blk.mlp.down_proj):
                nn.init.normal_(lin.weight, mean=0.0, std=hid_std * res_scale)

    def forward(self, input_ids: torch.Tensor, record: Optional[Dict[str, list]] = None) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for blk in self.layers:
            h = blk(h, self.rope_cos, self.rope_sin, record=record)
        return self.lm_head(self.final_norm(h))


def build_mup_optimizer(
    model: MuPTransformer,
    base_lr: float,
    base_wd: float,
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    cfg = model.cfg
    m = cfg.width_mult
    if cfg.param_mode == "mup":
        hid_lr_scale = 1.0 / m
        head_lr_scale = 1.0 / m
        hid_wd = (base_wd * m) if cfg.wd_mode == "indep" else base_wd
    else:
        hid_lr_scale = 1.0
        head_lr_scale = 1.0
        hid_wd = base_wd

    emb_params, norm_params, hid_params, head_params = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "embed_tokens.weight":
            emb_params.append(p)
        elif name == "lm_head.weight":
            head_params.append(p)
        elif p.ndim == 1 or "norm" in name:
            norm_params.append(p)
        else:
            hid_params.append(p)

    groups = [
        {"name": "embed", "params": emb_params, "lr_scale": 1.0, "lr": base_lr, "weight_decay": 0.0},
        {"name": "norm", "params": norm_params, "lr_scale": 1.0, "lr": base_lr, "weight_decay": 0.0},
        {"name": "hidden", "params": hid_params, "lr_scale": hid_lr_scale, "lr": base_lr * hid_lr_scale, "weight_decay": hid_wd},
        {"name": "lm_head", "params": head_params, "lr_scale": head_lr_scale, "lr": base_lr * head_lr_scale, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=base_lr, betas=(0.9, 0.95), eps=eps)


def schedule_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    anneal_steps: int,
    peak_lr: float,
    pre_anneal_ratio: float = 0.2,
) -> float:
    """Warmup -> cosine to pre_anneal_ratio*peak_lr -> linear anneal to 0 over last anneal_steps."""
    if step < warmup_steps:
        return peak_lr * float(step + 1) / max(1, warmup_steps)
    anneal_start = total_steps - anneal_steps
    if anneal_steps > 0 and step >= anneal_start:
        prog = min(1.0, float(step - anneal_start) / max(1, anneal_steps))
        return peak_lr * pre_anneal_ratio * (1.0 - prog)
    cos_len = max(1, anneal_start - warmup_steps)
    prog = min(1.0, float(step - warmup_steps) / cos_len)
    return peak_lr * (pre_anneal_ratio + 0.5 * (1.0 - pre_anneal_ratio) * (1.0 + math.cos(math.pi * prog)))


# ---------------------------------------------------------------------------
# Data streams (binary uint16 FineWeb-Edu shards OR synthetic smoke stream)
# ---------------------------------------------------------------------------

class BinaryShardStream:
    def __init__(self, path: Path, seq_len: int, seed: int):
        self.data = np.memmap(str(path), dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.n_seqs = (len(self.data) - 1) // seq_len
        self.rng = np.random.default_rng(seed)
        self.perm = self.rng.permutation(self.n_seqs)
        self.cursor = 0

    def sample_batch(self, batch_size: int) -> torch.Tensor:
        idxs = []
        for _ in range(batch_size):
            if self.cursor >= self.n_seqs:
                self.perm = self.rng.permutation(self.n_seqs)
                self.cursor = 0
            idxs.append(int(self.perm[self.cursor]))
            self.cursor += 1
        arr = np.stack([self.data[i * self.seq_len : (i + 1) * self.seq_len] for i in idxs]).astype(np.int64)
        return torch.from_numpy(arr)

    def state_dict(self) -> dict:
        return {"cursor": self.cursor, "rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, st: dict) -> None:
        self.cursor = int(st["cursor"])
        self.rng.bit_generator.state = st["rng_state"]


class SyntheticStream:
    def __init__(self, vocab_size: int, seq_len: int, seed: int):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> torch.Tensor:
        return torch.from_numpy(self.rng.integers(0, self.vocab_size, size=(batch_size, self.seq_len), dtype=np.int64))


def build_induction_probe(vocab_size: int, seq_len: int = 128, n_seqs: int = 64, seg_len: int = 24, seed: int = 31415) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fixed repeated-segment synthetic sequences [prefix | seg | mid | seg | tail] for tracking induction emergence."""
    rng = np.random.default_rng(seed)
    hi = min(vocab_size - 10, 40000)
    lo = 100 if hi > 200 else 1
    seqs = rng.integers(lo, hi, size=(n_seqs, seq_len), dtype=np.int64)
    mask = np.zeros((n_seqs, seq_len - 1), dtype=bool)  # mask over prediction targets y = seq[:, 1:]
    p1 = min(8, max(1, seq_len // 16))
    p2 = seq_len // 2
    eff_seg = min(seg_len, max(4, (seq_len - p2) - 2), max(4, p2 - p1 - 1))
    for i in range(n_seqs):
        seg = seqs[i, p1 : p1 + eff_seg].copy()
        seqs[i, p2 : p2 + eff_seg] = seg
        # Target positions predicting seg[1..eff_seg-1] at second occurrence (given seg[0..k-1])
        mask[i, p2 : p2 + eff_seg - 1] = True
    return torch.from_numpy(seqs), torch.from_numpy(mask)


# ---------------------------------------------------------------------------
# Built-in Automated μP Coordinate Check (IC-μP1)
# ---------------------------------------------------------------------------

def run_coord_check(
    widths: List[int],
    d_base: int,
    n_layers: int,
    vocab_size: int,
    seq_len: int,
    base_lr: float,
    base_wd: float,
    wd_mode: str,
    steps: int,
    device: torch.device,
    out_path: Optional[Path] = None,
    val_bin: Optional[Path] = None,
) -> dict:
    """Verify Yang et al. (2022) Coordinate Check: Δh and logits stay O(1) across widths under μP.

    Uses the standard mup.coord_check protocol: repeat a single fixed batch (real FineWeb-Edu
    sequences when val_bin is provided, else a fixed structured/repeating synthetic batch) so
    updates ΔW align coherently with activations x rather than cancelling as IID noise.
    """
    if val_bin is not None and val_bin.exists():
        vs = BinaryShardStream(val_bin, seq_len, seed=12345)
        fixed_batch = vs.sample_batch(8).to(device)
        batch_src = str(val_bin)
    else:
        torch.manual_seed(12345)
        fixed_batch = torch.randint(0, vocab_size, (8, seq_len), device=device)
        batch_src = "fixed_synthetic_single_batch"
    results = {}
    for mode in ("mup", "sp"):
        results[mode] = {}
        for d in widths:
            torch.manual_seed(42)
            cfg = MuPConfig(
                param_mode=mode, wd_mode=wd_mode, vocab_size=vocab_size,
                n_layers=n_layers, d_model=d, d_base=d_base, seq_len=seq_len,
            )
            model = MuPTransformer(cfg).to(device)
            opt = build_mup_optimizer(model, base_lr=base_lr, base_wd=base_wd)
            traj = []
            for st in range(1, steps + 1):
                batch = fixed_batch
                rec = {"da_rms": [], "dm_rms": [], "h_rms": []}
                logits = model(batch, record=rec)
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab_size), batch[:, 1:].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if st in (1, 5, 10, steps):
                    traj.append({
                        "step": st,
                        "loss": round(float(loss.item()), 4),
                        "da_rms_med": round(float(np.median(rec["da_rms"])), 5),
                        "dm_rms_med": round(float(np.median(rec["dm_rms"])), 5),
                        "h_final_rms": round(float(rec["h_rms"][-1]), 5),
                        "logit_rms": round(float(logits.detach().float().pow(2).mean().sqrt().item()), 5),
                    })
            results[mode][str(d)] = traj
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Check μP coordinate stability at final step across widths
    mup_end = [results["mup"][str(d)][-1] for d in widths]
    sp_end = [results["sp"][str(d)][-1] for d in widths]

    def _ratio(vals: List[float]) -> float:
        return max(vals) / max(min(vals), 1e-12)

    mup_ratios = {
        "da_rms": round(_ratio([r["da_rms_med"] for r in mup_end]), 3),
        "dm_rms": round(_ratio([r["dm_rms_med"] for r in mup_end]), 3),
        "h_final_rms": round(_ratio([r["h_final_rms"] for r in mup_end]), 3),
        "logit_rms": round(_ratio([r["logit_rms"] for r in mup_end]), 3),
    }
    sp_ratios = {
        "da_rms": round(_ratio([r["da_rms_med"] for r in sp_end]), 3),
        "dm_rms": round(_ratio([r["dm_rms_med"] for r in sp_end]), 3),
        "h_final_rms": round(_ratio([r["h_final_rms"] for r in sp_end]), 3),
        "logit_rms": round(_ratio([r["logit_rms"] for r in sp_end]), 3),
    }
    passed = bool(max(mup_ratios.values()) <= 1.6)
    payload = {
        "utc": utc_now(),
        "batch_source": batch_src,
        "widths": widths,
        "d_base": d_base,
        "n_layers": n_layers,
        "base_lr": base_lr,
        "base_wd": base_wd,
        "wd_mode": wd_mode,
        "steps": steps,
        "mup_max_over_min_at_end": mup_ratios,
        "sp_max_over_min_at_end": sp_ratios,
        "ic_mup1_pass": passed,
        "trajectories": results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[IC-μP1 {'PASS' if passed else 'FAIL'}] mup max/min ratios={mup_ratios} | sp max/min ratios={sp_ratios}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Online Developmental Evaluation & Weight Telemetry
# ---------------------------------------------------------------------------

def classify_hidden_role(name: str) -> Optional[str]:
    if name.endswith(".attn.q_proj.weight"): return "w_q"
    if name.endswith(".attn.k_proj.weight"): return "w_k"
    if name.endswith(".attn.v_proj.weight"): return "w_v"
    if name.endswith(".attn.o_proj.weight"): return "w_o"
    if name.endswith(".mlp.up_proj.weight"): return "w_up"
    if name.endswith(".mlp.gate_proj.weight"): return "w_gate"
    if name.endswith(".mlp.down_proj.weight"): return "w_down"
    return None


@torch.no_grad()
def snapshot_hidden_fp32(model: MuPTransformer) -> Dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in model.named_parameters() if classify_hidden_role(k) is not None}


@torch.no_grad()
def eval_developmental_probes(
    model: MuPTransformer,
    val_batch: torch.Tensor,
    ind_seqs: torch.Tensor,
    ind_mask: torch.Tensor,
    bytes_per_token: float,
    anchors: Dict[int, Dict[str, torch.Tensor]],
    lr_now: float,
    base_wd: float,
    device: torch.device,
) -> dict:
    was_train = model.training
    model.eval()
    cfg = model.cfg

    # 1. Chunked val loss + context-length slices (pos=1, 4..8, 32..64, 256..512)
    N, T = val_batch.shape
    chunk = 32
    pos_loss_sum = torch.zeros(T - 1, dtype=torch.float64)
    for i in range(0, N, chunk):
        xb = val_batch[i : i + chunk].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(xb)
        per_tok = F.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, cfg.vocab_size),
            xb[:, 1:].reshape(-1),
            reduction="none",
        ).view(xb.size(0), T - 1)
        pos_loss_sum += per_tok.sum(dim=0).double().cpu()
    pos_ce = pos_loss_sum / float(N)
    val_ce = float(pos_ce.mean().item())
    val_bpb = val_ce / (math.log(2.0) * bytes_per_token)
    ctx_losses = {
        "ce_pos1": round(float(pos_ce[0].item()), 5),
        "ce_pos4_8": round(float(pos_ce[3:min(8, T - 1)].mean().item()), 5),
        "ce_pos32_64": round(float(pos_ce[min(31, T - 2):min(64, T - 1)].mean().item()), 5),
        "ce_pos256_end": round(float(pos_ce[min(255, T - 2):].mean().item()), 5),
    }

    # 2. Synthetic repeated-segment induction / copy probe (+ residual geometry telemetry)
    ix = ind_seqs.to(device)
    rec = {"da_rms": [], "dm_rms": [], "h_rms": []}
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        ilogits = model(ix, record=rec)
    il_f = ilogits[:, :-1, :].float()
    itgt = ix[:, 1:]
    im = ind_mask.to(device)
    ind_ce = float(F.cross_entropy(il_f[im], itgt[im]).item())
    ind_acc = float((il_f[im].argmax(dim=-1) == itgt[im]).float().mean().item())
    # Control non-repeat tokens in same sequences
    ctrl_ce = float(F.cross_entropy(il_f[~im], itgt[~im]).item())
    geom = {
        "da_rms_med": round(float(np.median(rec["da_rms"])), 5),
        "dm_rms_med": round(float(np.median(rec["dm_rms"])), 5),
        "h_l0_rms": round(float(rec["h_rms"][0]), 5),
        "h_final_rms": round(float(rec["h_rms"][-1]), 5),
        "logit_rms": round(float(il_f.pow(2).mean().sqrt().item()), 5),
    }

    # 3. Weight norms, Kosson eq ratio, and retention vs saved anchors (all / attn / mlp)
    m = cfg.width_mult
    hid_lr = lr_now / m if cfg.param_mode == "mup" else lr_now
    hid_wd = (base_wd * m) if (cfg.param_mode == "mup" and cfg.wd_mode == "indep") else base_wd
    role_norm, role_eq = {}, {}
    cur_hid: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        r = classify_hidden_role(name)
        if r is None:
            continue
        pf = p.detach().float().cpu()
        cur_hid[name] = pf
        nrm = float(pf.norm().item())
        role_norm.setdefault(r, []).append(nrm)
        if hid_lr > 0 and hid_wd > 0:
            eq = math.sqrt(hid_lr * p.numel() / (2.0 * hid_wd))
            role_eq.setdefault(r, []).append(nrm / eq)

    anchor_ret = {}
    for ast, asnap in anchors.items():
        buckets = {"all": [0.0, 0.0, 0.0], "attn": [0.0, 0.0, 0.0], "mlp": [0.0, 0.0, 0.0]}
        for k, w0 in asnap.items():
            w1 = cur_hid[k]
            w0d = w0.double(); w1d = w1.double()
            dot = float((w0d * w1d).sum().item())
            n0 = float((w0d * w0d).sum().item())
            n1 = float((w1d * w1d).sum().item())
            grp = "attn" if ".attn." in k else "mlp"
            for b in ("all", grp):
                buckets[b][0] += dot
                buckets[b][1] += n0
                buckets[b][2] += n1
        anchor_ret[str(ast)] = {
            b: {
                "R": round(v[0] / max(v[1], 1e-18), 6),
                "cos": round(v[0] / max(math.sqrt(v[1] * v[2]), 1e-18), 6),
                "nr": round(math.sqrt(v[2] / max(v[1], 1e-18)), 6),
            }
            for b, v in buckets.items()
        }

    if was_train:
        model.train()
    return {
        "val_ce": round(val_ce, 5),
        "val_bpb": round(val_bpb, 5),
        **ctx_losses,
        "ctx_gain_256_vs_1": round(ctx_losses["ce_pos1"] - ctx_losses["ce_pos256_end"], 5),
        "ind_copy_ce": round(ind_ce, 5),
        "ind_copy_acc": round(ind_acc, 5),
        "ind_ctrl_ce": round(ctrl_ce, 5),
        "ind_gap_ce": round(ctrl_ce - ind_ce, 5),
        "geom": geom,
        "norm_med": {r: round(float(np.median(v)), 4) for r, v in sorted(role_norm.items())},
        "norm_over_eq_med": {r: round(float(np.median(v)), 4) for r, v in sorted(role_eq.items())},
        "anchor_retention": anchor_ret,
    }


def make_eval_and_ckpt_steps(total_steps: int, anneal_steps: int, ckpt_density: str = "full") -> Tuple[set, set]:
    if total_steps <= 100:
        s = set([0, 5, 10, 20, total_steps])
        return {x for x in s if x <= total_steps}, {0, total_steps}
    # Dense early log grid (captures induction emergence finely) + regular mid + dense 8k & annealing windows
    early = [0, 50, 100, 200, 300, 400, 600, 800, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000]
    mid = list(range(4500, total_steps + 1, 500))
    mid_dense = [8100, 8200, 8400, 8600, 8800]
    a0 = total_steps - anneal_steps
    anneal_dense = list(range(a0, total_steps + 1, 200)) if anneal_steps > 0 else []
    eval_s = {x for x in early + mid + mid_dense + anneal_dense + [total_steps] if 0 <= x <= total_steps}
    if ckpt_density == "light":
        ckpts = (
            [0, 400, 1000, 2000, 4000, 6000, 8000, 8200, 8600, 9000, 10000, 12000]
            + (list(range(a0, total_steps + 1, 400)) if anneal_steps > 0 else [])
            + [total_steps]
        )
    else:
        ckpts = (
            [0, 200, 400, 800, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000]
            + [8000, 8100, 8200, 8400, 8600, 9000, 10000, 11000, 12000, 13000]
            + (list(range(a0, total_steps + 1, 200)) if anneal_steps > 0 else [])
            + [total_steps]
        )
    ckpt_s = {x for x in ckpts if 0 <= x <= total_steps}
    return eval_s, ckpt_s


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled μP Scale-Ladder Trainer")
    ap.add_argument("--coord-check", action="store_true", help="Run automated IC-μP1 Coordinate Check and exit")
    ap.add_argument("--coord-widths", nargs="+", type=int, default=[128, 256, 512, 768])
    ap.add_argument("--coord-lr", type=float, default=1e-3)
    ap.add_argument("--coord-steps", type=int, default=10)
    ap.add_argument("--param-mode", default="mup", choices=["mup", "sp"])
    ap.add_argument("--wd-mode", default="indep", choices=["indep", "const"])
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-base", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--vocab-size", type=int, default=50257)
    ap.add_argument("--base-lr", type=float, default=3e-3)
    ap.add_argument("--base-wd", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total-steps", type=int, default=15260)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--anneal-steps", type=int, default=2000)
    ap.add_argument("--micro-batch", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--dataset", default="bin", choices=["bin", "synthetic"])
    ap.add_argument("--train-bin", type=Path, default=None)
    ap.add_argument("--val-bin", type=Path, default=None)
    ap.add_argument("--val-seqs", type=int, default=512)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--save-ckpts", action="store_true")
    ap.add_argument("--ckpt-density", default="full", choices=["full", "light"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.coord_check:
        res = run_coord_check(
            widths=args.coord_widths, d_base=args.d_base, n_layers=args.n_layers,
            vocab_size=args.vocab_size, seq_len=min(args.seq_len, 128),
            base_lr=args.coord_lr, base_wd=args.base_wd, wd_mode=args.wd_mode,
            steps=args.coord_steps, device=device, out_path=args.out_dir / "coord_check.json",
            val_bin=args.val_bin,
        )
        return 0 if res["ic_mup1_pass"] else 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    done_path = args.out_dir / "DONE"
    if args.resume and done_path.exists():
        print(f"[SKIP] {args.out_dir} already DONE", flush=True)
        return 0

    cfg = MuPConfig(
        param_mode=args.param_mode, wd_mode=args.wd_mode,
        vocab_size=args.vocab_size, n_layers=args.n_layers,
        d_model=args.d_model, d_base=args.d_base, seq_len=args.seq_len,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    if args.dataset == "bin":
        assert args.train_bin and args.val_bin
        val_stream = BinaryShardStream(args.val_bin, cfg.seq_len, seed=99991)
        val_batch = val_stream.sample_batch(args.val_seqs)
        train_stream = BinaryShardStream(args.train_bin, cfg.seq_len, seed=args.seed)
        bytes_per_token = 4.61979
        dmeta = args.train_bin.parent / "dataset_meta.json"
        if dmeta.exists():
            dm_j = json.loads(dmeta.read_text())
            bytes_per_token = float(dm_j.get("bytes_per_token_val", dm_j.get("bytes_per_token", bytes_per_token)))
    else:
        val_stream = SyntheticStream(cfg.vocab_size, cfg.seq_len, seed=99991)
        val_batch = val_stream.sample_batch(args.val_seqs)
        train_stream = SyntheticStream(cfg.vocab_size, cfg.seq_len, seed=args.seed)
        bytes_per_token = 1.0

    ind_seqs, ind_mask = build_induction_probe(cfg.vocab_size, seq_len=min(128, cfg.seq_len), n_seqs=64)

    model = MuPTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_non_emb = sum(p.numel() for n, p in model.named_parameters() if "embed_tokens" not in n and "lm_head" not in n)
    opt = build_mup_optimizer(model, base_lr=args.base_lr, base_wd=args.base_wd, eps=args.eps)

    metrics_path = args.out_dir / "metrics.jsonl"
    latest_path = args.out_dir / "latest.pt"
    start_step = 0
    prior_wall_s = 0.0
    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        prior_wall_s = float(ck.get("wall_s", 0.0))
        if isinstance(train_stream, BinaryShardStream) and "stream" in ck:
            train_stream.load_state_dict(ck["stream"])
        if metrics_path.exists():
            kept = [l for l in metrics_path.read_text().splitlines() if l.strip() and int(json.loads(l)["step"]) <= start_step]
            metrics_path.write_text("\n".join(kept) + ("\n" if kept else ""))
        print(f"[RESUME] {args.out_dir.name} from step={start_step}", flush=True)
    elif metrics_path.exists():
        metrics_path.unlink()

    train_fn = torch.compile(model) if (args.compile and device.type == "cuda") else model

    started_utc = utc_now()
    tokens_per_step = args.micro_batch * args.grad_accum * cfg.seq_len
    meta = {
        "schema_version": "mup_ladder_v1",
        "started_utc": started_utc,
        "git_commit": git_short_head(),
        "config": asdict(cfg),
        "n_params": n_params,
        "n_non_emb": n_non_emb,
        "seed": args.seed,
        "base_lr": args.base_lr,
        "base_wd": args.base_wd,
        "eps": args.eps,
        "total_steps": args.total_steps,
        "warmup_steps": args.warmup_steps,
        "anneal_steps": args.anneal_steps,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "tokens_per_step": tokens_per_step,
        "bytes_per_token": bytes_per_token,
        "device": str(device),
    }
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    eval_steps, ckpt_steps = make_eval_and_ckpt_steps(args.total_steps, args.anneal_steps, args.ckpt_density)
    anchor_steps = {4000, 8000, args.total_steps - args.anneal_steps}
    anchors: Dict[int, Dict[str, torch.Tensor]] = {}
    if start_step > 0 and args.save_ckpts:
        for ast in sorted(anchor_steps):
            if ast <= start_step:
                ckp = args.out_dir / f"ckpt_step{ast:06d}.pt"
                if ckp.exists():
                    sd = torch.load(ckp, map_location="cpu", weights_only=False)["model_bf16"]
                    anchors[ast] = {k: v.float() for k, v in sd.items() if classify_hidden_role(k) is not None}
    t_wall = time.perf_counter()

    def _record_step(step: int, tr_loss: Optional[float], gnorm: Optional[float], lr_val: float) -> None:
        if step in anchor_steps and step not in anchors:
            anchors[step] = snapshot_hidden_fp32(model)
        diag = eval_developmental_probes(
            model, val_batch, ind_seqs, ind_mask, bytes_per_token, anchors, lr_val, args.base_wd, device
        )
        row = {
            "step": step,
            "tokens": step * tokens_per_step,
            "wall_s": round(prior_wall_s + (time.perf_counter() - t_wall), 2),
            "base_lr": round(lr_val, 8),
            "train_ce": None if tr_loss is None else round(tr_loss, 5),
            "grad_norm": None if gnorm is None else round(gnorm, 4),
            **diag,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"[{cfg.param_mode} d={cfg.d_model:3d} s={args.seed}] step={step:5d} tok={row['tokens']/1e6:6.1f}M "
            f"lr={lr_val:.2e} | bpb={diag['val_bpb']:.4f} ce1={diag['ce_pos1']:.3f} ce256={diag['ce_pos256_end']:.3f} "
            f"| indAcc={diag['ind_copy_acc']:.3f} indCE={diag['ind_copy_ce']:.3f} ({row['wall_s']:.0f}s)",
            flush=True,
        )
        if args.save_ckpts and step in ckpt_steps:
            sd_bf16 = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
            torch.save({"step": step, "config": asdict(cfg), "model_bf16": sd_bf16}, args.out_dir / f"ckpt_step{step:06d}.pt")

    if start_step == 0:
        _record_step(0, None, None, 0.0)

    model.train()
    for step in range(start_step + 1, args.total_steps + 1):
        lr_now = schedule_lr(step - 1, args.total_steps, args.warmup_steps, args.anneal_steps, args.base_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_now * pg["lr_scale"]
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for _ in range(args.grad_accum):
            batch = train_stream.sample_batch(args.micro_batch).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = train_fn(batch)
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, cfg.vocab_size), batch[:, 1:].reshape(-1))
            (loss / args.grad_accum).backward()
            acc_loss += float(loss.item()) / args.grad_accum
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        if step in eval_steps:
            _record_step(step, acc_loss, gnorm, lr_now)
        if step % 2000 == 0 or step == args.total_steps:
            payload = {
                "step": step, "wall_s": prior_wall_s + (time.perf_counter() - t_wall),
                "model": model.state_dict(), "optimizer": opt.state_dict(),
            }
            if isinstance(train_stream, BinaryShardStream):
                payload["stream"] = train_stream.state_dict()
            tmp = args.out_dir / "latest.pt.tmp"
            torch.save(payload, tmp)
            os.replace(tmp, latest_path)

    # Remove heavy optimizer latest.pt once safely finished; final bf16 ckpt is already saved
    if latest_path.exists():
        latest_path.unlink()
    meta["finished_utc"] = utc_now()
    meta["total_wall_s"] = round(prior_wall_s + (time.perf_counter() - t_wall), 2)
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    done_path.write_text(f"completed_step={args.total_steps} utc={meta['finished_utc']}\n")
    print(f"[DONE] {args.out_dir} in {meta['total_wall_s']/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
