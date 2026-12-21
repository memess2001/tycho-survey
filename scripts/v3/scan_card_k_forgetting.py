#!/usr/bin/env python3
"""
Card K scanner: Weight forgetting vs. AdamW decay clock D = prod(1 - eta_s * lambda).

Spec: notes/v3_card_k_spec_2026-12-18.md (0abd4a8)
Config audit: notes/v3_example3_reading_antigravity_2026-12-18.md (1b81980)

Pure weight-space computation in float64 (no forward passes, no GPU required).
Supports streaming downloads + immediate cache deletion to stay within ~15-65 GB disk.
Works with both huggingface_hub/safetensors (s7, fast hf_xet) and pure curl + numpy/torch (s82).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from huggingface_hub import hf_hub_download
    HAS_HF_HUB = True
except Exception:
    HAS_HF_HUB = False

try:
    from safetensors import safe_open
    HAS_SAFETENSORS = True
except Exception:
    HAS_SAFETENSORS = False


# ---------------------------------------------------------------------------
# Model specifications (verified in notes/v3_example3_reading_antigravity_2026-12-18.md §2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str  # "olmo2", "olmo1", "pythia"
    repo_id: str
    file_kind: str  # "safetensors_sharded" or "pytorch_bin"
    n_steps: int
    peak_lr: float
    min_ratio: float
    warmup_steps: int
    decay_steps: float
    wd: float
    tok_per_step: int
    n_layers: int
    d_model: int
    n_heads: int
    neox_lr: bool
    decay_embeddings: bool
    decay_norm_and_bias: bool
    ref_tau_end: float  # hardcoded audit check
    starts: Dict[int, List[int]]
    start_tags: Dict[int, str]
    extra_pairs: List[Tuple[int, int, str]] = field(default_factory=list)
    alt_peak_lrs: Tuple[float, ...] = ()  # e.g. Pythia-1B 3.0e-4 sensitivity


MODEL_SPECS: Dict[str, ModelSpec] = {
    "olmo2-1b": ModelSpec(
        name="olmo2-1b",
        family="olmo2",
        repo_id="allenai/OLMo-2-0425-1B",
        file_kind="safetensors_sharded",
        n_steps=1907359,
        peak_lr=4.0e-4,
        min_ratio=0.1,
        warmup_steps=4000,  # 8,388,608,000 tokens / 2,097,152
        decay_steps=5e12 / (512 * 4096),  # truncated cosine: t_max=5T, stop=4T
        wd=0.1,
        tok_per_step=512 * 4096,
        n_layers=16,
        d_model=2048,
        n_heads=16,
        neox_lr=False,
        decay_embeddings=False,
        decay_norm_and_bias=True,
        ref_tau_end=49.982,
        starts={
            1340000: [1350000, 1360000, 1370000, 1380000, 1390000, 1400000, 1410000],
            1530000: [1540000, 1550000, 1560000, 1570000, 1580000, 1590000, 1600000, 1610000],
            500000:  [510000, 520000, 530000, 540000, 550000],
            950000:  [960000, 970000, 980000, 990000, 1000000, 1010000],
        },
        start_tags={
            1340000: "primary_post_transient",
            1530000: "primary_post_transient",
            500000:  "secondary_high_lr_sparse",
            950000:  "secondary_high_lr_sparse",
        },
    ),
    "olmo1-1b-0724": ModelSpec(
        name="olmo1-1b-0724",
        family="olmo1",
        repo_id="allenai/OLMo-1B-0724-hf",
        file_kind="safetensors_sharded",
        n_steps=1454000,
        peak_lr=4.0e-4,
        min_ratio=0.1,
        warmup_steps=5000,  # 10,485,760,000 tokens / 2,097,152 (mitchish1 config.yaml)
        decay_steps=3e12 / (512 * 4096),  # 1,430,511.5 steps; flat tail 1.43M..1.454M
        wd=0.1,
        tok_per_step=512 * 4096,
        n_layers=16,
        d_model=2048,
        n_heads=16,
        neox_lr=False,
        decay_embeddings=True,   # verified in mitchish1 config.yaml L52
        decay_norm_and_bias=True,  # no affine LN/bias exist anyway
        ref_tau_end=31.556,
        starts={
            364000: [366000, 369000, 372000, 376000, 381000, 387000, 393000, 399000],
            727000: [730000, 735000, 740000, 747000, 755000, 765000, 775000, 786000],
        },
        start_tags={
            364000: "primary_post_transient",
            727000: "primary_post_transient",
        },
    ),
    "pythia-70m": ModelSpec(
        name="pythia-70m",
        family="pythia",
        repo_id="EleutherAI/pythia-70m",
        file_kind="pytorch_bin",
        n_steps=143000,
        peak_lr=1.0e-3,
        min_ratio=0.1,
        warmup_steps=1430,
        decay_steps=143000.0,
        wd=0.1,
        tok_per_step=1024 * 2048,
        n_layers=6,
        d_model=512,
        n_heads=8,
        neox_lr=True,
        decay_embeddings=True,
        decay_norm_and_bias=False,
        ref_tau_end=7.858,
        starts={
            36000: [37000, 38000, 39000, 41000, 43000, 46000, 48000, 50000],
            72000: [73000, 75000, 77000, 80000, 84000, 89000, 94000, 100000],
            11000: [12000, 13000, 15000, 16000],
        },
        start_tags={
            36000: "primary_post_transient",
            72000: "primary_post_transient",
            11000: "kd_matched_tau1",
        },
        extra_pairs=[(36000, 143000, "singh_raw_step"), (72000, 143000, "singh_raw_step")],
    ),
    "pythia-160m": ModelSpec(
        name="pythia-160m",
        family="pythia",
        repo_id="EleutherAI/pythia-160m",
        file_kind="pytorch_bin",
        n_steps=143000,
        peak_lr=6.0e-4,
        min_ratio=0.1,
        warmup_steps=1430,
        decay_steps=143000.0,
        wd=0.1,
        tok_per_step=1024 * 2048,
        n_layers=12,
        d_model=768,
        n_heads=12,
        neox_lr=True,
        decay_embeddings=True,
        decay_norm_and_bias=False,
        ref_tau_end=4.715,
        starts={
            36000: [37000, 39000, 42000, 45000, 48000, 52000, 57000, 61000],
            72000: [74000, 77000, 82000, 87000, 95000, 106000, 124000, 143000],
            18000: [20000, 22000, 24000, 27000],
        },
        start_tags={
            36000: "primary_post_transient",
            72000: "primary_post_transient",
            18000: "kd_matched_tau1",
        },
        extra_pairs=[(36000, 143000, "singh_raw_step")],
    ),
    "pythia-410m": ModelSpec(
        name="pythia-410m",
        family="pythia",
        repo_id="EleutherAI/pythia-410m",
        file_kind="pytorch_bin",
        n_steps=143000,
        peak_lr=3.0e-4,
        min_ratio=0.1,
        warmup_steps=1430,
        decay_steps=143000.0,
        wd=0.1,
        tok_per_step=1024 * 2048,
        n_layers=24,
        d_model=1024,
        n_heads=16,
        neox_lr=True,
        decay_embeddings=True,
        decay_norm_and_bias=False,
        ref_tau_end=2.357,
        starts={
            87000: [91000, 95000, 99000, 105000, 112000, 122000, 132000, 141000],
            36000: [38000, 42000, 48000, 54000, 62000, 73000, 87000, 105000],
            72000: [76000, 81000, 88000, 96000, 108000, 123000, 143000],
        },
        start_tags={
            87000: "post_transient_narrow_D",
            36000: "transient_tau_lt_2_and_kd_tau1",
            72000: "transient_tau_lt_2",
        },
        extra_pairs=[(36000, 143000, "singh_raw_step")],
    ),
    "pythia-1.4b": ModelSpec(
        name="pythia-1.4b",
        family="pythia",
        repo_id="EleutherAI/pythia-1.4b",
        file_kind="pytorch_bin",
        n_steps=143000,
        peak_lr=2.0e-4,
        min_ratio=0.1,
        warmup_steps=1430,
        decay_steps=143000.0,
        wd=0.1,
        tok_per_step=1024 * 2048,
        n_layers=24,
        d_model=2048,
        n_heads=16,
        neox_lr=True,
        decay_embeddings=True,
        decay_norm_and_bias=False,
        ref_tau_end=1.572,
        starts={
            21000: [24000, 29000, 37000, 45000, 56000, 72000, 94000, 143000],
            36000: [40000, 45000, 54000, 64000, 80000, 109000, 143000],
            57000: [65000, 75000, 90000, 121000],
        },
        start_tags={
            21000: "transient_tau_lt_2",
            36000: "transient_tau_lt_2",
            57000: "kd_matched_tau1",
        },
    ),
    "pythia-1b": ModelSpec(
        name="pythia-1b",
        family="pythia",
        repo_id="EleutherAI/pythia-1b",
        file_kind="pytorch_bin",
        n_steps=143000,
        peak_lr=2.5e-4,  # YAML 2.5e-4; README 3.0e-4 reported via alt_peak_lrs
        min_ratio=0.1,
        warmup_steps=1430,
        decay_steps=143000.0,
        wd=0.1,
        tok_per_step=1024 * 2048,
        n_layers=16,
        d_model=2048,
        n_heads=8,
        neox_lr=True,
        decay_embeddings=True,
        decay_norm_and_bias=False,
        ref_tau_end=1.964,
        starts={
            21000: [24000, 27000, 33000, 40000, 48000, 59000, 72000, 87000],
            36000: [39000, 43000, 50000, 58000, 68000, 84000, 108000, 143000],
        },
        start_tags={
            21000: "sensitivity_transient_tau_lt_2",
            36000: "sensitivity_transient_tau_lt_2",
        },
        alt_peak_lrs=(3.0e-4,),
    ),
    "pythia-1b-deduped": ModelSpec(
        name="pythia-1b-deduped",
        family="pythia",
        repo_id="EleutherAI/pythia-1b-deduped",
        # HF bug caught by IC-K5: pytorch_model.bin has identical stale OID (0677b767d0e8)
        # across all revisions step0..step143000, whereas model.safetensors (F16) is distinct!
        file_kind="safetensors_single",
        n_steps=143000,
        peak_lr=2.5e-4,
        min_ratio=0.1,
        warmup_steps=1430,
        decay_steps=143000.0,
        wd=0.1,
        tok_per_step=1024 * 2048,
        n_layers=16,
        d_model=2048,
        n_heads=8,
        neox_lr=True,
        decay_embeddings=True,
        decay_norm_and_bias=False,
        ref_tau_end=1.964,
        starts={
            21000: [24000, 27000, 33000, 40000, 48000, 59000, 72000, 87000],
            36000: [39000, 43000, 50000, 58000, 68000, 84000, 108000, 143000],
        },
        start_tags={
            21000: "sensitivity_transient_tau_lt_2",
            36000: "sensitivity_transient_tau_lt_2",
        },
        alt_peak_lrs=(3.0e-4,),
    ),
}


# ---------------------------------------------------------------------------
# Schedule & decay clock D
# ---------------------------------------------------------------------------

def make_lr_array(spec: ModelSpec, peak_lr_override: Optional[float] = None) -> np.ndarray:
    peak = spec.peak_lr if peak_lr_override is None else peak_lr_override
    min_lr = peak * spec.min_ratio
    s = np.arange(spec.n_steps, dtype=np.float64)
    lr = np.empty(spec.n_steps, dtype=np.float64)
    if spec.neox_lr:
        # gpt-neox AnnealingLR.get_lr(): start_lr * max(1, num_iters) / warmup_iter for num_iters <= warmup_iter
        w = s <= spec.warmup_steps
        lr[w] = peak * np.maximum(1.0, s[w]) / max(spec.warmup_steps, 1)
    else:
        # OLMo CosWithWarmup.get_lr(): initial_lr * step / warmup_steps for step < warmup_steps
        w = s < spec.warmup_steps
        lr[w] = peak * s[w] / max(spec.warmup_steps, 1)
    d = (~w) & (s <= spec.decay_steps)
    prog = (s[d] - spec.warmup_steps) / (spec.decay_steps - spec.warmup_steps)
    lr[d] = min_lr + 0.5 * (peak - min_lr) * (1.0 + np.cos(np.pi * prog))
    lr[s > spec.decay_steps] = min_lr
    return lr


def make_tau_array(lr: np.ndarray, wd: float) -> np.ndarray:
    """tau[s] = -ln D(0 -> s) = sum_{r=0}^{s-1} -ln(1 - lr[r] * wd)."""
    return np.concatenate([[0.0], np.cumsum(-np.log1p(-lr * wd))])


def verify_schedule_ic_k3(spec: ModelSpec, lr: np.ndarray, tau: np.ndarray) -> Dict[str, float]:
    """IC-K3: step-by-step D vs exp(-wd * sum(lr)) and hardcoded reference checks."""
    tau_end = float(tau[-1])
    assert abs(tau_end - spec.ref_tau_end) <= 0.01, (
        f"IC-K3 FAIL {spec.name}: tau_end={tau_end:.6f} vs ref={spec.ref_tau_end:.6f}"
    )
    tau_linear = np.concatenate([[0.0], np.cumsum(lr * spec.wd)])
    max_d_diff = 0.0
    for t0, t1s in spec.starts.items():
        for t1 in t1s:
            d_exact = math.exp(-(tau[t1] - tau[t0]))
            d_lin = math.exp(-(tau_linear[t1] - tau_linear[t0]))
            max_d_diff = max(max_d_diff, abs(d_exact - d_lin))
            assert 0.0 < d_exact < 1.0
    assert max_d_diff <= 1e-4, f"IC-K3 FAIL {spec.name}: max_d_diff={max_d_diff}"
    if spec.name == "olmo2-1b":
        # Verify truncated cosine end LR at step 1,907,358 -> ~7.4487e-5
        assert abs(lr[-1] - 7.4487e-5) <= 1e-6, f"IC-K3 FAIL olmo2 end lr={lr[-1]}"
    if spec.name == "olmo1-1b-0724":
        # Verify flat min_lr tail after 1,430,512
        assert abs(lr[1440000] - 4.0e-5) <= 1e-12, f"IC-K3 FAIL olmo1 tail lr={lr[1440000]}"
    return {
        "tau_end": tau_end,
        "ref_tau_end": spec.ref_tau_end,
        "max_exact_vs_exp_sum_diff": max_d_diff,
        "lr_step_0": float(lr[0]),
        "lr_peak": float(lr.max()),
        "lr_last": float(lr[-1]),
    }


def verify_qkv_split_ic_k4_unit() -> float:
    """IC-K4 unit test: GPTNeoXAttention head-interleaved QKV split matches forward pass."""
    rng = torch.Generator().manual_seed(42)
    B, T, H, dh = 2, 5, 4, 6
    d = H * dh
    x = torch.randn(B, T, d, generator=rng, dtype=torch.float64)
    w = torch.randn(3 * d, d, generator=rng, dtype=torch.float64)
    # HF GPTNeoXAttention forward:
    qkv = F.linear(x, w).view(B, T, H, 3 * dh).transpose(1, 2)
    q_ref, k_ref, v_ref = qkv.chunk(3, dim=-1)
    q_ref = q_ref.transpose(1, 2).reshape(B, T, d)
    k_ref = k_ref.transpose(1, 2).reshape(B, T, d)
    v_ref = v_ref.transpose(1, 2).reshape(B, T, d)
    # Weight split:
    wv = w.view(H, 3, dh, d)
    wq = wv[:, 0].reshape(d, d)
    wk = wv[:, 1].reshape(d, d)
    wval = wv[:, 2].reshape(d, d)
    err = max(
        float((F.linear(x, wq) - q_ref).abs().max()),
        float((F.linear(x, wk) - k_ref).abs().max()),
        float((F.linear(x, wval) - v_ref).abs().max()),
    )
    assert err <= 1e-12, f"IC-K4 unit test FAIL: err={err}"
    return err


# ---------------------------------------------------------------------------
# HF metadata & downloader (hf_hub with hf_xet OR curl fallback)
# ---------------------------------------------------------------------------

def fetch_json_url(url: str, retries: int = 5) -> dict:
    last_err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tycho-cardk"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** i, 15))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_step_to_rev(spec: ModelSpec) -> Dict[int, str]:
    refs = fetch_json_url(f"https://huggingface.co/api/models/{spec.repo_id}/refs")["branches"]
    out: Dict[int, str] = {}
    for b in refs:
        nm = b["name"]
        m = re.match(r"^(?:stage1-)?step(\d+)(?:-tokens\d+B)?$", nm)
        if m:
            st = int(m.group(1))
            if spec.family == "olmo2" and not nm.startswith("stage1-"):
                continue
            out[st] = nm
    return out


def download_file_curl(url: str, dst: Path, retries: int = 6) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            cmd = [
                "curl", "-sS", "-f", "-L",
                "--connect-timeout", "30",
                "--max-time", "1800",
                "-C", "-",
                "-o", str(tmp),
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                tmp.rename(dst)
                return dst
            # Retry without -C - if server returned 416 / corrupted part
            if tmp.exists() and attempt >= 1:
                tmp.unlink(missing_ok=True)
        except Exception:
            pass
        time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"curl download failed after {retries} tries: {url}")


def download_checkpoint(
    spec: ModelSpec,
    step: int,
    rev: str,
    cache_root: Path,
    downloader: str,
) -> Path:
    """Download checkpoint files into cache_root/<rev>/ and return that directory."""
    ckpt_dir = cache_root / rev
    marker = ckpt_dir / ".COMPLETE"
    if marker.exists():
        return ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    use_hf = (downloader == "hf_hub") or (downloader == "auto" and HAS_HF_HUB)

    def _get(filename: str) -> Path:
        dst = ckpt_dir / filename
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        if use_hf:
            for attempt in range(5):
                try:
                    hf_cache = ckpt_dir / "_hf_cache"
                    p = hf_hub_download(
                        repo_id=spec.repo_id,
                        filename=filename,
                        revision=rev,
                        local_dir=str(ckpt_dir),
                        cache_dir=str(hf_cache),
                    )
                    shutil.rmtree(hf_cache, ignore_errors=True)
                    return Path(p)
                except Exception as e:
                    if attempt == 4:
                        raise
                    time.sleep(min(2 ** attempt, 20))
        url = f"https://huggingface.co/{spec.repo_id}/resolve/{rev}/{filename}"
        return download_file_curl(url, dst)

    if spec.file_kind == "pytorch_bin":
        _get("pytorch_model.bin")
    elif spec.file_kind == "safetensors_single":
        _get("model.safetensors")
    elif spec.file_kind == "safetensors_sharded":
        idx_path = _get("model.safetensors.index.json")
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shards = sorted(set(idx["weight_map"].values()))
        # Parallelize shard fetch (2 shards)
        if len(shards) > 1 and not use_hf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as ex:
                list(ex.map(_get, shards))
        else:
            for sh in shards:
                _get(sh)
    else:
        raise ValueError(f"Unknown file_kind: {spec.file_kind}")

    marker.write_text(f"{rev}\n", encoding="utf-8")
    return ckpt_dir


# ---------------------------------------------------------------------------
# Pure-Python safetensors reader (fallback when safetensors pkg missing) + loader
# ---------------------------------------------------------------------------

_ST_DTYPE = {
    "F64": (np.float64, 8),
    "F32": (np.float32, 4),
    "F16": (np.float16, 2),
    "BF16": (np.uint16, 2),
}


def _read_safetensors_file(path: Path) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    if HAS_SAFETENSORS:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k).contiguous()
        return out
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            dt_str = info["dtype"]
            if dt_str not in _ST_DTYPE:
                continue
            np_dt, _ = _ST_DTYPE[dt_str]
            b0, b1 = info["data_offsets"]
            f.seek(base + b0)
            raw = f.read(b1 - b0)
            arr = np.frombuffer(raw, dtype=np_dt).reshape(info["shape"]).copy()
            if dt_str == "BF16":
                arr_f32 = (arr.astype(np.uint32) << 16).view(np.float32)
                out[k] = torch.from_numpy(arr_f32)
            else:
                out[k] = torch.from_numpy(arr)
    return out


SKIP_SUFFIXES = (".rotary_emb.inv_freq", ".attention.bias", ".attention.masked_bias")


def load_checkpoint_tensors(spec: ModelSpec, ckpt_dir: Path) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Return {canonical_param_name: tensor (cpu, fp16/bf16/fp32)}, plus list of skipped buffer keys."""
    raw: Dict[str, torch.Tensor] = {}
    if spec.file_kind == "pytorch_bin":
        sd = torch.load(ckpt_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
        for k, v in sd.items():
            if isinstance(v, torch.Tensor):
                raw[k] = v.detach().cpu()
        del sd
    elif spec.file_kind == "safetensors_single":
        raw.update(_read_safetensors_file(ckpt_dir / "model.safetensors"))
    elif spec.file_kind == "safetensors_sharded":
        idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        expected_keys = set(idx["weight_map"].keys())
        shards = sorted(set(idx["weight_map"].values()))
        for sh in shards:
            sh_dict = _read_safetensors_file(ckpt_dir / sh)
            raw.update(sh_dict)
        missing = expected_keys - set(raw.keys())
        assert not missing, f"IC-K5 FAIL {spec.name}: missing shard keys {list(missing)[:5]}"
    else:
        raise ValueError(spec.file_kind)

    out: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for k, v in raw.items():
        if any(k.endswith(suf) for suf in SKIP_SUFFIXES):
            skipped.append(k)
            continue
        if not v.is_floating_point():
            skipped.append(k)
            continue
        out[k] = v.contiguous()
    del raw
    return out, sorted(skipped)


# ---------------------------------------------------------------------------
# Tensor classification & WD group assignment
# ---------------------------------------------------------------------------

def classify_key(spec: ModelSpec, key: str) -> Tuple[str, str, Optional[int], bool, bool]:
    """
    Returns (role, subrole, layer_idx, is_decayed, is_scale_inv_olmo2).
    """
    m_layer = re.search(r"layers\.(\d+)\.", key)
    layer = int(m_layer.group(1)) if m_layer else None

    if spec.family in ("olmo2", "olmo1"):
        if key == "model.embed_tokens.weight":
            return ("embed_in", "embed_in", None, spec.decay_embeddings, False)
        if key == "lm_head.weight":
            return ("lm_head", "lm_head", None, True, False)  # nn.Linear -> always decayed in OLMo
        if key == "model.norm.weight":
            return ("norm_gamma", "final_norm", None, spec.decay_norm_and_bias, False)
        if key.endswith(".self_attn.q_proj.weight"):
            return ("w_q", "w_q", layer, True, spec.family == "olmo2")
        if key.endswith(".self_attn.k_proj.weight"):
            return ("w_k", "w_k", layer, True, spec.family == "olmo2")
        if key.endswith(".self_attn.v_proj.weight"):
            return ("w_v", "w_v", layer, True, spec.family == "olmo2")
        if key.endswith(".self_attn.o_proj.weight"):
            return ("w_o", "w_o", layer, True, spec.family == "olmo2")
        if key.endswith(".mlp.up_proj.weight"):
            return ("w_up", "w_up", layer, True, spec.family == "olmo2")
        if key.endswith(".mlp.down_proj.weight"):
            return ("w_down", "w_down", layer, True, spec.family == "olmo2")
        if key.endswith(".mlp.gate_proj.weight"):
            return ("w_gate", "w_gate", layer, True, False)
        if key.endswith(".post_attention_layernorm.weight"):
            return ("norm_gamma", "attn_norm", layer, spec.decay_norm_and_bias, False)
        if key.endswith(".post_feedforward_layernorm.weight"):
            return ("norm_gamma", "mlp_norm", layer, spec.decay_norm_and_bias, False)
        if key.endswith(".self_attn.q_norm.weight"):
            return ("norm_gamma", "q_norm", layer, spec.decay_norm_and_bias, False)
        if key.endswith(".self_attn.k_norm.weight"):
            return ("norm_gamma", "k_norm", layer, spec.decay_norm_and_bias, False)
    elif spec.family == "pythia":
        if key == "gpt_neox.embed_in.weight":
            return ("embed_in", "embed_in", None, True, False)
        if key == "embed_out.weight":
            return ("lm_head", "lm_head", None, True, False)
        if key == "gpt_neox.final_layer_norm.weight":
            return ("norm_gamma", "final_norm", None, False, False)
        if key == "gpt_neox.final_layer_norm.bias":
            return ("bias", "final_norm_bias", None, False, False)
        if key.endswith(".attention.q_proj.weight"):
            return ("w_q", "w_q", layer, True, False)
        if key.endswith(".attention.k_proj.weight"):
            return ("w_k", "w_k", layer, True, False)
        if key.endswith(".attention.v_proj.weight"):
            return ("w_v", "w_v", layer, True, False)
        if key.endswith(".attention.query_key_value.weight"):
            return ("w_qkv_full", "w_qkv_full", layer, True, False)
        if key.endswith(".attention.dense.weight"):
            return ("w_o", "w_o", layer, True, False)
        if key.endswith(".mlp.dense_h_to_4h.weight"):
            return ("w_up", "w_up", layer, True, False)
        if key.endswith(".mlp.dense_4h_to_h.weight"):
            return ("w_down", "w_down", layer, True, False)
        if key.endswith(".input_layernorm.weight"):
            return ("norm_gamma", "input_norm", layer, False, False)
        if key.endswith(".post_attention_layernorm.weight"):
            return ("norm_gamma", "post_attn_norm", layer, False, False)
        if key.endswith(".bias"):
            sub = key.split(".")[-2] + "_bias"
            return ("bias", sub, layer, False, False)
    return ("other", key, layer, True, False)


# ---------------------------------------------------------------------------
# Exact float64 pair metrics
# ---------------------------------------------------------------------------

def _pair_stats_tensor(
    t0: torch.Tensor,
    t1: torch.Tensor,
    compute_rows: bool = True,
) -> Dict[str, float]:
    w0 = t0.to(torch.float64)
    w1 = t1.to(torch.float64)
    if not (torch.isfinite(w0).all() and torch.isfinite(w1).all()):
        raise RuntimeError("IC-K5 FAIL: non-finite tensor values detected")
    n0_sq = float((w0 * w0).sum().item())
    n1_sq = float((w1 * w1).sum().item())
    dot = float((w0 * w1).sum().item())
    n0 = math.sqrt(n0_sq)
    n1 = math.sqrt(n1_sq)
    R = dot / n0_sq if n0_sq > 0 else float("nan")
    cos = dot / (n0 * n1) if (n0 > 0 and n1 > 0) else float("nan")
    nr = n1 / n0 if n0 > 0 else float("nan")
    res = {
        "n0_sq": n0_sq,
        "n1_sq": n1_sq,
        "dot": dot,
        "R": R,
        "cos": cos,
        "norm_ratio": nr,
    }
    if compute_rows and w0.ndim == 2:
        r_n0 = (w0 * w0).sum(dim=1).numpy()
        r_n1 = (w1 * w1).sum(dim=1).numpy()
        r_dot = (w0 * w1).sum(dim=1).numpy()
        valid = r_n0 > 0
        if valid.any():
            r_R = r_dot[valid] / r_n0[valid]
            v2 = valid & (r_n1 > 0)
            r_cos = r_dot[v2] / np.sqrt(r_n0[v2] * r_n1[v2]) if v2.any() else np.array([np.nan])
            qR = np.quantile(r_R, [0.10, 0.25, 0.50, 0.75, 0.90])
            res.update({
                "row_n_valid": int(valid.sum()),
                "row_R_p10": float(qR[0]),
                "row_R_p25": float(qR[1]),
                "row_R_p50": float(qR[2]),
                "row_R_p75": float(qR[3]),
                "row_R_p90": float(qR[4]),
                "row_R_mean": float(r_R.mean()),
                "row_R_std": float(r_R.std()),
                "row_cos_p50": float(np.median(r_cos)),
                "row_cos_mean": float(r_cos.mean()),
            })
    return res


def expand_pythia_qkv(spec: ModelSpec, sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Return dict with Pythia query_key_value.weight split into q_proj/k_proj/v_proj (keeping full too)."""
    if spec.family != "pythia":
        return sd
    out = dict(sd)
    H = spec.n_heads
    d = spec.d_model
    dh = d // H
    for k, v in sd.items():
        if k.endswith(".attention.query_key_value.weight"):
            prefix = k[:-len("query_key_value.weight")]
            assert v.shape == (3 * d, d), f"Unexpected QKV shape {k}: {v.shape}"
            wv = v.view(H, 3, dh, d)
            out[prefix + "q_proj.weight"] = wv[:, 0].reshape(d, d).contiguous()
            out[prefix + "k_proj.weight"] = wv[:, 1].reshape(d, d).contiguous()
            out[prefix + "v_proj.weight"] = wv[:, 2].reshape(d, d).contiguous()
    return out


def compute_pair_record(
    spec: ModelSpec,
    t0: int,
    t1: int,
    rev0: str,
    rev1: str,
    sd0: Dict[str, torch.Tensor],
    sd1: Dict[str, torch.Tensor],
    lr_arr: np.ndarray,
    tau_arr: np.ndarray,
    alt_taus: Dict[str, np.ndarray],
    pair_tag: str,
    run_fp16_ic: bool = False,
) -> dict:
    assert set(sd0.keys()) == set(sd1.keys()), (
        f"IC-K5 FAIL {spec.name} {t0}->{t1}: key mismatch"
    )
    tau0 = float(tau_arr[t0])
    tau1 = float(tau_arr[t1])
    d_tau = tau1 - tau0
    D = math.exp(-d_tau)
    lr0 = float(lr_arr[min(t0, spec.n_steps - 1)])
    lr1 = float(lr_arr[min(t1, spec.n_steps - 1)])

    alt_D = {}
    for label, atau in alt_taus.items():
        alt_D[label] = {
            "tau0": float(atau[t0]),
            "tau1": float(atau[t1]),
            "D": math.exp(-(float(atau[t1]) - float(atau[t0]))),
        }

    # Group accumulators for exact concatenated R/cos (Singh et al. reproduction)
    groups = {
        "all_params": [0.0, 0.0, 0.0],          # [dot, n0_sq, n1_sq]
        "all_linear_blocks": [0.0, 0.0, 0.0],   # w_q,k,v,o,up,down,gate (excludes qkv_full duplicate)
        "all_embed": [0.0, 0.0, 0.0],           # embed_in + lm_head
        "embed_in_only": [0.0, 0.0, 0.0],
        "lm_head_only": [0.0, 0.0, 0.0],
        "olmo2_6_scale_inv": [0.0, 0.0, 0.0],
        "attn_qk": [0.0, 0.0, 0.0],
        "attn_vo": [0.0, 0.0, 0.0],
        "resid_write": [0.0, 0.0, 0.0],         # w_o + w_down
        "mlp_all": [0.0, 0.0, 0.0],             # w_up + w_down + w_gate
    }

    matrices: Dict[str, dict] = {}
    qkv_check_max_err = 0.0
    fp16_rt_max_diff: Optional[float] = None
    fp16_checked_keys: List[str] = []

    for k in sorted(sd0.keys()):
        a0, a1 = sd0[k], sd1[k]
        assert a0.shape == a1.shape, f"IC-K5 FAIL {spec.name} {k}: {a0.shape} != {a1.shape}"
        role, subrole, layer, is_dec, is_si = classify_key(spec, k)
        # Skip row stats on qkv_full duplicate and 1D tensors
        compute_rows = (a0.ndim == 2) and (role != "w_qkv_full")
        st = _pair_stats_tensor(a0, a1, compute_rows=compute_rows)
        C = int(a0.numel())
        eq0 = math.sqrt(lr0 * C / (2.0 * spec.wd)) if (is_dec and lr0 > 0) else None
        eq1 = math.sqrt(lr1 * C / (2.0 * spec.wd)) if (is_dec and lr1 > 0) else None
        entry = {
            "role": role,
            "subrole": subrole,
            "layer": layer,
            "shape": list(a0.shape),
            "numel": C,
            "dtype": str(a0.dtype).replace("torch.", ""),
            "is_decayed": is_dec,
            "is_scale_inv": is_si,
            "R": st["R"],
            "cos": st["cos"],
            "norm_ratio": st["norm_ratio"],
            "norm0": math.sqrt(st["n0_sq"]),
            "norm1": math.sqrt(st["n1_sq"]),
            "dot": st["dot"],
            "n0_sq": st["n0_sq"],
            "n1_sq": st["n1_sq"],
            "norm0_over_eq": (math.sqrt(st["n0_sq"]) / eq0) if eq0 else None,
            "norm1_over_eq": (math.sqrt(st["n1_sq"]) / eq1) if eq1 else None,
        }
        for rk in ("row_n_valid", "row_R_p10", "row_R_p25", "row_R_p50", "row_R_p75", "row_R_p90",
                    "row_R_mean", "row_R_std", "row_cos_p50", "row_cos_mean"):
            if rk in st:
                entry[rk] = st[rk]
        matrices[k] = entry

        # Accumulate into groups (avoid double counting Pythia qkv_full!)
        if role != "w_qkv_full":
            for gname, cond in [
                ("all_params", True),
                ("all_linear_blocks", role in ("w_q", "w_k", "w_v", "w_o", "w_up", "w_down", "w_gate")),
                ("all_embed", role in ("embed_in", "lm_head")),
                ("embed_in_only", role == "embed_in"),
                ("lm_head_only", role == "lm_head"),
                ("olmo2_6_scale_inv", is_si),
                ("attn_qk", role in ("w_q", "w_k")),
                ("attn_vo", role in ("w_v", "w_o")),
                ("resid_write", role in ("w_o", "w_down")),
                ("mlp_all", role in ("w_up", "w_down", "w_gate")),
            ]:
                if cond:
                    groups[gname][0] += st["dot"]
                    groups[gname][1] += st["n0_sq"]
                    groups[gname][2] += st["n1_sq"]

        # IC-K2: fp16 round-trip on first w_q and first w_up
        if run_fp16_ic and len(fp16_checked_keys) < 2 and role in ("w_q", "w_up") and layer == 0:
            b0 = a0.to(torch.float16).to(torch.float64)
            b1 = a1.to(torch.float16).to(torch.float64)
            R_rt = float((b0 * b1).sum().item() / (b0 * b0).sum().item())
            diff = abs(R_rt - st["R"])
            fp16_rt_max_diff = diff if fp16_rt_max_diff is None else max(fp16_rt_max_diff, diff)
            fp16_checked_keys.append(k)
            assert diff <= 1e-4, f"IC-K2 FAIL {spec.name} {k}: |R_fp16 - R|={diff:.3e}"

    # IC-K4: verify Pythia Q+K+V sum equals QKV_full on every layer
    if spec.family == "pythia":
        for l in range(spec.n_layers):
            pre = f"gpt_neox.layers.{l}.attention."
            full = matrices[pre + "query_key_value.weight"]
            sum_n0 = sum(matrices[pre + f"{x}_proj.weight"]["n0_sq"] for x in ("q", "k", "v"))
            sum_dot = sum(matrices[pre + f"{x}_proj.weight"]["dot"] for x in ("q", "k", "v"))
            e1 = abs(sum_n0 / full["n0_sq"] - 1.0)
            e2 = abs(sum_dot - full["dot"]) / max(abs(full["dot"]), 1e-6)
            qkv_check_max_err = max(qkv_check_max_err, e1, e2)
            assert e1 <= 1e-12 and e2 <= 1e-11, f"IC-K4 FAIL {spec.name} L{l}: e1={e1}, e2={e2}"

    group_summary = {}
    for gname, (gd, gn0, gn1) in groups.items():
        if gn0 > 0:
            group_summary[gname] = {
                "R": gd / gn0,
                "cos": gd / math.sqrt(gn0 * gn1) if gn1 > 0 else float("nan"),
                "norm_ratio": math.sqrt(gn1 / gn0),
                "norm0": math.sqrt(gn0),
                "norm1": math.sqrt(gn1),
                "n0_sq": gn0,
                "n1_sq": gn1,
                "dot": gd,
            }

    # IC-K5: distinct checkpoints must not be bit-identical
    if t1 != t0:
        r_lin = group_summary["all_linear_blocks"]["R"]
        assert abs(r_lin - 1.0) > 1e-7, (
            f"IC-K5 FAIL {spec.name} {t0}->{t1}: all_linear R={r_lin} (possible stale/duplicate ckpt!)"
        )

    return {
        "t0": t0,
        "t1": t1,
        "delta": t1 - t0,
        "rev0": rev0,
        "rev1": rev1,
        "pair_tag": pair_tag,
        "tau0": tau0,
        "tau1": tau1,
        "d_tau": d_tau,
        "D": D,
        "lr0": lr0,
        "lr1": lr1,
        "alt_D": alt_D,
        "ic_k2_fp16_rt_max_diff": fp16_rt_max_diff,
        "ic_k2_checked_keys": fp16_checked_keys,
        "ic_k4_qkv_max_err": qkv_check_max_err if spec.family == "pythia" else None,
        "groups": group_summary,
        "matrices": matrices,
    }


def check_self_identity_ic_k1(spec: ModelSpec, sd0: Dict[str, torch.Tensor]) -> float:
    """IC-K1: self-comparison R = 1, cos = 1, norm_ratio = 1 on sampled tensors."""
    keys = sorted(sd0.keys())
    sample = []
    for want in ("w_q", "w_up", "embed_in", "lm_head"):
        for k in keys:
            role, *_ = classify_key(spec, k)
            if role == want:
                sample.append(k)
                break
    max_err = 0.0
    for k in sample:
        st = _pair_stats_tensor(sd0[k], sd0[k], compute_rows=False)
        err = max(abs(st["R"] - 1.0), abs(st["cos"] - 1.0), abs(st["norm_ratio"] - 1.0))
        max_err = max(max_err, err)
        assert err <= 1e-12, f"IC-K1 FAIL {spec.name} {k}: err={err}"
    return max_err


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def git_short_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_model(
    spec: ModelSpec,
    out_dir: Path,
    cache_root: Path,
    downloader: str,
    prefetch_workers: int,
    keep_model_cache_until_done: bool,
    smoke: bool = False,
) -> None:
    print(f"\n==================== {spec.name} ({spec.repo_id}) ====================", flush=True)
    lr_arr = make_lr_array(spec)
    tau_arr = make_tau_array(lr_arr, spec.wd)
    ic_k3 = verify_schedule_ic_k3(spec, lr_arr, tau_arr)
    print(f"  [IC-K3 PASS] tau_end={ic_k3['tau_end']:.4f} (ref {ic_k3['ref_tau_end']:.4f}), "
          f"max_d_diff={ic_k3['max_exact_vs_exp_sum_diff']:.2e}", flush=True)

    alt_taus: Dict[str, np.ndarray] = {}
    for alr in spec.alt_peak_lrs:
        alr_arr = make_lr_array(spec, peak_lr_override=alr)
        alt_taus[f"peak_{alr:.1e}"] = make_tau_array(alr_arr, spec.wd)

    step_to_rev = fetch_step_to_rev(spec)

    # Assemble per-t0 target list (including extra_pairs)
    starts_map: Dict[int, List[Tuple[int, str]]] = {}
    for t0, t1s in spec.starts.items():
        if smoke and len(starts_map) >= 1:
            break
        lst = t1s[:2] if smoke else t1s
        starts_map[t0] = [(t1, "grid") for t1 in lst]
    if not smoke:
        for t0, t1, tag in spec.extra_pairs:
            starts_map.setdefault(t0, [])
            if all(x != t1 for x, _ in starts_map[t0]):
                starts_map[t0].append((t1, tag))
                starts_map[t0].sort()

    # Check which t0 outputs already exist
    pending_t0s = []
    for t0 in sorted(starts_map.keys()):
        out_path = out_dir / f"{spec.name}_t{t0}.json"
        if out_path.exists():
            print(f"  [SKIP] {out_path.name} already exists", flush=True)
        else:
            pending_t0s.append(t0)
    if not pending_t0s:
        print(f"  [DONE] All starts for {spec.name} already completed.", flush=True)
        return

    # Verify all needed steps exist in HF refs
    needed_steps = sorted({t0 for t0 in pending_t0s} | {t1 for t0 in pending_t0s for t1, _ in starts_map[t0]})
    for st in needed_steps:
        assert st in step_to_rev, f"Missing HF revision for {spec.repo_id} step {st}"
    print(f"  Pending starts={pending_t0s}, total unique ckpts={len(needed_steps)}, "
          f"downloader={downloader}, cache_mode={'model' if keep_model_cache_until_done else 'stream'}", flush=True)

    # Count how many times each step is still needed (for safe streaming deletion)
    ref_count: Dict[int, int] = {}
    for t0 in pending_t0s:
        ref_count[t0] = ref_count.get(t0, 0) + 1
        for t1, _ in starts_map[t0]:
            ref_count[t1] = ref_count.get(t1, 0) + 1

    model_cache = cache_root / spec.name
    model_cache.mkdir(parents=True, exist_ok=True)
    # Keep hf_xet cache inside model_cache so it is purged per model
    xet_dir = model_cache / "_xet_cache"
    xet_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_XET_CACHE"] = str(xet_dir)

    def _release(step: int) -> None:
        ref_count[step] -= 1
        if not keep_model_cache_until_done and ref_count[step] <= 0:
            d = model_cache / step_to_rev[step]
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)

    try:
        if keep_model_cache_until_done:
            # Download all unique needed checkpoints with prefetch_workers (great for Pythia on s82)
            t_dl0 = time.time()
            print(f"  Downloading {len(needed_steps)} unique checkpoints with {prefetch_workers} workers...", flush=True)
            done_cnt = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_workers) as ex:
                futs = {
                    ex.submit(download_checkpoint, spec, st, step_to_rev[st], model_cache, downloader): st
                    for st in needed_steps
                }
                for fut in concurrent.futures.as_completed(futs):
                    st = futs[fut]
                    fut.result()
                    done_cnt += 1
                    if done_cnt % 4 == 0 or done_cnt == len(needed_steps):
                        print(f"    downloaded {done_cnt}/{len(needed_steps)} (latest step {st}, {time.time()-t_dl0:.1f}s)", flush=True)

        ic_k4_unit = verify_qkv_split_ic_k4_unit() if spec.family == "pythia" else None
        fp16_done = False

        for t0 in pending_t0s:
            out_path = out_dir / f"{spec.name}_t{t0}.json"
            started_utc = utc_now()
            t_start_wall = time.time()
            rev0 = step_to_rev[t0]
            targets = starts_map[t0]
            print(f"  --- Start t0={t0} ({rev0}, tau0={tau_arr[t0]:.3f}, n_targets={len(targets)}) ---", flush=True)

            # In streaming mode, prefetch anchor + targets with bounded pool
            with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_workers if not keep_model_cache_until_done else 1) as ex:
                def _get_ckpt_dir(st: int) -> Path:
                    return download_checkpoint(spec, st, step_to_rev[st], model_cache, downloader)

                futs_map: Dict[int, concurrent.futures.Future] = {}
                if not keep_model_cache_until_done:
                    futs_map[t0] = ex.submit(_get_ckpt_dir, t0)
                    for t1, _ in targets[:prefetch_workers]:
                        futs_map[t1] = ex.submit(_get_ckpt_dir, t1)
                    dir0 = futs_map[t0].result()
                else:
                    dir0 = model_cache / rev0

                raw0, skipped0 = load_checkpoint_tensors(spec, dir0)
                sd0 = expand_pythia_qkv(spec, raw0)
                del raw0
                ic_k1_err = check_self_identity_ic_k1(spec, sd0)
                print(f"    [IC-K1 PASS] t0={t0} self-id max_err={ic_k1_err:.2e} (keys={len(sd0)}, skipped={len(skipped0)})", flush=True)

                pairs_out = []
                for idx_i, (t1, ptag) in enumerate(targets):
                    rev1 = step_to_rev[t1]
                    if not keep_model_cache_until_done:
                        # Queue one ahead
                        nxt = idx_i + prefetch_workers
                        if nxt < len(targets):
                            nt1 = targets[nxt][0]
                            if nt1 not in futs_map:
                                futs_map[nt1] = ex.submit(_get_ckpt_dir, nt1)
                        dir1 = futs_map[t1].result()
                    else:
                        dir1 = model_cache / rev1

                    tc0 = time.time()
                    raw1, skipped1 = load_checkpoint_tensors(spec, dir1)
                    assert skipped0 == skipped1, f"IC-K5 FAIL skipped mismatch {skipped0} vs {skipped1}"
                    sd1 = expand_pythia_qkv(spec, raw1)
                    del raw1

                    rec = compute_pair_record(
                        spec=spec,
                        t0=t0,
                        t1=t1,
                        rev0=rev0,
                        rev1=rev1,
                        sd0=sd0,
                        sd1=sd1,
                        lr_arr=lr_arr,
                        tau_arr=tau_arr,
                        alt_taus=alt_taus,
                        pair_tag=ptag,
                        run_fp16_ic=(not fp16_done),
                    )
                    if not fp16_done:
                        fp16_done = True
                        print(f"    [IC-K2 PASS] fp16 round-trip max_diff={rec['ic_k2_fp16_rt_max_diff']:.2e}", flush=True)
                    del sd1
                    _release(t1)

                    r_lin = rec["groups"]["all_linear_blocks"]["R"]
                    c_lin = rec["groups"]["all_linear_blocks"]["cos"]
                    print(f"    [{idx_i+1}/{len(targets)}] {t0}->{t1} ({ptag}) D={rec['D']:.4f} "
                          f"R_lin={r_lin:.4f} cos_lin={c_lin:.4f} ({time.time()-tc0:.1f}s)", flush=True)
                    pairs_out.append(rec)

                del sd0
                _release(t0)

            finished_utc = utc_now()
            payload = {
                "schema_version": "card_k_v1",
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "elapsed_s": round(time.time() - t_start_wall, 2),
                "hostname": socket.gethostname(),
                "git_commit": git_short_head(),
                "python_version": platform.python_version(),
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "model": spec.name,
                "family": spec.family,
                "repo_id": spec.repo_id,
                "file_kind": spec.file_kind,
                "smoke": smoke,
                "config": {
                    "n_steps": spec.n_steps,
                    "peak_lr": spec.peak_lr,
                    "min_ratio": spec.min_ratio,
                    "warmup_steps": spec.warmup_steps,
                    "decay_steps": spec.decay_steps,
                    "wd": spec.wd,
                    "tok_per_step": spec.tok_per_step,
                    "n_layers": spec.n_layers,
                    "d_model": spec.d_model,
                    "n_heads": spec.n_heads,
                    "neox_lr": spec.neox_lr,
                    "decay_embeddings": spec.decay_embeddings,
                    "decay_norm_and_bias": spec.decay_norm_and_bias,
                    "alt_peak_lrs": list(spec.alt_peak_lrs),
                },
                "t0": t0,
                "rev0": rev0,
                "start_tag": spec.start_tags.get(t0, "extra"),
                "tau0": float(tau_arr[t0]),
                "post_transient_tau_ge_2": bool(tau_arr[t0] >= 2.0),
                "skipped_buffers": skipped0,
                "integrity_checks": {
                    "ic_k1_self_id_max_err": ic_k1_err,
                    "ic_k3_schedule": ic_k3,
                    "ic_k4_qkv_unit_err": ic_k4_unit,
                },
                "pairs": pairs_out,
            }
            tmp_out = out_path.with_suffix(".json.tmp")
            tmp_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_out.rename(out_path)
            print(f"  [SAVED] {out_path} ({time.time()-t_start_wall:.1f}s)", flush=True)
    finally:
        # Always purge model_cache after finishing (or failing cleanly with incremental outputs saved)
        shutil.rmtree(model_cache, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Card K weight-forgetting scanner")
    ap.add_argument("--models", nargs="+", required=True, choices=list(MODEL_SPECS.keys()))
    ap.add_argument("--out-dir", type=Path, default=Path("work/v3_card_k"))
    ap.add_argument("--cache-root", type=Path, default=Path("/tmp/cardk_cache"))
    ap.add_argument("--downloader", choices=["auto", "hf_hub", "curl"], default="auto")
    ap.add_argument("--prefetch-workers", type=int, default=2)
    ap.add_argument("--keep-model-cache", action="store_true",
                    help="Download all unique ckpts for current model before computing, then purge per model")
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="Only run 1 start x 2 targets per model")
    args = ap.parse_args()

    torch.set_num_threads(args.num_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_root.mkdir(parents=True, exist_ok=True)

    print(f"Card K scanner starting at {utc_now()} | host={socket.gethostname()} | "
          f"HAS_HF_HUB={HAS_HF_HUB} | HAS_SAFETENSORS={HAS_SAFETENSORS} | models={args.models}", flush=True)
    t_all = time.time()
    for m in args.models:
        run_model(
            spec=MODEL_SPECS[m],
            out_dir=args.out_dir,
            cache_root=args.cache_root,
            downloader=args.downloader,
            prefetch_workers=args.prefetch_workers,
            keep_model_cache_until_done=args.keep_model_cache,
            smoke=args.smoke,
        )
    print(f"\nALL REQUESTED MODELS DONE at {utc_now()} in {(time.time()-t_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
