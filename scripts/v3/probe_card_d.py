#!/usr/bin/env python3
"""Tycho Survey v3 — Card D: Layer-0 Dependence vs. Embedding-to-Block-0 Scale Ratio.

Unified, IC-verified probe supporting:
  - Test 1A (`--mode rms_only`): STRICTLY BLIND measurement of rms0, rms1, rms1/rms0,
    and ||Δh_0,attn|| / ||h_0||, ||Δh_0,mlp|| / ||h_0||. Raises an internal sentinel
    immediately after Layer 0 so logits/loss/ablations are NEVER computed before
    predictions are committed.
  - Test 1B & Test 3 (`--mode ablate`): Full-model CE, zero-ablation and mean-ablation
    ΔCE (nats) and Δpartial_r(bg | uni) for Attn_0, MLP_0, Block_0 (and optional Attn_1, MLP_1),
    plus empty_model, keep-only-MLP_0, keep-only-Attn_0, keep-only-Block_0.
  - Test 2 (`--stage2-ckpt <path>`): Exact same metrics on our custom 89M `train_stage2.py`
    checkpoints (`post_olmo2`, `post_olmo2_nowd`, `post_olmo2_wd02`, `post_scale_emb`).

Supports HF model types: `gpt_neox`, `olmo`, `olmo2`, `qwen2`, `qwen3`, `llama`, `granite`, `exaone4`.
Reads raw WikiText-103 text (`wt103_val.txt`, `wt103_train_62mb.txt`) exported from `Salesforce/wikitext`
so `s82` (without `datasets`) and `s7` produce identical streams, and builds/caches per-tokenizer
smoothed empirical unigram + bigram surprisals (`10M` train tokens, Dirichlet α = 10.0).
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


class _StopAfterLayer0(Exception):
    """Sentinel raised inside Layer-0 forward hook in `--mode rms_only`."""


class Layer0Adapter:
    """Architecture-unified adapter for Layer 0 (and all-layer residual zeroing)."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.model_type = str(getattr(model.config, "model_type", "unknown"))
        if self.model_type == "gpt_neox":
            self.layers = list(model.gpt_neox.layers)
            self.final_norm = model.gpt_neox.final_layer_norm
        elif self.model_type in ("olmo", "olmo2", "qwen2", "qwen3", "llama", "granite", "exaone4"):
            self.layers = list(model.model.layers)
            self.final_norm = model.model.norm
        else:
            raise ValueError(f"Unsupported model_type={self.model_type!r}")
        self.n_layers = len(self.layers)
        self.d_model = int(model.config.hidden_size)
        self.lm_head = model.get_output_embeddings()
        self.res_mult = float(getattr(model.config, "residual_multiplier", 1.0)) if self.model_type == "granite" else 1.0
        self.logit_scale = float(getattr(model.config, "logits_scaling", 1.0)) if self.model_type == "granite" else 1.0

    def write_modules(self, layer: nn.Module) -> tuple[nn.Module, nn.Module]:
        """Return (attn_write_mod, mlp_write_mod) whose outputs (times res_mult) add to the residual stream."""
        if self.model_type == "gpt_neox":
            return layer.attention, layer.mlp
        if self.model_type in ("olmo", "qwen2", "qwen3", "llama", "granite"):
            return layer.self_attn, layer.mlp
        if self.model_type in ("olmo2", "exaone4"):
            # Post-RMSNorm: exact tensors added to residual stream are outputs of post-*_layernorm
            return layer.post_attention_layernorm, layer.post_feedforward_layernorm
        raise AssertionError


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(np.float64).ravel()
    bb = b.astype(np.float64).ravel()
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    den = math.sqrt(float((aa * aa).sum() * (bb * bb).sum()))
    return 0.0 if den < 1e-15 else float((aa * bb).sum() / den)


def partial_pearson_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    rxy = pearson_r(x, y)
    rxz = pearson_r(x, z)
    ryz = pearson_r(y, z)
    den = math.sqrt(max((1.0 - rxz * rxz) * (1.0 - ryz * ryz), 1e-15))
    return float((rxy - rxz * ryz) / den)


def _unpack(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


def _repack(out: Any, new_t: torch.Tensor) -> Any:
    return (new_t,) + out[1:] if isinstance(out, tuple) else new_t


def build_val_seqs_only(tok: Any, val_txt: Path, n_seqs: int, seq_len: int) -> np.ndarray:
    text = val_txt.read_text(encoding="utf-8")
    ids = tok.encode(text, add_special_tokens=False)
    need = n_seqs * seq_len
    assert len(ids) >= need, f"val_txt too short: {len(ids)} < {need}"
    return np.array(ids[:need], dtype=np.int64).reshape(n_seqs, seq_len)


def build_or_load_wt103_pack(
    tok: Any,
    tag: str,
    val_txt: Path,
    train_txt: Path,
    cache_dir: Path,
    n_seqs: int = 256,
    seq_len: int = 128,
    bg_tokens: int = 10_000_000,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = tag.replace("/", "__")
    cpath = cache_dir / f"wt103_pack_{safe_tag}_{n_seqs}x{seq_len}.json"
    if cpath.exists():
        return json.load(open(cpath))

    eval_seqs = build_val_seqs_only(tok, val_txt, n_seqs, seq_len)
    prev_set = set(int(x) for x in eval_seqs[:, :-1].reshape(-1).tolist())
    pair_counts: Counter = Counter()
    uni_counts: Counter = Counter()
    total_bg = 0

    lines = train_txt.read_text(encoding="utf-8").splitlines()
    step_lines = 512
    for i0 in range(0, len(lines), step_lines):
        chunk_txt = "\n".join(lines[i0 : i0 + step_lines])
        ids = tok.encode(chunk_txt, add_special_tokens=False)
        total_bg += len(ids)
        uni_counts.update(ids)
        for j in range(len(ids) - 1):
            a = ids[j]
            if a in prev_set:
                pair_counts[(a, ids[j + 1])] += 1
        if total_bg >= bg_tokens:
            break

    V = max(len(tok), int(eval_seqs.max()) + 1)
    alpha = 10.0
    bg_surp = np.zeros((n_seqs, seq_len - 1), dtype=np.float32)
    uni_surp = np.zeros((n_seqs, seq_len - 1), dtype=np.float32)
    seen = 0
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
                seen += 1

    pack = {
        "tag": safe_tag,
        "bg_train_tokens": int(total_bg),
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "seen_bigram_frac": round(seen / (n_seqs * (seq_len - 1)), 4),
        "uni_ce": round(float(uni_surp.mean()), 5),
        "bg_ce": round(float(bg_surp.mean()), 5),
        "eval_seqs": eval_seqs.tolist(),
        "uni_surp": np.round(uni_surp, 5).tolist(),
        "bg_surp": np.round(bg_surp, 5).tolist(),
    }
    with open(cpath, "w") as f:
        json.dump(pack, f)
    print(f"[card_d] Built {cpath.name}: train={total_bg:,} tok, seen_bg={pack['seen_bigram_frac']:.3f}", flush=True)
    return pack


def load_hf_model_safe(model_id: str, revision: str, device: torch.device, dtype: torch.dtype) -> tuple[Any, nn.Module]:
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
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
        load_source, revision=load_rev, dtype=dtype, low_cpu_mem_usage=True
    ).to(device).eval()
    return tok, model


@torch.no_grad()
def measure_layer0_rms(model: nn.Module, adapter: Layer0Adapter, inp: torch.Tensor, device: torch.device, chunk: int = 16) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Strictly blind Layer-0 RMS & write-ratio measurement. Stops execution right after Layer 0."""
    N, T = inp.shape
    d = adapter.d_model
    layer0 = adapter.layers[0]
    m_a, m_m = adapter.write_modules(layer0)
    rm = adapter.res_mult

    ss_h0 = 0.0
    ss_h1 = 0.0
    ss_dh0 = 0.0
    ss_da0 = 0.0
    ss_dm0 = 0.0
    sum_da0 = torch.zeros(d, dtype=torch.float64)
    sum_dm0 = torch.zeros(d, dtype=torch.float64)
    max_closure_err = 0.0
    cur: dict[str, torch.Tensor] = {}

    def _pre(_m, args, kwargs=None):
        h = args[0] if len(args) > 0 else kwargs["hidden_states"]
        cur["h0"] = h.detach().float()

    def _ha(_m, _i, out):
        cur["da"] = _unpack(out).detach().float() * rm

    def _hm(_m, _i, out):
        cur["dm"] = _unpack(out).detach().float() * rm

    def _post(_m, _i, out):
        cur["h1"] = _unpack(out).detach().float()
        raise _StopAfterLayer0()

    hks = [
        layer0.register_forward_pre_hook(_pre, with_kwargs=True),
        m_a.register_forward_hook(_ha),
        m_m.register_forward_hook(_hm),
        layer0.register_forward_hook(_post),
    ]
    try:
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            bc = inp[s0:s1].to(device)
            cur.clear()
            try:
                model(input_ids=bc, use_cache=False)
            except _StopAfterLayer0:
                pass
            h0, da, dm, h1 = cur["h0"], cur["da"], cur["dm"], cur["h1"]
            err = float((h1 - (h0 + da + dm)).abs().max().item() / max(h1.abs().max().item(), 1e-6))
            max_closure_err = max(max_closure_err, err)
            dh0 = h1 - h0
            ss_h0 += float(h0.double().pow(2).sum().item())
            ss_h1 += float(h1.double().pow(2).sum().item())
            ss_dh0 += float(dh0.double().pow(2).sum().item())
            ss_da0 += float(da.double().pow(2).sum().item())
            ss_dm0 += float(dm.double().pow(2).sum().item())
            sum_da0 += da.double().sum(dim=(0, 1)).cpu()
            sum_dm0 += dm.double().sum(dim=(0, 1)).cpu()
    finally:
        for hk in hks:
            hk.remove()

    # For bf16 models residual addition rounding is ~1e-2 max-abs; for fp32 it is < 1e-4
    tot = float(N * T * d)
    rms0 = math.sqrt(ss_h0 / tot)
    rms1 = math.sqrt(ss_h1 / tot)
    rms_dh0 = math.sqrt(ss_dh0 / tot)
    rms_da0 = math.sqrt(ss_da0 / tot)
    rms_dm0 = math.sqrt(ss_dm0 / tot)
    ntok = float(N * T)
    mean_da0 = (sum_da0 / ntok).float()
    mean_dm0 = (sum_dm0 / ntok).float()

    # Check raw write mean unscaled by res_mult so mean-ablation hooks inject exact mean output of m_a / m_m
    stats = {
        "n_tokens": int(N * T),
        "rms0": round(rms0, 6),
        "rms1": round(rms1, 6),
        "rms1_over_rms0": round(rms1 / max(rms0, 1e-12), 4),
        "rms_dh0_over_rms0": round(rms_dh0 / max(rms0, 1e-12), 4),
        "rms_da0_over_rms0": round(rms_da0 / max(rms0, 1e-12), 4),
        "rms_dm0_over_rms0": round(rms_dm0 / max(rms0, 1e-12), 4),
        "ic_d0_closure_rel_err": round(max_closure_err, 6),
        "res_mult": rm,
    }
    return stats, mean_da0 / rm, mean_dm0 / rm


@torch.no_grad()
def run_hf(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    tok, model = load_hf_model_safe(args.model, args.revision, device, dtype)
    adapter = Layer0Adapter(model)
    t_load = time.perf_counter() - t0

    tol_closure = 1e-4 if dtype == torch.float32 else 2e-2
    if args.mode == "rms_only":
        eval_seqs = build_val_seqs_only(tok, args.val_txt, args.n_seqs, args.seq_len)
        inp = torch.tensor(eval_seqs, dtype=torch.long)
        rms_stats, _, _ = measure_layer0_rms(model, adapter, inp, device, chunk=args.chunk)
        assert rms_stats["ic_d0_closure_rel_err"] < tol_closure, f"IC-D0 fail: {rms_stats}"
        rec = {
            "mode": "rms_only",
            "model_id": args.model,
            "revision": args.revision,
            "model_type": adapter.model_type,
            "n_layers": adapter.n_layers,
            "d_model": adapter.d_model,
            "dtype": args.dtype,
            "tie_word_embeddings": bool(getattr(model.config, "tie_word_embeddings", False)),
            "embedding_multiplier": getattr(model.config, "embedding_multiplier", None),
            "residual_multiplier": getattr(model.config, "residual_multiplier", None),
            "load_s": round(t_load, 2),
            "total_s": round(time.perf_counter() - t0, 2),
            "layer0_rms": rms_stats,
        }
        out_p = args.out_dir / f"rms__{args.model.replace('/', '__')}__{args.revision}.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rec, indent=2) + "\n")
        print(
            f"RMS_ONLY {args.model:34s} ({adapter.model_type:8s}, {rec['total_s']:5.1f}s) | "
            f"rms0={rms_stats['rms0']:.5f} rms1={rms_stats['rms1']:.5f} ratio={rms_stats['rms1_over_rms0']:.3f}x | "
            f"da0/r0={rms_stats['rms_da0_over_rms0']:.3f} dm0/r0={rms_stats['rms_dm0_over_rms0']:.3f} | ic={rms_stats['ic_d0_closure_rel_err']:.2e}",
            flush=True,
        )
        return

    # `--mode ablate`
    tok_tag = args.tok_tag or args.model
    pack = build_or_load_wt103_pack(tok, tok_tag, args.val_txt, args.train_txt, args.cache_dir, args.n_seqs, args.seq_len)
    inp = torch.tensor(pack["eval_seqs"], dtype=torch.long)
    uni_surp = np.array(pack["uni_surp"], dtype=np.float32)
    bg_surp = np.array(pack["bg_surp"], dtype=np.float32)
    N, T = inp.shape

    rms_stats, mean_da0, mean_dm0 = measure_layer0_rms(model, adapter, inp, device, chunk=args.chunk)
    assert rms_stats["ic_d0_closure_rel_err"] < tol_closure, f"IC-D0 fail: {rms_stats}"
    mean_da0_d = mean_da0.to(device=device, dtype=dtype).view(1, 1, -1)
    mean_dm0_d = mean_dm0.to(device=device, dtype=dtype).view(1, 1, -1)

    def _eval(zero_set: set[tuple[int, str]], mean_map: dict[tuple[int, str], torch.Tensor] | None = None, capture_h0_direct: bool = False) -> dict[str, Any]:
        surp = np.empty((N, T - 1), dtype=np.float32)
        h0_direct_ce = 0.0
        h0_buf: list[torch.Tensor] = []
        hks = []
        if capture_h0_direct:
            def _cap_pre(_m, args, kwargs=None):
                h = args[0] if len(args) > 0 else kwargs["hidden_states"]
                h0_buf.append(h[:, :-1, :].detach())
            hks.append(adapter.layers[0].register_forward_pre_hook(_cap_pre, with_kwargs=True))
        for l, layer in enumerate(adapter.layers):
            m_a, m_m = adapter.write_modules(layer)
            for kind, mod in (("attn", m_a), ("mlp", m_m)):
                if (l, kind) in zero_set:
                    hks.append(mod.register_forward_hook(lambda _m, _i, out: _repack(out, torch.zeros_like(_unpack(out)))))
                elif mean_map and (l, kind) in mean_map:
                    mv = mean_map[(l, kind)]
                    def _mk(v: torch.Tensor):
                        return lambda _m, _i, out: _repack(out, v.expand_as(_unpack(out)))
                    hks.append(mod.register_forward_hook(_mk(mv)))
        try:
            for s0 in range(0, N, args.chunk):
                s1 = min(N, s0 + args.chunk)
                bc = inp[s0:s1].to(device)
                tgt = bc[:, 1:]
                lg = model(input_ids=bc, use_cache=False).logits[:, :-1, :].float()
                surp[s0:s1] = torch.nn.functional.cross_entropy(
                    lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none"
                ).view(s1 - s0, T - 1).cpu().numpy()
                if capture_h0_direct:
                    h0_c = h0_buf.pop(0)
                    lg0 = (adapter.lm_head(adapter.final_norm(h0_c)) / adapter.logit_scale).float()
                    h0_direct_ce += float(torch.nn.functional.cross_entropy(
                        lg0.reshape(-1, lg0.size(-1)), tgt.reshape(-1), reduction="sum"
                    ).item())
        finally:
            for hk in hks:
                hk.remove()
        res = {
            "ce": round(float(surp.mean()), 5),
            "bigram_r": round(pearson_r(surp, bg_surp), 5),
            "partial_r": round(partial_pearson_r(surp, bg_surp, uni_surp), 5),
        }
        if capture_h0_direct:
            res["direct_h0_ce"] = round(h0_direct_ce / (N * (T - 1)), 5)
        return res

    L = adapter.n_layers
    all_mods = {(l, k) for l in range(L) for k in ("attn", "mlp")}
    full = _eval(set())
    empty = _eval(all_mods, capture_h0_direct=True)
    ic_empty_err = abs(empty["ce"] - empty["direct_h0_ce"])
    assert ic_empty_err < (1e-3 if dtype == torch.float32 else 0.05), f"IC-D1 fail: {ic_empty_err}"

    abl_z_a0 = _eval({(0, "attn")})
    abl_z_m0 = _eval({(0, "mlp")})
    abl_z_b0 = _eval({(0, "attn"), (0, "mlp")})
    abl_m_a0 = _eval(set(), {(0, "attn"): mean_da0_d})
    abl_m_m0 = _eval(set(), {(0, "mlp"): mean_dm0_d})
    abl_m_b0 = _eval(set(), {(0, "attn"): mean_da0_d, (0, "mlp"): mean_dm0_d})
    abl_z_m1 = _eval({(1, "mlp")}) if L > 1 else None
    keep_m0 = _eval(all_mods - {(0, "mlp")})
    keep_a0 = _eval(all_mods - {(0, "attn")})
    keep_b0 = _eval(all_mods - {(0, "attn"), (0, "mlp")})

    def _d(x: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        return {**x, "delta_ce": round(x["ce"] - ref["ce"], 5), "delta_pr": round(x["partial_r"] - ref["partial_r"], 5)}

    rec = {
        "mode": "ablate",
        "model_id": args.model,
        "revision": args.revision,
        "model_type": adapter.model_type,
        "n_layers": L,
        "d_model": adapter.d_model,
        "dtype": args.dtype,
        "n_seqs": N,
        "seq_len": T,
        "seen_bigram_frac": pack["seen_bigram_frac"],
        "wt103_uni_ce": pack["uni_ce"],
        "wt103_bg_ce": pack["bg_ce"],
        "ic_d0_closure_rel_err": rms_stats["ic_d0_closure_rel_err"],
        "ic_d1_empty_ce_err": round(ic_empty_err, 6),
        "total_s": round(time.perf_counter() - t0, 2),
        "layer0_rms": rms_stats,
        "full": full,
        "empty": empty,
        "zero_ablate_attn0": _d(abl_z_a0, full),
        "zero_ablate_mlp0": _d(abl_z_m0, full),
        "zero_ablate_block0": _d(abl_z_b0, full),
        "mean_ablate_attn0": _d(abl_m_a0, full),
        "mean_ablate_mlp0": _d(abl_m_m0, full),
        "mean_ablate_block0": _d(abl_m_b0, full),
        "zero_ablate_mlp1": None if abl_z_m1 is None else _d(abl_z_m1, full),
        "keep_only_mlp0": _d(keep_m0, empty),
        "keep_only_attn0": _d(keep_a0, empty),
        "keep_only_block0": _d(keep_b0, empty),
    }
    out_p = args.out_dir / f"abl__{args.model.replace('/', '__')}__{args.revision}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"ABLATE {args.model:30s} @{args.revision[:24]:24s} ({rec['total_s']:5.1f}s) | "
        f"r1/r0={rms_stats['rms1_over_rms0']:5.2f}x | full_ce={full['ce']:.3f} | "
        f"zA0={rec['zero_ablate_attn0']['delta_ce']:+.2f} zM0={rec['zero_ablate_mlp0']['delta_ce']:+.2f} "
        f"zB0={rec['zero_ablate_block0']['delta_ce']:+.2f} | "
        f"mA0={rec['mean_ablate_attn0']['delta_ce']:+.2f} mM0={rec['mean_ablate_mlp0']['delta_ce']:+.2f} | "
        f"emp_pr={empty['partial_r']:+.3f} d_keepM0={rec['keep_only_mlp0']['delta_pr']:+.3f} d_zM0_pr={rec['zero_ablate_mlp0']['delta_pr']:+.3f}",
        flush=True,
    )
    del model
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rms_only", "ablate"], required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--revision", type=str, default="main")
    ap.add_argument("--tok-tag", type=str, default=None)
    ap.add_argument("--val-txt", type=Path, required=True)
    ap.add_argument("--train-txt", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=Path("work/v3_card_d/wt103_cache"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-seqs", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    args = ap.parse_args()
    if args.mode == "ablate":
        assert args.train_txt is not None, "--train-txt required in ablate mode"
    run_hf(args)


if __name__ == "__main__":
    main()
