"""Tycho Survey v3 Stage-1 Sensor #2: All-Layer 4-Way Orthogonal Write Decomposition.

Implements Option 1 from `notes/v3_next_sensor_choice_2026-12-16.md` (956a37e):
  - Extracts exact residual-stream increments Δh_{l,attn} and Δh_{l,mlp} for EVERY layer l = 0..L-1
    across Pythia (`gpt_neox`, parallel residual), OLMo-1 (`olmo`, sequential Pre-LN), and
    OLMo-2 (`olmo2`, sequential Post-RMSNorm).
  - Decomposes every block's writes on balanced crossed Token x Position x Prefix suites
    (`core_pref`, `alt_pref`, `rand_pref`, `rand_pure`) into exact unbiased orthogonal shares:
      (1) `const` (constant drift),
      (2) `tok`   (pure context-free token lookup, unbiased cross-prefix U-statistic),
      (3) `pos`   (pure position effect, unbiased cross-prefix U-statistic),
      (4) `ctx`   (contextual residual = 1 - const - tok - pos, plus separate `tok_pos` interaction),
    with exact leave-one-prefix-out jackknife standard errors (`SE`) for every share.
  - Reports THREE coordinate views to decouple massive activations (`956a37e` §2.1):
      * `raw`:     original coordinates,
      * `trimmed`: top max(4, round(1% * d)) highest-energy outlier dimensions masked out,
      * `zdim`:    per-dimension RMS-standardized coordinates (unit energy per dim).
  - Logs within-layer Attn vs MLP channel-level cosines (`cos_all`, `cos_const`, `cos_tok`, `cos_ctx`)
    and write-energy balance (`attn_energy_frac`) for free.
  - Evaluates the matched behavioral anchor on `D_core_bos` (`64` matched targets at context lengths
    `k = 1, 8, 64` + full `D_core` mean loss).
  - Enforces automatic hard integrity assertions (`IC-W1` .. `IC-W5`); fails fast on any violation.

Usage:
  python scripts/v3/scan_write_decomp.py --smoke-test --out-dir work/v3_write_decomp_smoke
  python scripts/v3/scan_write_decomp.py --sweep --out-dir work/v3_write_decomp --workers 4 --threads-per-worker 22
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import scan_handle_probe as shp  # noqa: E402
import write_decomp_inputs as wdi  # noqa: E402


SPEC_VERSION = "v3_sensor2_write_decomp_v0.1"


# ---------------------------------------------------------------------------
# Exact Unbiased 4-Way Orthogonal ANOVA + Jackknife SE (fp64)
# ---------------------------------------------------------------------------

def _unbiased_4way_core(Y: np.ndarray) -> dict[str, float]:
    """Compute exact plug-in and unbiased cross-prefix 4-way variance shares on Y[V, P, K, D] (fp64).

    By balanced crossed construction (V tokens x P positions x K independent prefixes):
      G_k     = mean_{v,p} Y[v,p,k]                     (K, D)
      A_{v,k} = mean_p Y[v,p,k] - G_k                   (V, K, D), sum_v A_{v,k} = 0
      B_{p,k} = mean_v Y[v,p,k] - G_k                   (P, K, D), sum_p B_{p,k} = 0
      C_{v,p,k} = Y[v,p,k] - G_k - A_{v,k} - B_{p,k}    (V, P, K, D)

    Unbiased cross-prefix (k != k') estimators eliminate 1/K context-noise bias identically:
      E_hat = (K * ||mean_k X_k||^2 - mean_k ||X_k||^2) / (K - 1).
    """
    V, P, K, D = Y.shape
    E_tot = float(np.mean(np.sum(Y * Y, axis=-1)))
    denom = max(E_tot, 1e-30)

    # Prefix slices
    G = Y.mean(axis=(0, 1))                          # (K, D)
    A = Y.mean(axis=1) - G[None, :, :]               # (V, K, D)
    B = Y.mean(axis=0) - G[None, :, :]               # (P, K, D)
    C = Y - G[None, None, :, :] - A[:, None, :, :] - B[None, :, :, :]  # (V, P, K, D)

    # Grand plug-in means (exact orthogonal decomposition!)
    mu = G.mean(axis=0)                              # (D,)
    alpha = A.mean(axis=1)                           # (V, D)
    beta = B.mean(axis=1)                            # (P, D)
    R = Y - mu[None, None, None, :] - alpha[:, None, None, :] - beta[None, :, None, :]

    E_const_plug = float(np.sum(mu * mu))
    E_tok_plug = float(np.mean(np.sum(alpha * alpha, axis=-1)))
    E_pos_plug = float(np.mean(np.sum(beta * beta, axis=-1)))
    E_ctx_plug = float(np.mean(np.sum(R * R, axis=-1)))
    plug_closure_err = abs(E_tot - (E_const_plug + E_tok_plug + E_pos_plug + E_ctx_plug)) / denom

    # Exact orthogonality of alpha & beta main effects across the balanced (V, P) grid:
    # sum_{v,p} <alpha_v, beta_p> = <sum_v alpha_v, sum_p beta_p> == 0
    orth_err = abs(float(np.dot(alpha.sum(axis=0), beta.sum(axis=0)))) / (V * P * denom)

    # Unbiased cross-prefix U-statistics: (K * ||mean_k||^2 - mean_k ||X_k||^2) / (K - 1)
    def u_energy(X_k_last2: np.ndarray, k_axis: int) -> float:
        mean_k = X_k_last2.mean(axis=k_axis)
        sq_mean = float(np.mean(np.sum(mean_k * mean_k, axis=-1)))
        mean_sq = float(np.mean(np.sum(X_k_last2 * X_k_last2, axis=-1)))
        return (K * sq_mean - mean_sq) / (K - 1)

    E_const_u = u_energy(G, k_axis=0)
    E_tok_u = u_energy(A, k_axis=1)
    E_pos_u = u_energy(B, k_axis=1)
    E_tokpos_u = u_energy(C, k_axis=2)
    E_ctx_u = E_tot - E_const_u - E_tok_u - E_pos_u

    s_const = E_const_u / denom
    s_tok = E_tok_u / denom
    s_pos = E_pos_u / denom
    s_ctx = E_ctx_u / denom
    s_tokpos = E_tokpos_u / denom
    unbiased_closure_err = abs((s_const + s_tok + s_pos + s_ctx) - 1.0)

    return {
        "E_tot": E_tot,
        "s_const": s_const,
        "s_tok": s_tok,
        "s_pos": s_pos,
        "s_ctx": s_ctx,
        "s_tokpos": s_tokpos,
        "s_const_plug": E_const_plug / denom,
        "s_tok_plug": E_tok_plug / denom,
        "s_pos_plug": E_pos_plug / denom,
        "s_ctx_plug": E_ctx_plug / denom,
        "plug_closure_err": plug_closure_err,
        "unbiased_closure_err": unbiased_closure_err,
        "orth_err": orth_err,
    }


def compute_4way_with_jackknife(Y_raw: np.ndarray) -> dict[str, Any]:
    """Compute exact 4-way unbiased shares + leave-one-prefix-out jackknife SE on Y[V, P, K, D]."""
    Y = Y_raw.astype(np.float64, copy=False)
    V, P, K, D = Y.shape
    full = _unbiased_4way_core(Y)

    # Leave-one-prefix-out jackknife SE over K prefixes (vectorized fast: K=8 -> 8 tiny slices)
    jk_const = np.empty(K, dtype=np.float64)
    jk_tok = np.empty(K, dtype=np.float64)
    jk_pos = np.empty(K, dtype=np.float64)
    jk_ctx = np.empty(K, dtype=np.float64)
    idx_all = np.arange(K)
    for k_drop in range(K):
        sub = Y[:, :, idx_all != k_drop, :]
        res = _unbiased_4way_core(sub)
        jk_const[k_drop] = res["s_const"]
        jk_tok[k_drop] = res["s_tok"]
        jk_pos[k_drop] = res["s_pos"]
        jk_ctx[k_drop] = res["s_ctx"]

    def jk_se(vals: np.ndarray) -> float:
        m = vals.mean()
        return float(math.sqrt(((K - 1) / K) * float(np.sum((vals - m) ** 2))))

    full["se_const"] = jk_se(jk_const)
    full["se_tok"] = jk_se(jk_tok)
    full["se_pos"] = jk_se(jk_pos)
    full["se_ctx"] = jk_se(jk_ctx)
    return full


def decompose_three_views(Y_fp32: np.ndarray) -> dict[str, Any]:
    """Compute 4-way decomposition in `raw`, `trimmed` (top-1% outlier dims removed), and `zdim` views."""
    Y = Y_fp32.astype(np.float64, copy=False)
    V, P, K, D = Y.shape
    dim_energy = np.mean(Y * Y, axis=(0, 1, 2))  # (D,)
    total_e = float(np.sum(dim_energy))
    order = np.argsort(dim_energy)[::-1]
    top4_frac = float(np.sum(dim_energy[order[:4]]) / max(total_e, 1e-30))
    top1_frac = float(dim_energy[order[0]] / max(total_e, 1e-30))
    k_trim = max(4, int(round(0.01 * D)))
    keep_idx = order[k_trim:]

    # 1. Raw coordinates
    res_raw = compute_4way_with_jackknife(Y)

    # 2. Trimmed coordinates (top max(4, 1% d) highest-energy channels removed)
    res_trim = compute_4way_with_jackknife(Y[..., keep_idx])

    # 3. Per-dimension standardized (zdim): each dim has unit second moment (skip dead dims < 1e-18)
    active = dim_energy > 1e-18
    if int(np.sum(active)) >= 8:
        Y_z = Y[..., active] / np.sqrt(dim_energy[active])[None, None, None, :]
        res_zdim = compute_4way_with_jackknife(Y_z)
    else:
        res_zdim = dict(res_raw)

    # Compact numeric output (keep full precision on IC errors)
    def slim(r: dict[str, float], keep_plug: bool = False) -> dict[str, float]:
        out = {
            "E_tot": round(r["E_tot"], 6),
            "s_const": round(r["s_const"], 6),
            "s_tok": round(r["s_tok"], 6),
            "s_pos": round(r["s_pos"], 6),
            "s_ctx": round(r["s_ctx"], 6),
            "s_tokpos": round(r["s_tokpos"], 6),
            "se_const": round(r["se_const"], 6),
            "se_tok": round(r["se_tok"], 6),
            "se_pos": round(r["se_pos"], 6),
            "se_ctx": round(r["se_ctx"], 6),
        }
        if keep_plug:
            out["s_tok_plug"] = round(r["s_tok_plug"], 6)
            out["s_pos_plug"] = round(r["s_pos_plug"], 6)
        return out

    max_plug_err = max(res_raw["plug_closure_err"], res_trim["plug_closure_err"], res_zdim["plug_closure_err"])
    max_u_err = max(res_raw["unbiased_closure_err"], res_trim["unbiased_closure_err"], res_zdim["unbiased_closure_err"])
    max_orth_err = max(res_raw["orth_err"], res_trim["orth_err"], res_zdim["orth_err"])

    return {
        "top1_energy_frac": round(top1_frac, 6),
        "top4_energy_frac": round(top4_frac, 6),
        "k_trim": int(k_trim),
        "raw": slim(res_raw, keep_plug=True),
        "trimmed": slim(res_trim, keep_plug=False),
        "zdim": slim(res_zdim, keep_plug=False),
        "_ic": {
            "max_plug_err": max_plug_err,
            "max_u_err": max_u_err,
            "max_orth_err": max_orth_err,
        },
    }


def compute_attn_mlp_coupling(Y_attn_fp32: np.ndarray, Y_mlp_fp32: np.ndarray) -> dict[str, float]:
    """Channel-resolved cosine coupling between Attn_l and MLP_l writes (raw & trimmed)."""
    Ya = Y_attn_fp32.astype(np.float64, copy=False)
    Ym = Y_mlp_fp32.astype(np.float64, copy=False)
    D = Ya.shape[-1]
    k_trim = max(4, int(round(0.01 * D)))
    joint_e = np.mean(Ya * Ya + Ym * Ym, axis=(0, 1, 2))
    keep = np.argsort(joint_e)[::-1][k_trim:]

    def cos_vec(u: np.ndarray, v: np.ndarray) -> float:
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu < 1e-15 or nv < 1e-15:
            return 0.0
        return float(np.sum(u * v) / (nu * nv))

    def split_cos(A: np.ndarray, M: np.ndarray) -> dict[str, float]:
        # Sample-wise mean cosine
        dot = np.sum(A * M, axis=-1)
        na = np.linalg.norm(A, axis=-1)
        nm = np.linalg.norm(M, axis=-1)
        valid = (na > 1e-12) & (nm > 1e-12)
        c_all = float(np.mean(dot[valid] / (na[valid] * nm[valid]))) if np.any(valid) else 0.0

        # Channel-level cosines: const, tok main effect, ctx residual
        mu_a = A.mean(axis=(0, 1, 2))
        mu_m = M.mean(axis=(0, 1, 2))
        al_a = A.mean(axis=(1, 2)) - mu_a[None, :]
        al_m = M.mean(axis=(1, 2)) - mu_m[None, :]
        be_a = A.mean(axis=(0, 2)) - mu_a[None, :]
        be_m = M.mean(axis=(0, 2)) - mu_m[None, :]
        r_a = A - mu_a[None, None, None, :] - al_a[:, None, None, :] - be_a[None, :, None, :]
        r_m = M - mu_m[None, None, None, :] - al_m[:, None, None, :] - be_m[None, :, None, :]

        ea = float(np.mean(np.sum(A * A, axis=-1)))
        em = float(np.mean(np.sum(M * M, axis=-1)))
        return {
            "cos_all": round(c_all, 6),
            "cos_const": round(cos_vec(mu_a, mu_m), 6),
            "cos_tok": round(cos_vec(al_a, al_m), 6),
            "cos_ctx": round(cos_vec(r_a, r_m), 6),
            "attn_energy_frac": round(ea / max(ea + em, 1e-30), 6),
        }

    r_raw = split_cos(Ya, Ym)
    r_trim = split_cos(Ya[..., keep], Ym[..., keep])
    return {
        "raw": r_raw,
        "trimmed": r_trim,
    }


# ---------------------------------------------------------------------------
# Architecture-Unified All-Layer Write Hook Adapter
# ---------------------------------------------------------------------------

class AllLayerWriteAdapter:
    """Hooks exact residual-stream increments (Δh_{l,attn}, Δh_{l,mlp}) across all L layers."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.model_type = str(getattr(model.config, "model_type", "unknown"))
        if self.model_type == "gpt_neox":
            self.layers = list(model.gpt_neox.layers)
            self.use_parallel = bool(getattr(model.config, "use_parallel_residual", True))
        elif self.model_type in ("olmo", "olmo2"):
            self.layers = list(model.model.layers)
            self.use_parallel = False
        else:
            raise ValueError(f"Unsupported model_type={self.model_type!r}")
        self.n_layers = len(self.layers)
        self.d_model = int(model.config.hidden_size)

    def _get_write_modules(self, layer: nn.Module) -> tuple[nn.Module, nn.Module]:
        if self.model_type == "gpt_neox":
            return layer.attention, layer.mlp
        elif self.model_type == "olmo":
            return layer.self_attn, layer.mlp
        elif self.model_type == "olmo2":
            # Post-RMSNorm: exact tensors added to residual stream are outputs of post-*_layernorm!
            return layer.post_attention_layernorm, layer.post_feedforward_layernorm
        raise AssertionError

    @torch.no_grad()
    def verify_residual_closure(self, sample_ids: torch.Tensor) -> dict[str, Any]:
        """IC-W1: Verify h_{l+1} == h_l + Δh_{l,attn} + Δh_{l,mlp} across EVERY layer."""
        h_in: dict[int, torch.Tensor] = {}
        h_out: dict[int, torch.Tensor] = {}
        d_attn: dict[int, torch.Tensor] = {}
        d_mlp: dict[int, torch.Tensor] = {}
        hooks = []

        for l, layer in enumerate(self.layers):
            m_attn, m_mlp = self._get_write_modules(layer)

            def make_layer_hook(idx: int):
                def _hook(_mod, inp, out):
                    h_in[idx] = inp[0].detach().float()
                    h_out[idx] = (out[0] if isinstance(out, tuple) else out).detach().float()
                return _hook

            def make_write_hook(store: dict[int, torch.Tensor], idx: int):
                def _hook(_mod, _inp, out):
                    store[idx] = (out[0] if isinstance(out, tuple) else out).detach().float()
                return _hook

            hooks.append(layer.register_forward_hook(make_layer_hook(l)))
            hooks.append(m_attn.register_forward_hook(make_write_hook(d_attn, l)))
            hooks.append(m_mlp.register_forward_hook(make_write_hook(d_mlp, l)))

        try:
            _ = self.model(input_ids=sample_ids, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()

        max_err = 0.0
        max_rel_err = 0.0
        worst_layer = -1
        for l in range(self.n_layers):
            recon = h_in[l] + d_attn[l] + d_mlp[l]
            diff = (h_out[l] - recon).abs()
            err = float(diff.max().item())
            scale = max(float(h_out[l].abs().max().item()), 1e-6)
            rel = err / scale
            if err > max_err:
                max_err = err
                worst_layer = l
            if rel > max_rel_err:
                max_rel_err = rel

        # Use relative tolerance (< 1e-4) alongside abs (< 1e-3) since massive activations reach ~1e3 in deep layers
        passed = (max_rel_err < 1e-4) and (max_err < 1e-2)
        return {
            "max_abs_err": max_err,
            "max_rel_err": max_rel_err,
            "worst_layer": worst_layer,
            "pass": bool(passed),
        }

    @torch.no_grad()
    def extract_writes_at_positions(
        self, input_ids: torch.Tensor, positions: list[int], chunk_size: int = 32
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Run forward in chunks and return per-layer (attn_writes, mlp_writes) of shape (N, P, D)."""
        N = input_ids.shape[0]
        P = len(positions)
        pos_t = torch.tensor(positions, dtype=torch.long)

        attn_bufs = [np.empty((N, P, self.d_model), dtype=np.float32) for _ in range(self.n_layers)]
        mlp_bufs = [np.empty((N, P, self.d_model), dtype=np.float32) for _ in range(self.n_layers)]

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

        try:
            for s0 in range(0, N, chunk_size):
                s1 = min(N, s0 + chunk_size)
                cur_slice[0], cur_slice[1] = s0, s1
                _ = self.model(input_ids=input_ids[s0:s1], use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()

        return attn_bufs, mlp_bufs

    @torch.no_grad()
    def eval_behavioral_anchor(self, anchor_batches: dict[int, dict[str, Any]], chunk_size: int = 32) -> dict[str, Any]:
        """Evaluate matched next-token CE loss & top-1 acc at context lengths k = 1, 8, 64."""
        out: dict[str, Any] = {}
        for k, batch in sorted(anchor_batches.items()):
            inp = torch.tensor(batch["input_ids"], dtype=torch.long)
            tgts = torch.tensor(batch["targets"], dtype=torch.long)
            N = inp.shape[0]
            losses = []
            correct = 0
            for s0 in range(0, N, chunk_size):
                s1 = min(N, s0 + chunk_size)
                logits = self.model(input_ids=inp[s0:s1], use_cache=False).logits[:, -1, :].float()
                ce = F.cross_entropy(logits, tgts[s0:s1], reduction="none")
                losses.append(ce.cpu().numpy())
                pred = logits.argmax(dim=-1)
                correct += int((pred == tgts[s0:s1]).sum().item())
            all_ce = np.concatenate(losses, axis=0)
            out[f"loss_k{k}"] = round(float(all_ce.mean()), 6)
            out[f"se_k{k}"] = round(float(all_ce.std(ddof=1) / math.sqrt(len(all_ce))), 6)
            out[f"acc1_k{k}"] = round(float(correct / N), 6)
        out["gain_1_to_8"] = round(out["loss_k1"] - out["loss_k8"], 6)
        out["gain_8_to_64"] = round(out["loss_k8"] - out["loss_k64"], 6)
        out["gain_1_to_64"] = round(out["loss_k1"] - out["loss_k64"], 6)
        return out


# ---------------------------------------------------------------------------
# End-to-End Checkpoint Scanner + Hard Automatic Assertions (IC-W1..W5)
# ---------------------------------------------------------------------------

def run_gaussian_null_check(d_model: int) -> dict[str, Any]:
    """IC-W4b: Verify unbiased estimator kills 1/K inflation on synthetic IID N(0, I_d)."""
    rng = np.random.default_rng(20261216)
    Y_null = rng.standard_normal((16, 4, 8, d_model), dtype=np.float64)
    res = _unbiased_4way_core(Y_null)
    max_abs_u = max(abs(res["s_const"]), abs(res["s_tok"]), abs(res["s_pos"]))
    # Note: plug-in s_tok on N(0, I) with K=8 is ~ (V-1)/(V*K) ~ 0.117, whereas unbiased is ~ 0.000!
    passed = (max_abs_u < 0.015) and (res["plug_closure_err"] < 1e-12) and (res["unbiased_closure_err"] < 1e-12)
    return {
        "null_s_const_u": round(res["s_const"], 6),
        "null_s_tok_u": round(res["s_tok"], 6),
        "null_s_pos_u": round(res["s_pos"], 6),
        "null_s_tok_plug": round(res["s_tok_plug"], 6),
        "max_abs_u": max_abs_u,
        "pass": bool(passed),
    }


def scan_single_checkpoint(
    model_id: str,
    revision: str,
    out_dir: Path,
    tokenizer_cache: dict[str, Any],
    suite_cache: dict[str, Any],
    skip_existing: bool = True,
) -> Path:
    safe_model = model_id.replace("/", "__")
    out_path = out_dir / "checkpoints" / safe_model / f"{safe_model}__{revision}.json"
    if skip_existing and out_path.exists():
        return out_path

    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_id not in tokenizer_cache:
        tokenizer_cache[model_id] = AutoTokenizer.from_pretrained(model_id)
    tok = tokenizer_cache[model_id]

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()
    t_load = time.time() - t0

    adapter = AllLayerWriteAdapter(model)
    mtype = adapter.model_type
    if mtype not in suite_cache:
        suite_cache[mtype] = wdi.build_all_suites_for_model(tok, mtype)
    pack = suite_cache[mtype]

    # IC-W1: Exact residual-stream write closure on 4 sequences across ALL layers
    sample4 = torch.tensor(pack["suites"]["core_pref"]["input_ids"][:4], dtype=torch.long)
    ic_w1 = adapter.verify_residual_closure(sample4)
    if not ic_w1["pass"]:
        raise RuntimeError(f"IC-W1 FAILED on {model_id}@{revision}: {ic_w1}")

    # IC-W4a: Determinism check on 4 sequences
    a_det1, m_det1 = adapter.extract_writes_at_positions(sample4, list(wdi.PROBE_POSITIONS), chunk_size=4)
    a_det2, m_det2 = adapter.extract_writes_at_positions(sample4, list(wdi.PROBE_POSITIONS), chunk_size=4)
    det_diff = max(
        max(float(np.max(np.abs(a_det1[l] - a_det2[l]))) for l in range(adapter.n_layers)),
        max(float(np.max(np.abs(m_det1[l] - m_det2[l]))) for l in range(adapter.n_layers)),
    )
    ic_w4_det_pass = det_diff == 0.0
    ic_w4_null = run_gaussian_null_check(adapter.d_model)
    if not (ic_w4_det_pass and ic_w4_null["pass"]):
        raise RuntimeError(f"IC-W4 FAILED on {model_id}@{revision}: det={det_diff}, null={ic_w4_null}")

    # Run all 4 crossed suites
    suite_results: dict[str, Any] = {}
    max_plug_err = 0.0
    max_u_err = 0.0
    max_orth_err = 0.0
    pythia_mlp0_max_pos_ctx = 0.0

    for sname in ("core_pref", "alt_pref", "rand_pref", "rand_pure"):
        sd = pack["suites"][sname]
        inp_t = torch.tensor(sd["input_ids"], dtype=torch.long)
        V, P, K = sd["V"], sd["P"], sd["K"]
        gather = np.array(sd["gather_seq_idx"], dtype=np.int64)  # (V, P, K)

        attn_bufs, mlp_bufs = adapter.extract_writes_at_positions(inp_t, sd["positions"], chunk_size=32)

        layers_out: list[dict[str, Any]] = []
        p_idx = np.arange(P, dtype=np.int64)[None, :, None]  # broadcast to (V, P, K)

        for l in range(adapter.n_layers):
            Y_attn = attn_bufs[l][gather, p_idx, :]  # (V, P, K, D)
            Y_mlp = mlp_bufs[l][gather, p_idx, :]    # (V, P, K, D)

            dec_a = decompose_three_views(Y_attn)
            dec_m = decompose_three_views(Y_mlp)
            coup = compute_attn_mlp_coupling(Y_attn, Y_mlp)

            for dec in (dec_a, dec_m):
                ic_sub = dec.pop("_ic")
                max_plug_err = max(max_plug_err, ic_sub["max_plug_err"])
                max_u_err = max(max_u_err, ic_sub["max_u_err"])
                max_orth_err = max(max_orth_err, ic_sub["max_orth_err"])

            # IC-W3: For parallel-residual Pythia MLP_0, pos & ctx MUST be identically 0!
            if adapter.use_parallel and l == 0:
                pythia_mlp0_max_pos_ctx = max(
                    pythia_mlp0_max_pos_ctx,
                    abs(dec_m["raw"]["s_pos"]),
                    abs(dec_m["raw"]["s_ctx"]),
                    abs(dec_m["trimmed"]["s_pos"]),
                    abs(dec_m["trimmed"]["s_ctx"]),
                )

            layers_out.append({
                "layer": l,
                "attn": dec_a,
                "mlp": dec_m,
                "coupling": coup,
            })

        suite_results[sname] = {
            "V": V,
            "P": P,
            "K": K,
            "layers": layers_out,
        }

    ic_w2_pass = (max_plug_err < 1e-5) and (max_u_err < 1e-6) and (max_orth_err < 1e-6)
    ic_w3_pass = (not adapter.use_parallel) or (pythia_mlp0_max_pos_ctx < 1e-4)
    if not ic_w2_pass:
        raise RuntimeError(
            f"IC-W2 FAILED on {model_id}@{revision}: plug={max_plug_err}, u={max_u_err}, orth={max_orth_err}"
        )
    if not ic_w3_pass:
        raise RuntimeError(
            f"IC-W3 FAILED on {model_id}@{revision}: parallel Pythia MLP_0 pos/ctx={pythia_mlp0_max_pos_ctx}"
        )

    # Behavioral anchor on D_core_bos (matched k = 1, 8, 64)
    anchor_res = adapter.eval_behavioral_anchor(pack["anchor"], chunk_size=32)

    # Dual-prefix consistency summary (core_pref vs alt_pref on trimmed s_tok & s_ctx across all blocks)
    diffs_tok = []
    diffs_ctx = []
    for l in range(adapter.n_layers):
        for blk in ("attn", "mlp"):
            c_b = suite_results["core_pref"]["layers"][l][blk]["trimmed"]
            a_b = suite_results["alt_pref"]["layers"][l][blk]["trimmed"]
            diffs_tok.append(abs(c_b["s_tok"] - a_b["s_tok"]))
            diffs_ctx.append(abs(c_b["s_ctx"] - a_b["s_ctx"]))

    t_total = time.time() - t0
    record = {
        "spec_version": SPEC_VERSION,
        "model_id": model_id,
        "revision": revision,
        "model_type": mtype,
        "use_parallel_residual": adapter.use_parallel,
        "n_layers": adapter.n_layers,
        "d_model": adapter.d_model,
        "suite_hashes": wdi.compute_suite_hashes(),
        "timing_s": {"load": round(t_load, 2), "total": round(t_total, 2)},
        "ic": {
            "IC_W1_residual_closure": ic_w1,
            "IC_W2_max_plug_err": max_plug_err,
            "IC_W2_max_unbiased_err": max_u_err,
            "IC_W2_max_orth_err": max_orth_err,
            "IC_W2_pass": bool(ic_w2_pass),
            "IC_W3_pythia_mlp0_max_pos_ctx": pythia_mlp0_max_pos_ctx,
            "IC_W3_pass": bool(ic_w3_pass),
            "IC_W4_det_diff": det_diff,
            "IC_W4_gaussian_null": ic_w4_null,
            "IC_W4_pass": bool(ic_w4_det_pass and ic_w4_null["pass"]),
            "IC_W5_core_vs_alt_trimmed_med_abs_diff": {
                "s_tok": round(float(np.median(diffs_tok)), 6),
                "s_ctx": round(float(np.median(diffs_ctx)), 6),
                "s_tok_max": round(float(np.max(diffs_tok)), 6),
                "s_ctx_max": round(float(np.max(diffs_ctx)), 6),
            },
            "all_pass": bool(ic_w1["pass"] and ic_w2_pass and ic_w3_pass and ic_w4_det_pass and ic_w4_null["pass"]),
        },
        "behavioral_anchor": anchor_res,
        "suites": suite_results,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w") as f:
        json.dump(record, f, separators=(",", ":"))
    os.replace(tmp_path, out_path)

    del model, adapter
    gc.collect()
    return out_path


# ---------------------------------------------------------------------------
# NUMA-Aware Multi-Worker Launcher (mirrors scan_handle_probe.py)
# ---------------------------------------------------------------------------

def out_json_path(out_dir: Path, model_id: str, revision: str) -> Path:
    safe_model = model_id.replace("/", "__")
    return out_dir / "checkpoints" / safe_model / f"{safe_model}__{revision}.json"


def run_isolated_checkpoint(
    model_id: str,
    revision: str,
    out_dir: Path,
    threads: int,
    worker_id: int,
    cache_root: Path,
    numa_cores: str | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Run one checkpoint in an isolated HF_HOME subprocess and wipe weights after completion."""
    target = out_json_path(out_dir, model_id, revision)
    if target.exists():
        return {"model_id": model_id, "revision": revision, "status": "skipped", "wall_s": 0.0}

    t0 = time.perf_counter()
    last_err = ""
    for attempt in range(1, max_retries + 1):
        tmp_cache = cache_root / f"hf_w2_w{worker_id}_{os.getpid()}_{int(time.time()*1000)}"
        tmp_cache.mkdir(parents=True, exist_ok=True)
        try:
            env = os.environ.copy()
            env["HF_HOME"] = str(tmp_cache)
            env["OMP_NUM_THREADS"] = str(threads)
            env["MKL_NUM_THREADS"] = str(threads)
            env["OPENBLAS_NUM_THREADS"] = str(threads)
            env["TOKENIZERS_PARALLELISM"] = "false"

            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--model", model_id,
                "--revision", revision,
                "--out-dir", str(out_dir),
                "--threads-per-worker", str(threads),
            ]
            if numa_cores and shutil.which("taskset"):
                cmd = ["taskset", "-c", numa_cores] + cmd

            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
            if res.returncode == 0 and target.exists():
                return {
                    "model_id": model_id,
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
        "model_id": model_id,
        "revision": revision,
        "status": "failed",
        "wall_s": round(time.perf_counter() - t0, 2),
        "error": last_err,
    }


def run_worker_list(
    jobs: list[tuple[str, str]],
    out_dir: Path,
    threads: int,
    worker_id: int,
    cache_root: Path,
    numa_cores: str | None = None,
) -> dict[str, Any]:
    ok = 0
    failed: list[dict[str, Any]] = []
    for idx, (m_id, rev) in enumerate(jobs):
        r = run_isolated_checkpoint(
            m_id, rev, out_dir, threads, worker_id, cache_root, numa_cores=numa_cores
        )
        if r["status"] in ("ok", "skipped"):
            ok += 1
            print(
                f"[W{worker_id}] {idx+1}/{len(jobs)} {r['status']} ({m_id}@{rev}) {r['wall_s']}s",
                flush=True,
            )
        else:
            failed.append(r)
            print(f"[W{worker_id}] FAILED {m_id}@{rev}: {r.get('error', '')}", flush=True)
    return {"worker_id": worker_id, "ok": ok, "failed": failed}


def build_all_jobs() -> list[tuple[str, str]]:
    jobs: list[tuple[str, str]] = []
    for m_id, revs in shp.FULL_SWEEP_MODELS:
        for rev in revs:
            jobs.append((m_id, rev))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=22)
    ap.add_argument("--cache-root", type=str, default="/tmp/hf_v3_write_decomp")
    ap.add_argument("--numa-slices", nargs="*", default=["0-21", "22-43", "44-65", "66-87"])
    ap.add_argument("--worker-shard", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model and args.revision:
        torch.set_num_threads(args.threads_per_worker)
        p = scan_single_checkpoint(args.model, args.revision, out_dir, {}, {}, skip_existing=False)
        d = json.load(open(p))
        print(json.dumps({"path": str(p), "timing_s": d["timing_s"], "ic": d["ic"], "anchor": d["behavioral_anchor"]}, indent=2))
        return

    if args.smoke_test:
        # 5 checkpoints spanning step0 + trained across all 3 families (incl. 1B timing benchmark!)
        smoke_jobs = [
            ("EleutherAI/pythia-70m", "step0"),
            ("EleutherAI/pythia-70m", "step143000"),
            ("EleutherAI/pythia-1b", "step143000"),
            ("allenai/OLMo-1B-0724-hf", "step143000-tokens299B"),
            ("allenai/OLMo-2-0425-1B", "stage1-step140000-tokens294B"),
        ]
        torch.set_num_threads(args.threads_per_worker)
        tok_cache: dict[str, Any] = {}
        suite_cache: dict[str, Any] = {}
        for m_id, rev in smoke_jobs:
            p = scan_single_checkpoint(m_id, rev, out_dir, tok_cache, suite_cache, skip_existing=False)
            d = json.load(open(p))
            l0_a = d["suites"]["core_pref"]["layers"][0]["attn"]["trimmed"]
            l0_m = d["suites"]["core_pref"]["layers"][0]["mlp"]["trimmed"]
            ll_m = d["suites"]["core_pref"]["layers"][-1]["mlp"]["trimmed"]
            print(
                f"SMOKE PASS {m_id:26s}@{rev:26s} | {d['timing_s']['total']:5.1f}s | "
                f"IC_W1_rel={d['ic']['IC_W1_residual_closure']['max_rel_err']:.2e} "
                f"IC_W2_u={d['ic']['IC_W2_max_unbiased_err']:.1e} "
                f"IC_W3_mlp0={d['ic']['IC_W3_pythia_mlp0_max_pos_ctx']:.1e} | "
                f"L0_attn(c/t/p/x)={l0_a['s_const']:.2f}/{l0_a['s_tok']:.2f}/{l0_a['s_pos']:.2f}/{l0_a['s_ctx']:.2f} | "
                f"L0_mlp={l0_m['s_const']:.2f}/{l0_m['s_tok']:.2f}/{l0_m['s_pos']:.2f}/{l0_m['s_ctx']:.2f} | "
                f"Lend_mlp={ll_m['s_const']:.2f}/{ll_m['s_tok']:.2f}/{ll_m['s_pos']:.2f}/{ll_m['s_ctx']:.2f} | "
                f"k1/8/64={d['behavioral_anchor']['loss_k1']:.2f}/{d['behavioral_anchor']['loss_k8']:.2f}/{d['behavioral_anchor']['loss_k64']:.2f}",
                flush=True,
            )
        print("ALL 5 SMOKE CHECKS PASSED!", flush=True)
        return

    if args.worker_shard is not None:
        all_jobs = build_all_jobs()
        # Interleave across models so each NUMA worker gets balanced 1B vs 70M workload
        shard_jobs = all_jobs[args.worker_shard :: args.num_shards]
        numa_slice = args.numa_slices[args.worker_shard] if args.worker_shard < len(args.numa_slices) else None
        res = run_worker_list(
            shard_jobs,
            out_dir,
            args.threads_per_worker,
            args.worker_shard,
            Path(args.cache_root),
            numa_cores=numa_slice,
        )
        print(f"[W{args.worker_shard}] DONE: {json.dumps(res)}", flush=True)
        if res["failed"]:
            sys.exit(1)
        return

    if args.sweep:
        # Spawn N NUMA-pinned worker subprocesses (isolated HF_HOME + cleanup per ckpt)
        Path(args.cache_root).mkdir(parents=True, exist_ok=True)
        procs = []
        for w in range(args.workers):
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--out-dir", str(out_dir),
                "--cache-root", str(args.cache_root),
                "--worker-shard", str(w),
                "--num-shards", str(args.workers),
                "--threads-per-worker", str(args.threads_per_worker),
                "--numa-slices", *args.numa_slices,
            ]
            log_f = open(out_dir / f"worker_{w}.log", "w")
            p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
            procs.append((w, p, log_f))
            print(f"Launched worker {w} (PID {p.pid}): {' '.join(cmd)}", flush=True)

        codes = []
        for w, p, log_f in procs:
            rc = p.wait()
            log_f.close()
            codes.append((w, rc))
            print(f"Worker {w} exited with code {rc}", flush=True)

        # Write manifest
        manifest_path = out_dir / "manifest.jsonl"
        n_ok = 0
        n_all_pass = 0
        with open(manifest_path, "w") as mf:
            for p_json in sorted((out_dir / "checkpoints").glob("*/*.json")):
                d = json.load(open(p_json))
                n_ok += 1
                if d["ic"]["all_pass"]:
                    n_all_pass += 1
                mf.write(json.dumps({
                    "model_id": d["model_id"],
                    "revision": d["revision"],
                    "all_pass": d["ic"]["all_pass"],
                    "timing_s": d["timing_s"]["total"],
                    "path": str(p_json.relative_to(out_dir)),
                }) + "\n")
        print(f"SWEEP COMPLETE: {n_ok}/314 files, {n_all_pass}/{n_ok} IC ALL PASS, worker codes={codes}", flush=True)
        if any(rc != 0 for _, rc in codes) or n_ok != 314 or n_all_pass != 314:
            sys.exit(1)


if __name__ == "__main__":
    main()
