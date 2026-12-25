#!/usr/bin/env python3
"""
Card L scanner: Direct measurement of the fast weight component on dense public checkpoints.

Spec: notes/v3_card_l_spec_2026-12-21.md (e953006)
Predictions sealed prior to first download:
  - Claude:      notes/v3_card_l_predictions_claude_2026-12-21.md (e953006)
  - Antigravity: notes/v3_card_l_predictions_antigravity_2026-12-21.md (d927e47)

Reuses the exact float64 tensor metrics, HF downloader, and IC-K1..K5 checks from
scripts/v3/scan_card_k_forgetting.py, adding:
  1. OLMo-1B-0724 dense grid: starts 250k, 500k, 750k, 1.0M, 1.25M + 222k (100-step gap).
  2. Automatic unused-vocab padding-row D verification on EVERY OLMo-1 pair (assert <= 1e-3).
  3. OLMo-2-0425-1B Stage-2 ingredient3 linear-anneal schedule verified from runtime config:
     https://olmo-checkpoints.org/ai2-llm/peteish1/stage2/olmo2-1b-0425_stage2_ingredient3/step1000-unsharded/config.yaml
  4. Continuity check (spec §5): stage1-step1907359 -> stage2-ingredient3-step1000 before L-b.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import re
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Import battle-tested Card K scanner primitives without modifying Card K
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_card_k_forgetting as ck


OLMO1_MAIN_DELTAS = [1000, 2000, 3000, 5000, 7000, 10000, 15000, 20000, 30000, 50000, 80000]
OLMO1_222K_DELTAS = [100, 1000, 1550, 2000, 3000, 5000, 10000, 15000, 20000, 30000, 50000, 80000]

OLMO1_CARDL_SPEC = ck.ModelSpec(
    name="olmo1-1b-0724-cardl",
    family="olmo1",
    repo_id="allenai/OLMo-1B-0724-hf",
    file_kind="safetensors_sharded",
    n_steps=1454000,
    peak_lr=4.0e-4,
    min_ratio=0.1,
    warmup_steps=5000,
    decay_steps=3e12 / (512 * 4096),  # 1,430,511.5 steps; flat tail 1.43M..1.454M
    wd=0.1,
    tok_per_step=512 * 4096,
    n_layers=16,
    d_model=2048,
    n_heads=16,
    neox_lr=False,
    decay_embeddings=True,
    decay_norm_and_bias=True,
    ref_tau_end=31.556,
    starts={
        222000:  [222000 + d for d in OLMO1_222K_DELTAS],
        250000:  [250000 + d for d in OLMO1_MAIN_DELTAS],
        500000:  [500000 + d for d in OLMO1_MAIN_DELTAS],
        750000:  [750000 + d for d in OLMO1_MAIN_DELTAS],
        1000000: [1000000 + d for d in OLMO1_MAIN_DELTAS],
        1250000: [1250000 + d for d in OLMO1_MAIN_DELTAS],
    },
    start_tags={
        222000:  "L_a_100step_supplement",
        250000:  "L_a_main",
        500000:  "L_a_main",
        750000:  "L_a_main",
        1000000: "L_a_main",
        1250000: "L_a_main",
    },
)

# Verified runtime config:
# https://olmo-checkpoints.org/ai2-llm/peteish1/stage2/olmo2-1b-0425_stage2_ingredient3/step1000-unsharded/config.yaml
# optimizer: adamw, learning_rate=7.4487e-5, weight_decay=0.1, eps=1e-8, decay_norm_and_bias=true, decay_embeddings=false
# scheduler: linear_with_warmup, t_warmup=0, t_max=null, alpha_f=0.0
# max_duration: 50e9T, global_train_batch_size=512, seq_len=4096 -> max_steps=round(50e9/2097152)=23842; stop_at=23852
# Note: step24000 does not exist (final branch is stage2-ingredient3-step23852-tokens51B),
# so t0=21000 uses [22000, 23000, 23852] (both 1k and 2k required by spec §4 exist identically).
OLMO2_STAGE2_ING3_SPEC = ck.ModelSpec(
    name="olmo2-1b-stage2-ing3",
    family="olmo2",
    repo_id="allenai/OLMo-2-0425-1B",
    file_kind="safetensors_sharded",
    n_steps=23852,
    peak_lr=7.4487e-5,
    min_ratio=0.0,
    warmup_steps=0,
    decay_steps=23842.0,  # round(50e9 / (512 * 4096)); last 10 steps at lr=0
    wd=0.1,
    tok_per_step=512 * 4096,
    n_layers=16,
    d_model=2048,
    n_heads=16,
    neox_lr=False,
    decay_embeddings=False,
    decay_norm_and_bias=True,
    ref_tau_end=0.0888,  # integral_0^23842 (7.4487e-5 * 0.1 * (1 - s/23842)) = 0.088796
    starts={
        2000:  [3000, 4000, 5000],
        6000:  [7000, 8000, 9000],
        10000: [11000, 12000, 13000],
        14000: [15000, 16000, 17000],
        18000: [19000, 20000, 21000],
        21000: [22000, 23000, 23852],
    },
    start_tags={
        2000:  "L_b_anneal",
        6000:  "L_b_anneal",
        10000: "L_b_anneal",
        14000: "L_b_anneal",
        18000: "L_b_anneal",
        21000: "L_b_anneal",
    },
)

CARDL_SPECS = {
    "olmo1-1b-0724-cardl": OLMO1_CARDL_SPEC,
    "olmo2-1b-stage2-ing3": OLMO2_STAGE2_ING3_SPEC,
}


def make_cardl_lr_tau(spec: ck.ModelSpec) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    if spec.name == "olmo1-1b-0724-cardl":
        lr = ck.make_lr_array(spec)
        tau = ck.make_tau_array(lr, spec.wd)
        # IC-K3 verification
        tau_lin = np.concatenate([[0.0], np.cumsum(lr * spec.wd)])
        max_diff = 0.0
        for t0, t1s in spec.starts.items():
            for t1 in t1s:
                d_ex = math.exp(-(tau[t1] - tau[t0]))
                d_ln = math.exp(-(tau_lin[t1] - tau_lin[t0]))
                max_diff = max(max_diff, abs(d_ex - d_ln))
        assert abs(float(tau[-1]) - spec.ref_tau_end) <= 0.01
        assert max_diff <= 1e-4
        return lr, tau, {
            "schedule": "olmo_cos_with_warmup",
            "tau_end": float(tau[-1]),
            "ref_tau_end": spec.ref_tau_end,
            "max_exact_vs_exp_sum_diff": max_diff,
            "lr_peak": float(lr.max()),
            "lr_last": float(lr[-1]),
        }
    elif spec.name == "olmo2-1b-stage2-ing3":
        # LinearWithWarmup (allenai/OLMo olmo/optim.py L713-728): t_warmup=0, alpha_f=0.0, max_steps=23842
        s = np.arange(spec.n_steps, dtype=np.float64)
        max_steps = spec.decay_steps  # 23842.0
        lr = np.where(s < max_steps, spec.peak_lr * (1.0 - s / max_steps), 0.0)
        tau = ck.make_tau_array(lr, spec.wd)
        tau_lin = np.concatenate([[0.0], np.cumsum(lr * spec.wd)])
        max_diff = 0.0
        for t0, t1s in spec.starts.items():
            for t1 in t1s:
                d_ex = math.exp(-(tau[t1] - tau[t0]))
                d_ln = math.exp(-(tau_lin[t1] - tau_lin[t0]))
                max_diff = max(max_diff, abs(d_ex - d_ln))
        assert abs(float(tau[-1]) - spec.ref_tau_end) <= 0.002, f"tau_end={tau[-1]}"
        assert max_diff <= 1e-4
        return lr, tau, {
            "schedule": "linear_with_warmup (t_warmup=0, alpha_f=0, max_steps=23842, stop_at=23852)",
            "config_url": "https://olmo-checkpoints.org/ai2-llm/peteish1/stage2/olmo2-1b-0425_stage2_ingredient3/step1000-unsharded/config.yaml",
            "tau_end": float(tau[-1]),
            "ref_tau_end": spec.ref_tau_end,
            "max_exact_vs_exp_sum_diff": max_diff,
            "lr_step_0": float(lr[0]),
            "lr_step_2000": float(lr[2000]),
            "lr_step_21000": float(lr[21000]),
            "lr_last": float(lr[-1]),
        }
    else:
        raise ValueError(spec.name)


def fetch_cardl_step_to_rev(spec: ck.ModelSpec) -> Dict[int, str]:
    refs = ck.fetch_json_url(f"https://huggingface.co/api/models/{spec.repo_id}/refs")["branches"]
    out: Dict[int, str] = {}
    if spec.name == "olmo1-1b-0724-cardl":
        for b in refs:
            m = re.match(r"^step(\d+)-tokens\d+B$", b["name"])
            if m:
                out[int(m.group(1))] = b["name"]
    elif spec.name == "olmo2-1b-stage2-ing3":
        for b in refs:
            m = re.match(r"^stage2-ingredient3-step(\d+)-tokens\d+B$", b["name"])
            if m:
                out[int(m.group(1))] = b["name"]
            elif b["name"].startswith("stage1-step1907359"):
                out[-1] = b["name"]  # sentinel key -1 for stage1 end checkpoint
    return out


def padding_row_check(
    spec: ck.ModelSpec,
    sd0: Dict[str, torch.Tensor],
    sd1: Dict[str, torch.Tensor],
    D_pred: float,
    n_rows: int = 20,
) -> Dict[str, float]:
    """Measure R and cos on last n_rows unused vocab padding rows of model.embed_tokens.weight."""
    k = "model.embed_tokens.weight"
    e0 = sd0[k][-n_rows:].to(torch.float64)
    e1 = sd1[k][-n_rows:].to(torch.float64)
    n0 = (e0 * e0).sum(dim=1).numpy()
    n1 = (e1 * e1).sum(dim=1).numpy()
    dot = (e0 * e1).sum(dim=1).numpy()
    r_rows = dot / n0
    c_rows = dot / np.sqrt(n0 * n1)
    obs_R = float(np.median(r_rows))
    obs_cos = float(np.median(c_rows))
    expected_R = D_pred if spec.decay_embeddings else 1.0
    abs_diff = abs(obs_R - expected_R)
    return {
        "n_rows": n_rows,
        "obs_R_med": obs_R,
        "obs_R_min": float(r_rows.min()),
        "obs_R_max": float(r_rows.max()),
        "obs_cos_med": obs_cos,
        "expected_R": expected_R,
        "abs_diff": abs_diff,
    }


def run_continuity_check_olmo2(
    spec: ck.ModelSpec,
    step_to_rev: Dict[int, str],
    out_dir: Path,
    model_cache: Path,
    downloader: str,
) -> dict:
    """Spec §5: verify stage2-ingredient3-step1000 starts from stage1-step1907359."""
    out_path = out_dir / f"{spec.name}_continuity.json"
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"  [SKIP continuity] loaded {out_path.name}: R_lin={data['all_linear_blocks']['R']:.5f}, cos_lin={data['all_linear_blocks']['cos']:.5f}", flush=True)
        assert data["passed"], f"Continuity check previously FAILED: {data}"
        return data

    rev_s1 = step_to_rev[-1]
    rev_s2 = step_to_rev[1000]
    started_utc = ck.utc_now()
    print(f"  [CONTINUITY CHECK] {rev_s1} -> {rev_s2} ...", flush=True)
    d0 = ck.download_checkpoint(spec, -1, rev_s1, model_cache, downloader)
    d1 = ck.download_checkpoint(spec, 1000, rev_s2, model_cache, downloader)
    sd0, sk0 = ck.load_checkpoint_tensors(spec, d0)
    sd1, sk1 = ck.load_checkpoint_tensors(spec, d1)
    assert sk0 == sk1

    # Compute exact group R/cos and per-role median R/cos
    dot_lin = n0_lin = n1_lin = 0.0
    dot_all = n0_all = n1_all = 0.0
    role_R: Dict[str, List[float]] = {}
    role_cos: Dict[str, List[float]] = {}
    for k in sorted(sd0.keys()):
        role, *_ = ck.classify_key(spec, k)
        st = ck._pair_stats_tensor(sd0[k], sd1[k], compute_rows=False)
        dot_all += st["dot"]; n0_all += st["n0_sq"]; n1_all += st["n1_sq"]
        if role in ("w_q", "w_k", "w_v", "w_o", "w_up", "w_down", "w_gate"):
            dot_lin += st["dot"]; n0_lin += st["n0_sq"]; n1_lin += st["n1_sq"]
        role_R.setdefault(role, []).append(st["R"])
        role_cos.setdefault(role, []).append(st["cos"])

    pad = padding_row_check(spec, sd0, sd1, D_pred=1.0)
    del sd0, sd1
    shutil.rmtree(d0, ignore_errors=True)
    shutil.rmtree(d1, ignore_errors=True)

    r_lin = dot_lin / n0_lin
    cos_lin = dot_lin / math.sqrt(n0_lin * n1_lin)
    r_all = dot_all / n0_all
    cos_all = dot_all / math.sqrt(n0_all * n1_all)
    passed = bool((r_lin >= 0.90) and (cos_lin >= 0.95) and (pad["abs_diff"] <= 1e-4))
    payload = {
        "schema_version": "card_l_continuity_v1",
        "started_utc": started_utc,
        "finished_utc": ck.utc_now(),
        "hostname": socket.gethostname(),
        "git_commit": ck.git_short_head(),
        "rev_stage1_end": rev_s1,
        "rev_stage2_step1000": rev_s2,
        "all_params": {"R": r_all, "cos": cos_all, "norm_ratio": math.sqrt(n1_all / n0_all)},
        "all_linear_blocks": {"R": r_lin, "cos": cos_lin, "norm_ratio": math.sqrt(n1_lin / n0_lin)},
        "role_medians": {
            r: {"R": float(np.median(role_R[r])), "cos": float(np.median(role_cos[r]))}
            for r in sorted(role_R)
        },
        "padding_check": pad,
        "passed": passed,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [CONTINUITY {'PASS' if passed else 'FAIL'}] R_lin={r_lin:.5f}, cos_lin={cos_lin:.5f}, "
          f"pad_R={pad['obs_R_med']:.6f} (diff={pad['abs_diff']:.2e})", flush=True)
    assert passed, f"Spec §5 continuity check FAILED! Pausing L-b: {payload}"
    return payload


def run_cardl_model(
    spec: ck.ModelSpec,
    out_dir: Path,
    cache_root: Path,
    downloader: str,
    prefetch_workers: int,
    selected_starts: Optional[List[int]] = None,
) -> None:
    print(f"\n==================== CARD L: {spec.name} ({spec.repo_id}) ====================", flush=True)
    lr_arr, tau_arr, ic_k3 = make_cardl_lr_tau(spec)
    print(f"  [IC-K3 PASS] tau_end={ic_k3['tau_end']:.5f}, max_diff={ic_k3['max_exact_vs_exp_sum_diff']:.2e}", flush=True)

    step_to_rev = fetch_cardl_step_to_rev(spec)

    model_cache = cache_root / spec.name
    model_cache.mkdir(parents=True, exist_ok=True)
    xet_dir = model_cache / "_xet_cache"
    xet_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_XET_CACHE"] = str(xet_dir)

    try:
        # Spec §5 prerequisite: continuity check before running L-b
        if spec.name == "olmo2-1b-stage2-ing3":
            run_continuity_check_olmo2(spec, step_to_rev, out_dir, model_cache, downloader)

        starts_all = sorted(spec.starts.keys())
        if selected_starts is not None:
            for st in selected_starts:
                assert st in spec.starts, f"Start {st} not in {spec.name} starts {starts_all}"
            starts_run = sorted(selected_starts)
        else:
            starts_run = starts_all

        pending_t0s = []
        for t0 in starts_run:
            out_path = out_dir / f"{spec.name}_t{t0}.json"
            if out_path.exists():
                print(f"  [SKIP] {out_path.name} already exists", flush=True)
            else:
                pending_t0s.append(t0)
        if not pending_t0s:
            print(f"  [DONE] All requested starts for {spec.name} completed.", flush=True)
            return

        # Verify all required revisions exist
        needed_steps = sorted({t0 for t0 in pending_t0s} | {t1 for t0 in pending_t0s for t1 in spec.starts[t0]})
        for st in needed_steps:
            assert st in step_to_rev, f"Missing HF branch for {spec.repo_id} step {st}"
        print(f"  Pending starts={pending_t0s}, unique ckpts={len(needed_steps)}, downloader={downloader}", flush=True)

        ref_count: Dict[int, int] = {}
        for t0 in pending_t0s:
            ref_count[t0] = ref_count.get(t0, 0) + 1
            for t1 in spec.starts[t0]:
                ref_count[t1] = ref_count.get(t1, 0) + 1

        def _release(step: int) -> None:
            ref_count[step] -= 1
            if ref_count[step] <= 0:
                d = model_cache / step_to_rev[step]
                if d.exists():
                    shutil.rmtree(d, ignore_errors=True)

        fp16_done = False
        for t0 in pending_t0s:
            out_path = out_dir / f"{spec.name}_t{t0}.json"
            started_utc = ck.utc_now()
            t_wall = time.time()
            rev0 = step_to_rev[t0]
            targets = spec.starts[t0]
            print(f"  --- Start t0={t0} ({rev0}, lr0={lr_arr[t0]:.3e}, tau0={tau_arr[t0]:.3f}, n_targets={len(targets)}) ---", flush=True)

            with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_workers) as ex:
                def _get_ckpt(st: int) -> Path:
                    return ck.download_checkpoint(spec, st, step_to_rev[st], model_cache, downloader)

                futs: Dict[int, concurrent.futures.Future] = {t0: ex.submit(_get_ckpt, t0)}
                for t1 in targets[:prefetch_workers]:
                    futs[t1] = ex.submit(_get_ckpt, t1)
                dir0 = futs[t0].result()

                sd0, skipped0 = ck.load_checkpoint_tensors(spec, dir0)
                ic_k1_err = ck.check_self_identity_ic_k1(spec, sd0)
                print(f"    [IC-K1 PASS] t0={t0} self-id max_err={ic_k1_err:.2e} (keys={len(sd0)})", flush=True)

                pairs_out = []
                max_pad_diff = 0.0
                for idx_i, t1 in enumerate(targets):
                    nxt = idx_i + prefetch_workers
                    if nxt < len(targets):
                        nt1 = targets[nxt]
                        if nt1 not in futs:
                            futs[nt1] = ex.submit(_get_ckpt, nt1)
                    dir1 = futs[t1].result()

                    tc0 = time.time()
                    sd1, skipped1 = ck.load_checkpoint_tensors(spec, dir1)
                    assert skipped0 == skipped1, f"IC-K5 FAIL skipped mismatch {skipped0} vs {skipped1}"

                    rec = ck.compute_pair_record(
                        spec=spec,
                        t0=t0,
                        t1=t1,
                        rev0=rev0,
                        rev1=step_to_rev[t1],
                        sd0=sd0,
                        sd1=sd1,
                        lr_arr=lr_arr,
                        tau_arr=tau_arr,
                        alt_taus={},
                        pair_tag="grid",
                        run_fp16_ic=(not fp16_done),
                    )
                    pad = padding_row_check(spec, sd0, sd1, D_pred=rec["D"])
                    rec["padding_check"] = pad
                    max_pad_diff = max(max_pad_diff, pad["abs_diff"])
                    # Spec §5: padding row D error <= 1e-3 on every new OLMo-1 start (and <= 1e-4 on OLMo-2 no-decay)
                    pad_tol = 1e-3 if spec.decay_embeddings else 1e-4
                    assert pad["abs_diff"] <= pad_tol, (
                        f"PADDING CHECK FAIL {spec.name} {t0}->{t1}: obs_R={pad['obs_R_med']:.6f} vs exp={pad['expected_R']:.6f}"
                    )
                    if not fp16_done:
                        fp16_done = True
                        print(f"    [IC-K2 PASS] fp16 round-trip max_diff={rec['ic_k2_fp16_rt_max_diff']:.2e}", flush=True)

                    del sd1
                    _release(t1)

                    r_lin = rec["groups"]["all_linear_blocks"]["R"]
                    c_lin = rec["groups"]["all_linear_blocks"]["cos"]
                    print(
                        f"    [{idx_i+1}/{len(targets)}] {t0}->{t1} (Δ={t1-t0}) D={rec['D']:.5f} "
                        f"R_lin={r_lin:.5f} cos_lin={c_lin:.5f} pad_diff={pad['abs_diff']:.2e} ({time.time()-tc0:.1f}s)",
                        flush=True,
                    )
                    pairs_out.append(rec)

                del sd0
                _release(t0)

            finished_utc = ck.utc_now()
            payload = {
                "schema_version": "card_l_v1",
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "elapsed_s": round(time.time() - t_wall, 2),
                "hostname": socket.gethostname(),
                "git_commit": ck.git_short_head(),
                "python_version": platform.python_version(),
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "model": spec.name,
                "family": spec.family,
                "repo_id": spec.repo_id,
                "file_kind": spec.file_kind,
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
                    "decay_embeddings": spec.decay_embeddings,
                    "decay_norm_and_bias": spec.decay_norm_and_bias,
                },
                "t0": t0,
                "rev0": rev0,
                "start_tag": spec.start_tags.get(t0, "extra"),
                "tau0": float(tau_arr[t0]),
                "lr0": float(lr_arr[t0]),
                "skipped_buffers": skipped0,
                "integrity_checks": {
                    "ic_k1_self_id_max_err": ic_k1_err,
                    "ic_k3_schedule": ic_k3,
                    "max_padding_abs_diff": max_pad_diff,
                },
                "pairs": pairs_out,
            }
            tmp_out = out_path.with_suffix(".json.tmp")
            tmp_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_out.rename(out_path)
            print(f"  [SAVED] {out_path} (max_pad_diff={max_pad_diff:.2e}, {time.time()-t_wall:.1f}s)", flush=True)
    finally:
        shutil.rmtree(model_cache, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Card L dense public-checkpoint scanner")
    ap.add_argument("--model", required=True, choices=list(CARDL_SPECS.keys()))
    ap.add_argument("--starts", nargs="*", type=int, default=None, help="Subset of t0 starts to run")
    ap.add_argument("--out-dir", type=Path, default=Path("work/v3_card_l"))
    ap.add_argument("--cache-root", type=Path, default=Path("/tmp/cardl_cache"))
    ap.add_argument("--downloader", choices=["auto", "hf_hub", "curl"], default="auto")
    ap.add_argument("--prefetch-workers", type=int, default=2)
    ap.add_argument("--num-threads", type=int, default=16)
    args = ap.parse_args()

    torch.set_num_threads(args.num_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_root.mkdir(parents=True, exist_ok=True)

    print(f"Card L scanner starting at {ck.utc_now()} | host={socket.gethostname()} | "
          f"HAS_HF_HUB={ck.HAS_HF_HUB} | HAS_SAFETENSORS={ck.HAS_SAFETENSORS} | model={args.model} | starts={args.starts}",
          flush=True)
    run_cardl_model(
        spec=CARDL_SPECS[args.model],
        out_dir=args.out_dir,
        cache_root=args.cache_root,
        downloader=args.downloader,
        prefetch_workers=args.prefetch_workers,
        selected_starts=args.starts,
    )
    print(f"Card L scanner FINISHED at {ck.utc_now()}", flush=True)


if __name__ == "__main__":
    main()
