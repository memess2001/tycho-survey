"""Second task for the relay paper: in-context Markov chains (Edelman et al. 2024) with direct-path interventions.

Spec: notes/relay_second_task_markov_spec_2026-12-26.md. Five cells x 24 fresh seeds (1120..1143; 12 with two heads,
12 with four) x vocab in {8 (primary), 3 (secondary)}; 5,000 steps; paper-default two-layer Pre-LN model and optimizer.

  M-base         no intervention
  M-k025         direct-path gradient x0.25 on steps [0, 1000), forward pass bit-exact
  M-k4           direct-path gradient x4 on steps [0, 1000), forward pass bit-exact
  M-block-early  direct path blocked on steps [0, 1000), unmodified model afterwards
  M-blocked      direct path blocked for the whole run

Primary readout: t_bi, the first logged step at which KL(bigram strategy || model) on 512 fixed test sequences
(positions t >= 8) falls below 0.03; per-seed ratio r = t_bi(cell) / t_bi(M-base).

CPU only, one thread per run. Typical use from the repository root:

  python scripts/analysis_v2/second_task_markov_suite.py --ic-only            # integrity checks, about 1 minute
  python scripts/analysis_v2/second_task_markov_suite.py --pilot --jobs 4     # 4 baseline seeds, vocab 8
  python scripts/analysis_v2/second_task_markov_suite.py --jobs 8             # all 240 runs, then the analysis
  python scripts/analysis_v2/second_task_markov_suite.py --analyze-only

Finished runs are cached in work/second_task_markov/ (or --cache-dir) and skipped on restart.
Output: docs/results/v2_analysis/second_task_markov_results.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import types
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CACHE = REPO / "work" / "second_task_markov"
OUT = REPO / "docs" / "results" / "v2_analysis" / "second_task_markov_results.json"

SEEDS_H2 = list(range(1120, 1132))
SEEDS_H4 = list(range(1132, 1144))
PILOT = [(2, 1120), (2, 1121), (4, 1132), (4, 1133)]
STEPS = 5000
EARLY_END = 1000
THRESHOLDS = (0.03, 0.02, 0.05)  # first entry is the pre-registered primary threshold
#: cell id -> (forward mode while active, gradient scale k, end of the active window or None for the whole run)
CELLS = {
    "M-base": ("standard", 1.0, None),
    "M-k025": ("scale_k", 0.25, EARLY_END),
    "M-k4": ("scale_k", 4.0, EARLY_END),
    "M-block-early": ("blocked", 1.0, EARLY_END),
    "M-blocked": ("blocked", 1.0, None),
}


def measure_steps(steps: int) -> list[int]:
    dense = set(range(0, min(steps, 3000) + 1, 25))
    late = set(range(3000, steps + 1, 100))
    return sorted(dense | late | {steps})


def install_forward(model, state: dict) -> None:
    """Forward pass with the Layer-0 direct path standard, blocked, or gradient-scaled (same code as wave 6)."""
    import torch

    def forward(self, idx, return_hidden=False):
        T = idx.shape[-1]
        h0 = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = self.causal_mask[:T, :T]
        h1 = self.blocks[0](h0, mask)
        h = h1
        states = [h0, h1]
        for block in self.blocks[1:]:
            h = block(h, mask)
            states.append(h)
        d = h1 - h0
        if state["mode"] == "blocked":
            logits = self.head(self.ln_f(h - d))
        elif state["mode"] == "scale_k":
            # d - d.detach() is exactly zero in the forward pass; the gradient into d from the readout is scaled by k
            logits = self.head(self.ln_f(h + (state["k"] - 1.0) * (d - d.detach())))
        else:
            logits = self.head(self.ln_f(h))
        return (logits, states) if return_hidden else logits

    model.forward = types.MethodType(forward, model)


def make_job(cell: str, vocab: int, n_head: int, seed: int, steps: int = STEPS) -> dict:
    return {
        "name": f"{cell}_v{vocab}_h{n_head}_s{seed}" + ("" if steps == STEPS else f"_steps{steps}"),
        "cell": cell, "vocab": vocab, "n_head": n_head, "seed": seed,
        "cfg": {"vocab": vocab, "seq_len": 64, "alpha": 1.0, "start": "stationary", "d_model": 64, "n_layer": 2,
                "n_head": n_head, "attn_only": False, "mlp_ratio": 4, "data_seed": 0, "eval_size": 512},
        "train": {"steps": steps, "batch_size": 32, "optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.1,
                  "warmup_steps": 200},
    }


def train(job: dict) -> dict:
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.tasks.icl_markov import MIN_CONTEXT
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    tc = TrainConfig.from_dict(job["train"])
    steps = int(tc.steps)
    task = make_task("icl_markov", job["cfg"], job["seed"])
    model = task.build_model()
    state = {"mode": "standard", "k": 1.0}
    install_forward(model, state)
    mode, k, end = CELLS[job["cell"]]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = LeanOptimizer(params, tc)
    gen = torch_generator(job["seed"], "data")
    xt, yt = task.eval_splits()["test"]
    uni, big = task._test_strategies

    def active(step: int) -> bool:
        return mode != "standard" and (end is None or step < end)

    def kl(p: np.ndarray, logq: np.ndarray) -> float:
        return float(np.mean(np.sum(p * (np.log(p) - logq), axis=-1)[:, MIN_CONTEXT:]))

    def logits_in(m: str) -> "torch.Tensor":
        state["mode"], state["k"] = m, 1.0
        with torch.no_grad():
            return model(xt)

    at = set(measure_steps(steps))
    rows, ic, data_hash = [], {}, hashlib.sha256()
    for step in range(steps + 1):
        if step in at:
            model.eval()
            # evaluate with the forward pass used for training at this step (gradient scaling leaves it unchanged)
            eval_mode = "blocked" if (mode == "blocked" and (active(step) or end is None)) else "standard"
            lg = logits_in(eval_mode)
            lp = torch.log_softmax(lg.double(), dim=-1).numpy()
            row = {"step": step, "loss": float(task.loss(lg, yt)), "kl_uni": kl(uni, lp), "kl_bi": kl(big, lp)}
            if step % 100 == 0:
                std, blk = logits_in("standard"), logits_in("blocked")
                row["loss_standard_fwd"] = float(task.loss(std, yt))
                row["loss_blocked_fwd"] = float(task.loss(blk, yt))
                state["mode"] = "standard"
                a0 = model.attention_maps(xt[:128])[0].double()  # (B, heads, T, T)
                T = a0.shape[-1]
                ent = -(a0 * torch.log(a0.clamp_min(1e-12))).sum(-1)[..., MIN_CONTEXT:]
                ref = torch.log(torch.arange(1, T + 1, dtype=torch.float64))[MIN_CONTEXT:]
                row["l0_attn_entropy_ratio"] = float((ent / ref).mean())
            if step == 0 and mode == "scale_k":
                state["mode"], state["k"] = "scale_k", k
                with torch.no_grad():
                    scaled = model(xt)
                ic["step0_scale_k_max_abs_logit_diff"] = float((scaled - logits_in("standard")).abs().max())
            rows.append(row)
            model.train()
        if step == steps:
            break
        x, y = task.sample_batch(tc.batch_size, gen)
        if step < 3:
            data_hash.update(x.numpy().tobytes())
        if active(step):
            state["mode"], state["k"] = mode, k
        else:
            state["mode"], state["k"] = "standard", 1.0
        loss = task.loss(model(x), y)
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        opt.step(grads, lr_at(step, tc))
    ic["first_batches_sha256"] = data_hash.hexdigest()
    return {"job": job, "rows": rows, "ic": ic, "torch": torch.__version__,
            "finished_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _set_cache(path: Path) -> None:
    global CACHE
    CACHE = path


def run_cached(job: dict) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{job['name']}.json"
    if not path.exists():
        res = train(job)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.rename(path)
    return job["name"]


def t_cross(rows: list[dict], thr: float) -> tuple[int, bool]:
    for r in rows:
        if r["step"] > 0 and r["kl_bi"] < thr:
            return int(r["step"]), False
    return int(rows[-1]["step"]), True  # censored at the horizon


def integrity_checks() -> dict:
    """Short runs (60 steps) of every cell on one seed: forward invariance, data stream identity, mode schedule."""
    out = {}
    res = {c: train(make_job(c, 8, 2, 1120, steps=60)) for c in CELLS}
    hashes = {c: r["ic"]["first_batches_sha256"] for c, r in res.items()}
    out["same_data_stream_across_cells"] = len(set(hashes.values())) == 1
    diffs = {c: r["ic"]["step0_scale_k_max_abs_logit_diff"] for c, r in res.items() if c in ("M-k025", "M-k4")}
    out["step0_scale_k_max_abs_logit_diff"] = diffs
    out["scale_k_forward_bit_exact"] = all(v == 0.0 for v in diffs.values())
    base0, blk0 = res["M-base"]["rows"][0], res["M-blocked"]["rows"][0]
    out["step0_loss_base_vs_blocked"] = [base0["loss"], blk0["loss"]]
    out["blocked_eval_uses_blocked_forward"] = abs(blk0["loss"] - blk0["loss_blocked_fwd"]) < 1e-12
    out["base_eval_uses_standard_forward"] = abs(base0["loss"] - base0["loss_standard_fwd"]) < 1e-12
    out.update(gradient_scaling_check())
    out["all_passed"] = bool(out["same_data_stream_across_cells"] and out["scale_k_forward_bit_exact"]
                             and out["blocked_eval_uses_blocked_forward"] and out["base_eval_uses_standard_forward"]
                             and out["scale_k_changes_only_layer0_and_embedding_grads"]
                             and out["scale_k_direct_grad_is_linear_in_k"])
    return out


def gradient_scaling_check() -> dict:
    """At initialisation: scaling leaves Layer-1, final-norm and head gradients unchanged, and the change in the
    Layer-0 gradients is linear in k (g(k) - g(1) = (k - 1) * direct-path gradient)."""
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator

    torch.set_num_threads(1)
    job = make_job("M-base", 8, 2, 1120)
    task = make_task("icl_markov", job["cfg"], job["seed"])
    model = task.build_model()
    state = {"mode": "standard", "k": 1.0}
    install_forward(model, state)
    names = [n for n, p in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    x, y = task.sample_batch(32, torch_generator(job["seed"], "data"))

    def grads(mode: str, k: float) -> list:
        state["mode"], state["k"] = mode, k
        return list(torch.autograd.grad(task.loss(model(x), y), params, allow_unused=True, materialize_grads=True))

    g1, g4, g025 = grads("standard", 1.0), grads("scale_k", 4.0), grads("scale_k", 0.25)
    late = [i for i, n in enumerate(names) if n.startswith(("blocks.1.", "ln_f.", "head."))]
    l0 = [i for i, n in enumerate(names) if n.startswith("blocks.0.")]
    late_diff = max(float((g4[i] - g1[i]).abs().max()) for i in late)
    l0_diff = max(float((g4[i] - g1[i]).abs().max()) for i in l0)
    # (g4 - g1) / 3 and (g1 - g025) / 0.75 are both the direct-path gradient
    lin = max(float(((g4[i] - g1[i]) / 3.0 - (g1[i] - g025[i]) / 0.75).abs().max()) for i in l0)
    scale = max(float(((g4[i] - g1[i]) / 3.0).abs().max()) for i in l0)
    return {"scale_k_late_layer_grad_max_abs_diff": late_diff, "scale_k_layer0_grad_max_abs_diff": l0_diff,
            "scale_k_linearity_rel_err": lin / scale,
            "scale_k_changes_only_layer0_and_embedding_grads": bool(late_diff < 1e-7 and l0_diff > 1e-6),
            "scale_k_direct_grad_is_linear_in_k": bool(lin / scale < 1e-3)}


def analyze(vocabs: list[int]) -> dict:
    from scipy.stats import binomtest

    result = {"schema_version": "second_task_markov_v1", "spec": "notes/relay_second_task_markov_spec_2026-12-26.md",
              "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "thresholds": list(THRESHOLDS), "by_vocab": {}}
    for v in vocabs:
        runs = {}
        for path in sorted(CACHE.glob(f"M-*_v{v}_h*_s*.json")):
            r = json.loads(path.read_text())
            j = r["job"]
            if int(j["train"]["steps"]) == STEPS:
                runs[(j["cell"], j["n_head"], j["seed"])] = r
        block = {"n_runs": len(runs), "cells": {}}
        base = {(h, s): r for (c, h, s), r in runs.items() if c == "M-base"}
        for thr in THRESHOLDS:
            key = f"thr_{thr:g}"
            tb = {hs: t_cross(r["rows"], thr) for hs, r in base.items()}
            med = float(np.median([t for t, _ in tb.values()])) if tb else None
            entry = {"M-base": {"n": len(tb), "t_bi_median": med,
                                "n_censored": int(sum(c for _, c in tb.values()))}}
            for cell in CELLS:
                if cell == "M-base":
                    continue
                ratios, cens = [], 0
                for (c, h, s), r in runs.items():
                    if c == cell and (h, s) in tb:
                        t, cz = t_cross(r["rows"], thr)
                        ratios.append(t / tb[(h, s)][0])
                        cens += int(cz)
                if not ratios:
                    continue
                arr = np.array(ratios)
                lt, gt = int((arr < 1).sum()), int((arr > 1).sum())
                entry[cell] = {"n": len(arr), "r_median": float(np.median(arr)), "r_p25": float(np.quantile(arr, 0.25)),
                               "r_p75": float(np.quantile(arr, 0.75)), "n_r_lt_1": lt, "n_r_gt_1": gt,
                               "n_censored": cens,
                               "sign_test_p": float(binomtest(lt, lt + gt, 0.5).pvalue) if lt + gt else None}
            block["cells"][key] = entry
        prim = block["cells"][f"thr_{THRESHOLDS[0]:g}"]
        if v == 8 and "M-k025" in prim and "M-k4" in prim:
            lo, hi = prim["M-k025"], prim["M-k4"]
            race_lo = lo["r_median"] <= 0.85 and lo["n_r_lt_1"] >= 18
            race_hi = hi["r_median"] >= 1.18 and hi["n_r_gt_1"] >= 18
            help_lo = lo["r_median"] >= 1.18 and lo["n_r_gt_1"] >= 18
            help_hi = hi["r_median"] <= 0.85 and hi["n_r_lt_1"] >= 18
            if race_lo and race_hi:
                verdict = "supports_race"
            elif help_lo and help_hi:
                verdict = "supports_help"
            elif race_lo or race_hi or help_lo or help_hi:
                verdict = "one_sided:" + ",".join(n for n, f in [("race_k025", race_lo), ("race_k4", race_hi),
                                                                 ("help_k025", help_lo), ("help_k4", help_hi)] if f)
            else:
                verdict = "no_clear_effect"
            block["primary_verdict"] = verdict
            m = prim["M-base"]["t_bi_median"]
            block["ic_baseline_t_bi_in_800_2500"] = bool(m is not None and 800 <= m <= 2500)
        result["by_vocab"][str(v)] = block
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4, help="parallel worker processes (one CPU thread each)")
    ap.add_argument("--vocab", type=int, nargs="+", default=[8, 3], help="state counts to run (8 primary, 3 secondary)")
    ap.add_argument("--pilot", action="store_true", help="only M-base on 4 seeds at vocab 8 (spec section 5, item 4)")
    ap.add_argument("--ic-only", action="store_true", help="run the integrity checks and exit")
    ap.add_argument("--analyze-only", action="store_true", help="skip training; analyze cached runs")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="where per-run JSONs are kept (default work/second_task_markov/; on Colab use Drive)")
    ap.add_argument("--out", type=Path, default=None, help="results JSON path")
    args = ap.parse_args()
    global CACHE, OUT
    if args.cache_dir is not None:
        CACHE = args.cache_dir.resolve()
    if args.out is not None:
        OUT = args.out.resolve()

    if args.ic_only:
        ic = integrity_checks()
        print(json.dumps(ic, indent=2))
        return 0 if ic["all_passed"] else 1
    if not args.analyze_only:
        if args.pilot:
            jobs = [make_job("M-base", 8, h, s) for h, s in PILOT]
        else:
            pairs = [(2, s) for s in SEEDS_H2] + [(4, s) for s in SEEDS_H4]
            jobs = [make_job(c, v, h, s) for v in args.vocab for c in CELLS for h, s in pairs]
        todo = [j for j in jobs if not (CACHE / f"{j['name']}.json").exists()]
        print(f"{len(jobs)} runs requested, {len(todo)} to train, {args.jobs} workers", flush=True)
        with Pool(args.jobs, initializer=_set_cache, initargs=(CACHE,)) as pool:
            for i, name in enumerate(pool.imap_unordered(run_cached, todo), 1):
                print(f"[{i}/{len(todo)}] {name}", flush=True)
    res = analyze([8] if args.pilot else args.vocab)
    if args.pilot:
        print(json.dumps(res["by_vocab"]["8"]["cells"][f"thr_{THRESHOLDS[0]:g}"]["M-base"], indent=2))
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(f"wrote {OUT}")
    for v, block in res["by_vocab"].items():
        print(f"vocab {v}: {block['n_runs']} runs; verdict: {block.get('primary_verdict', 'n/a (secondary setting)')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
