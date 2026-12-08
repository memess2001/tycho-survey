"""Exploratory pilot (not pre-registered) on the mechanism of the shifted relay, prompted by an outside review.

Hypothesis under test ("H1"): the relay starts as a one-layer positional shortcut. When the repeat length equals its
minimum (L = rep_min = 12), the query position t is exactly j + 11, so a Layer-0 head looking 11 positions back copies
the target token x_j straight to t, and the direct path Layer 0 -> unembedding is rewarded at once. Layer 1 then builds
on the long offsets that Layer 0 has already learned, which gives the relay for L > 12.

Measurements on fresh exploratory seeds (5000-5011; the confirmation seeds 1048-1071 are not used):

* ``train``: the usual 2-layer MLP setting of the confirmation studies (AdamW 1e-3, warm-up 200, 12,000 steps), either
  unchanged (``base``) or with Layer 0's direct path blocked (``blocked``): Layer 0's attention and MLP outputs still
  reach Layer 1's input, but they are subtracted from the residual stream before the final LayerNorm, so Layer 0 can only
  act through Layer 1. If H1 is right, blocking removes the reward that seeds the relay, and the relay should become rare.
* ``trace``: the first 1,500 steps of ``base`` and of "Layer-0 output learning rate x0.1", every 50 steps, splitting the
  repeat positions by L = 12 versus L > 12: the direct effect of Layer 0 on the target (loss change when Layer 0's
  outputs are removed from the final residual only), Layer-0 attention 11 back, and Layer-1 attention to the true source
  j and to the relay site j + 11. These runs follow the same code path as the full runs (no evaluation in the training
  loop draws random numbers); ``relay_mech_profile.py long`` checked that its 12,000-step trace of seeds 5000 and 5003
  ends bit-identical to the ``train`` run (maximum parameter difference 0). The direct effect is measured by removing
  Layer 0's outputs and re-normalising with ln_f, so it includes a LayerNorm-scale term (outside-review critique).
* ``detach``: like ``base`` in the forward pass, but with no gradient through Layer 0's direct path (stop-gradient on
  Layer 0's contribution to the final residual). This separates "the direct-path gradient drives Layer 0" from "Layer 0's
  output in the final residual changes the forward pass" (dilution, sharing the error), which ``blocked`` confounds.
* ``classify``: the frozen confirmation classifier on the trained runs (with the blocked forward pass for blocked runs).

Usage (repository root, CPU):
  python scripts/analysis_v2/relay_mech_pilot.py train --variant base --work DIR --jobs 4
  python scripts/analysis_v2/relay_mech_pilot.py train --variant blocked --work DIR --jobs 4
  python scripts/analysis_v2/relay_mech_pilot.py train --variant detach --seeds 5000-5011 --work DIR --jobs 4
  python scripts/analysis_v2/relay_mech_pilot.py trace --variant base --work DIR --jobs 4
  python scripts/analysis_v2/relay_mech_pilot.py trace --variant lr01 --work DIR --jobs 4
  python scripts/analysis_v2/relay_mech_pilot.py classify --work DIR --out docs/results/v2_analysis/relay_mech_pilot.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, fname: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lc = _load("relay_lit_controls", "relay_lit_controls.py")
p2 = sys.modules["relay_confirm_phase2"]
SEEDS = {5000: 2, 5001: 2, 5002: 2, 5003: 4, 5004: 4, 5005: 4,
         5006: 2, 5007: 2, 5008: 2, 5009: 4, 5010: 4, 5011: 4}
DELTA = 11                                              # rep_min - 1


def patch_blocked(on: bool | str) -> None:
    """Replace TinyGPT.forward (class-wide, this process only) by a variant without Layer 0's direct path.

    ``on`` true or "blocked": Layer 0's outputs are removed from the final residual (forward and gradient).
    ``on`` == "detach": the forward pass is unchanged, but no gradient flows back through Layer 0's direct path
    (stop-gradient on Layer 0's contribution to the final residual), so Layer 0 learns only through Layer 1.
    """
    import torch

    from tycho.models import transformer as tr

    if not hasattr(tr.TinyGPT, "_orig_forward"):
        tr.TinyGPT._orig_forward = tr.TinyGPT.forward
    if not on:
        tr.TinyGPT.forward = tr.TinyGPT._orig_forward
        return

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
        if on == "detach":
            logits = self.head(self.ln_f(h - d + d.detach()))  # same value; no gradient through the direct path
        else:
            logits = self.head(self.ln_f(h - d))              # Layer 0 reaches the output only through Layer 1
        return (logits, states) if return_hidden else logits

    tr.TinyGPT.forward = forward


def job_for(variant: str, seed: int, steps: int | None = None) -> dict:
    cell = {"base": lc.LCCell("MP-base", "mech-pilot"), "blocked": lc.LCCell("MP-blocked", "mech-pilot"),
            "lr01": lc.LCCell("MP-l0out-lr01", "mech-pilot", l0_out_lr_scale=0.1),
            "detach": lc.LCCell("MP-detach", "mech-pilot")}[variant]
    job = lc.make_job(cell, seed, SEEDS[seed], steps_override=steps)
    job["blocked_direct_path"] = {"blocked": True, "detach": "detach"}.get(variant, False)
    return job


def _train_worker(args):
    variant, seed, work = args
    import torch

    torch.set_num_threads(1)
    patch_blocked({"blocked": True, "detach": "detach"}.get(variant, False))
    return lc.run_one((job_for(variant, seed), str(work), False))


def _probe_measures(model, task) -> dict:
    """Direct effect of Layer 0 on the target, split by repeat length, and the attention offsets of interest."""
    import torch

    pr = task._probe
    x, y, rep, src = pr["x"], pr["y"], pr["rep"].numpy(), pr["src"].numpy()
    T = x.shape[1]
    mask = model.causal_mask[:T, :T]
    with torch.no_grad():
        h0 = model.tok(x) + model.pos(torch.arange(T))
        b0, b1 = model.blocks[0], model.blocks[1]
        y0 = b0.attn(b0.ln1(h0), mask)
        hm = h0 + y0
        m0 = b0.mlp(b0.ln2(hm))
        h1 = hm + m0
        h2 = b1(h1, mask)
        nll = lambda h: -model.head(model.ln_f(h)).log_softmax(-1).gather(-1, y[..., None])[..., 0].double().numpy()
        full, no_a0, no_l0 = nll(h2), nll(h2 - y0), nll(h2 - y0 - m0)
        maps = [a.numpy() for a in model.attention_maps(x)]
    bi, ti = np.nonzero(rep)
    sj = src[bi, ti]
    L = ti - sj + 1
    out = {}
    for tag, sel in (("Lmin", L == 12), ("Lgt", L > 12)):
        b, t, j = bi[sel], ti[sel], sj[sel]
        out[f"loss_{tag}"] = float(full[b, t].mean())
        out[f"direct_attn0_{tag}"] = float((no_a0[b, t] - full[b, t]).mean())
        out[f"direct_l0_{tag}"] = float((no_l0[b, t] - full[b, t]).mean())
        ok = t - DELTA >= 0
        out[f"l0_back11_{tag}"] = float(maps[0][b[ok], :, t[ok], t[ok] - DELTA].max(-1).mean())
        out[f"l1_src_{tag}"] = float(maps[1][b, :, t, j].max(-1).mean())
        site = j + DELTA
        ok = site <= t
        out[f"l1_site_{tag}"] = float(maps[1][b[ok], :, t[ok], site[ok]].max(-1).mean())
    st = p2.measure_stats(model, task)
    out["r1"], out["band_l0"], out["loss_rep"] = st["r1"], st["band_l0"], st["loss_rep"]
    return out


def _trace_worker(args):
    variant, seed, steps, every = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    patch_blocked(variant == "blocked")
    job = job_for(variant, seed, steps=12_000)            # same schedule as the full run; stop early
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    groups: dict[float, list[int]] = {}
    for i, (n, _) in enumerate(named):
        groups.setdefault(lc._param_lr_mult(n, job), []).append(i)
    opts = [(m, idx, LeanOptimizer([params[i] for i in idx], tc)) for m, idx in groups.items()]
    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    rows = []
    for step in range(steps + 1):
        if step % every == 0:
            model.eval()
            rows.append({"step": step, **_probe_measures(model, task)})
            model.train()
        if step == steps:
            break
        xb, yb = task.sample_batch(tc.batch_size, gen)
        loss = task.loss(model(xb), yb)
        lr = lr_at(step, tc) if use_schedule else tc.lr
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        for m, idx, opt in opts:
            opt.step([grads[i] for i in idx], lr * m)
    return {"variant": variant, "seed": seed, "n_head": SEEDS[seed], "rows": rows}


def _classify_worker(path: str) -> dict:
    meta = json.loads(str(np.load(path)["meta_json"]))
    patch_blocked(meta.get("blocked_direct_path", False))
    row = lc._classify_lc_worker(path)
    row["blocked_direct_path"] = meta.get("blocked_direct_path", False)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("train", "trace", "classify"))
    ap.add_argument("--variant", choices=("base", "blocked", "lr01", "detach"), default="base")
    ap.add_argument("--seeds", type=str, default="5000-5005", help="inclusive range, e.g. 5000-5011")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "results" / "v2_analysis" / "relay_mech_pilot.json")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(v) for v in a.seeds.split("-"))
    seeds = [s for s in SEEDS if lo <= s <= hi]
    if a.what == "train":
        with Pool(a.jobs) as pool:
            for msg in pool.imap_unordered(_train_worker, [(a.variant, s, a.work) for s in seeds]):
                print(msg, flush=True)
    elif a.what == "trace":
        with Pool(a.jobs) as pool:
            res = list(pool.imap_unordered(_trace_worker, [(a.variant, s, a.steps, a.every) for s in seeds]))
        (a.work / f"trace_{a.variant}.json").write_text(json.dumps(sorted(res, key=lambda r: r["seed"])) + "\n")
        print("wrote", a.work / f"trace_{a.variant}.json")
    else:
        files = sorted(str(p) for p in a.work.glob("MP-*.npz") if not p.name.endswith(".tmp.npz"))
        with Pool(a.jobs) as pool:
            rows = list(pool.map(_classify_worker, files))
        traces = {v: json.loads((a.work / f"trace_{v}.json").read_text()) for v in ("base", "lr01")
                  if (a.work / f"trace_{v}.json").exists()}
        a.out.write_text(json.dumps({"status": "exploratory pilot, seeds 5000-5011, not pre-registered",
                                     "runs": rows, "traces": traces}, indent=1) + "\n")
        for r in sorted(rows, key=lambda r: (r["cell_id"], r["seed"])):
            print(r["cell_id"], r["seed"], r["n_head"], r["cat"], round(r["loss_rep"], 3), round(r["deep_decoy_over_clean"], 3),
                  r["relay_delta"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
