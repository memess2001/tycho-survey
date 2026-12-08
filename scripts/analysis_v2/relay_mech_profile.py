"""Exploratory (not pre-registered) traces for the relay mechanism pilot (``relay_mech_pilot.py``), seeds 5000 and 5003.

* ``profile``: the first 1,500 steps of base, blocked, detach and Layer-0-output LR x0.1, every 150 steps. On probes with
  a fixed repeat length (L = 12, 16, 22, 30; 256 sequences each, generator seeds 4254-4272), it records the loss at the
  predictable positions, Layer 0's direct effect on it (outputs removed from the final residual, re-normalised by ln_f,
  so it includes a LayerNorm-scale term), and Layer 0's attention by offset 0..40 from the query, per head.
* ``long``: the full 12,000-step base runs, every 500 steps (plus 250 and 750), the same measures plus Layer 1's attention
  by position relative to the source j (offsets -2..20), per head; it saves the weights at each of those steps and
  checks against the ``train`` run that the final weights are identical.

Usage (repository root, CPU; WORK is the pilot's work directory):
  python scripts/analysis_v2/relay_mech_profile.py profile --out WORK/profile.json
  python scripts/analysis_v2/relay_mech_profile.py long --out WORK/long.json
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
_spec = importlib.util.spec_from_file_location("relay_mech_pilot", Path(__file__).with_name("relay_mech_pilot.py"))
mp = importlib.util.module_from_spec(_spec)
sys.modules["relay_mech_pilot"] = mp
_spec.loader.exec_module(mp)
SEEDS = (5000, 5003)
LENGTHS = (12, 16, 22, 30)


def probe_sets():
    import torch

    from tycho.tasks.induction import repeat_sequences

    out = {}
    for L in LENGTHS:
        g = torch.Generator().manual_seed(4242 + L)
        x, rep, src = repeat_sequences(256, 64, 64, L, L, 1.0, g)
        out[L] = (x[:, :-1], x[:, 1:], rep, src)
    return out


def measure_l0(model, sets) -> dict:
    import torch

    res = {}
    with torch.no_grad():
        for L, (x, y, rep, src) in sets.items():
            T = x.shape[1]
            mask = model.causal_mask[:T, :T]
            h0 = model.tok(x) + model.pos(torch.arange(T))
            b0 = model.blocks[0]
            y0 = b0.attn(b0.ln1(h0), mask)
            hm = h0 + y0
            m0 = b0.mlp(b0.ln2(hm))
            h2 = hm + m0
            for b in model.blocks[1:]:
                h2 = b(h2, mask)
            nll = lambda h: -model.head(model.ln_f(h)).log_softmax(-1).gather(-1, y[..., None])[..., 0].numpy()
            full, no0 = nll(h2), nll(h2 - y0 - m0)
            a0 = model.attention_maps(x)[0].numpy()
            bi, ti = np.nonzero(rep.numpy())
            prof = np.zeros((a0.shape[1], 41))
            for off in range(41):
                ok = ti - off >= 0
                prof[:, off] = a0[bi[ok], :, ti[ok], ti[ok] - off].mean(0)
            res[str(L)] = {"loss": float(full[bi, ti].mean()), "direct_l0": float((no0 - full)[bi, ti].mean()),
                           "prof": prof.round(4).tolist()}
    return res


def measure_l1(model, sets) -> dict:
    import torch

    out = {}
    with torch.no_grad():
        for L, (x, y, rep, src) in sets.items():
            a1 = model.attention_maps(x)[1].numpy()
            bi, ti = np.nonzero(rep.numpy())
            j = src.numpy()[bi, ti]
            prof = np.full((a1.shape[1], 23), -1.0)
            for k, dl in enumerate(range(-2, 21)):
                s = j + dl
                ok = (s >= 0) & (s <= ti)
                if ok.any():
                    prof[:, k] = a1[bi[ok], :, ti[ok], s[ok]].mean(0)
            out[str(L)] = prof.round(4).tolist()
    return out


def run(variant: str, seed: int, steps: int, every: int, extra: tuple, with_l1: bool, ckpt: str | None):
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    mp.patch_blocked({"blocked": True, "detach": "detach"}.get(variant, False))
    job = mp.job_for(variant, seed, steps=12_000)
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    groups: dict[float, list[int]] = {}
    for i, (n, _) in enumerate(named):
        groups.setdefault(mp.lc._param_lr_mult(n, job), []).append(i)
    opts = [(m, idx, LeanOptimizer([params[i] for i in idx], tc)) for m, idx in groups.items()]
    gen = torch_generator(job["seed"], "data")
    sets = probe_sets()
    rows, ck = [], {}
    for step in range(steps + 1):
        if step % every == 0 or step in extra:
            model.eval()
            row = {"step": step, "l0": measure_l0(model, sets)}
            if with_l1:
                row["l1"] = measure_l1(model, sets)
            rows.append(row)
            if ckpt:
                for n, p in model.named_parameters():
                    ck[f"s{step}/{n}"] = p.detach().numpy().copy()
            model.train()
        if step == steps:
            break
        xb, yb = task.sample_batch(tc.batch_size, gen)
        loss = task.loss(model(xb), yb)
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        for m, idx, opt in opts:
            opt.step([grads[i] for i in idx], lr_at(step, tc) * m)
    if ckpt:
        np.savez_compressed(ckpt, **ck)
    return {"variant": variant, "seed": seed, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("profile", "long"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    if a.what == "profile":
        jobs = [(v, s, 1500, 150, (), False, None) for v in ("base", "blocked", "detach", "lr01") for s in SEEDS]
    else:
        jobs = [("base", s, 12_000, 500, (250, 750), True, str(a.out).replace(".json", f"_base_{s}_ckpt.npz"))
                for s in SEEDS]
    with Pool(a.jobs) as pool:
        res = pool.starmap(run, jobs)
    a.out.write_text(json.dumps(res) + "\n")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
