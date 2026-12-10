"""Exploratory diagnostic (not pre-registered): what raises Layer 1's band attention, and a windowed stop-gradient.

Companion of ``relay_band_accounting.py`` (which accounts for Layer 0's band attention). Same replay of existing
cells with the exact update rule (``base`` = M1-base, ``lr01`` = Layer-0 output learning rate x0.1). Two modes:

* default: account for the change of ``band_l1`` (Layer 1's attention mass on offsets rep_min-1..rep_max-1 at the
  probe's predictable positions) over every parameter it depends on, with each parameter's update split by the
  route its loss gradient took:

  - embeddings (``tok``, ``pos``): ``identity`` (h0 -> read-out), ``l0_direct`` (h0 -> d -> read-out), ``l1_only``
    (h0 -> block 1) and ``l0_then_l1`` (h0 -> d -> block 1), where d = h1 - h0 is Layer 0's write;
  - Layer-0 parameters, in three groups (``l0pat``: ln1 and the q, k rows of qkv; ``l0val``: the v rows and proj;
    ``l0mlp``: ln2 and the MLP): ``direct`` (d -> read-out) or ``via_l1`` (d -> block 1);
  - Layer 1's own pattern parameters (``l1pat``: ln1 and qkv), a single route;
  - ``rest/*``: the actual update minus the Adam parts above, i.e. decoupled weight decay.

  Every route gets its own first-moment average and all share the real Adam denominator and per-parameter learning
  rate, so the parts add up to the real update. The update is weighted by the mean of ``grad(band_l1)`` before and
  after the step (trapezoid rule), because a plain first-order account over-states the change once ``band_l1``
  saturates (closure 1.1-1.7 on steps 200-500 of the throttled cell; the trapezoid rule closes it).

* ``--lean``: no accounting, only the probe read-outs every 25 steps (both band attentions and the loss increase at
  the predictable positions when each layer's write is removed from the read-out). Fast.

``--stop-from A --stop-until B`` applies the Wave-7 ``stop_l1_in`` forward on steps A <= step < B: block 1 (attention
and MLP) reads Layer 0's write without gradient, the residual stream still carries it to the read-out; the forward
pass is unchanged. With A = 0, B = 600 this is ``W7-1`` (the lean mode reproduces the server's ``band_l0`` and
``band_l1`` of ``W7-1-lr01-stopL1`` at steps 400 and 600 to four decimals on seeds 1048, 1049, 1060, 1061).

Usage (repository root, CPU):
  python scripts/analysis_v2/relay_band_l1_accounting.py --cell lr01 --seeds 1048,1049 --steps 650 --out OUT.json
  python scripts/analysis_v2/relay_band_l1_accounting.py --cell lr01 --lean --steps 800 --stop-from 350 \
      --stop-until 600 --out OUT.json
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


ba = _load("relay_band_accounting", "relay_band_accounting.py")
lc = ba.lc
PATHS_EMB = ("identity", "l0_direct", "l1_only", "l0_then_l1")
PATHS_L0 = ("direct", "via_l1")
KEYS = ([f"{e}/{p}" for e in ("tok", "pos") for p in PATHS_EMB]
        + [f"{g}/{p}" for g in ("l0pat", "l0val", "l0mlp") for p in PATHS_L0] + ["l1pat/own"]
        + ["rest/emb", "rest/l0", "rest/l1"])


def run(args):
    cell, seed, steps, stop_from, stop_until, lean = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import ADAM_EPS, LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    job = lc.make_job(ba.CELLS[cell], seed, ba.N_HEAD[seed], steps_override=12_000)   # full schedule, stopped early
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    index = {n: i for i, (n, _) in enumerate(named)}
    groups: dict[float, list[int]] = {}
    for i, (n, _) in enumerate(named):
        groups.setdefault(lc._param_lr_mult(n, job), []).append(i)
    opts = [(m, idx, LeanOptimizer([params[i] for i in idx], tc)) for m, idx in groups.items()]
    where = {i: (m, opt, k) for m, idx, opt in opts for k, i in enumerate(idx)}   # param index -> its optimizer slot

    emb_names = ["tok.weight", "pos.weight"]
    l0_names = [n for n, _ in named if n.startswith("blocks.0.")]
    l1_names = ["blocks.1.ln1.weight", "blocks.1.ln1.bias", "blocks.1.attn.qkv.weight", "blocks.1.attn.qkv.bias"]
    emb = [params[index[n]] for n in emb_names]
    l0 = [params[index[n]] for n in l0_names]
    l1 = [params[index[n]] for n in l1_names]
    tracked = emb + l0 + l1
    tracked_idx = [index[n] for n in emb_names + l0_names + l1_names]
    n_e, n_0 = len(emb), len(l0)
    C = model.tok.weight.shape[1]
    m_emb = {p: [torch.zeros_like(t) for t in emb] for p in PATHS_EMB}
    m_l0 = {p: [torch.zeros_like(t) for t in l0] for p in PATHS_L0}
    m_l1 = [torch.zeros_like(t) for t in l1]
    beta1, beta2 = float(tc.beta1), float(tc.beta2)

    def l0_group(name: str) -> list[tuple[str, slice | None]]:
        if ".ln1." in name:
            return [("l0pat", None)]
        if ".attn.qkv." in name:                                         # rows: q, k, v
            return [("l0pat", slice(0, 2 * C)), ("l0val", slice(2 * C, 3 * C))]
        if ".attn.proj." in name:
            return [("l0val", None)]
        return [("l0mlp", None)]

    pr = task._probe
    xp, yp, rep = pr["x"], pr["y"], pr["rep"].numpy()
    T = xp.shape[1]
    cmask = model.causal_mask[:T, :T]
    bi, ti, om = ba._band_mask(task, rep, T)
    b0, b1 = model.blocks[0], model.blocks[1]
    pos_idx = torch.arange(T)

    def band1_and_grad():
        h0 = model.tok(xp) + model.pos(pos_idx)
        band1 = ba._band_of(b1, b0(h0, cmask), cmask, bi, ti, om)
        u = torch.autograd.grad(band1, tracked, allow_unused=True, materialize_grads=True)
        return float(band1.detach()), [g.detach() for g in u]

    def probe():
        with torch.no_grad():
            h0 = model.tok(xp) + model.pos(pos_idx)
            h1 = b0(h0, cmask)
            d = h1 - h0
            h2 = b1(h1, cmask)

            def nll(res):
                lp = model.head(model.ln_f(res)).log_softmax(-1)
                return float(-lp[bi, ti, yp[bi, ti]].mean())

            base = nll(h2)
            return {"band_l0": float(ba._band_of(b0, h0, cmask, bi, ti, om)),
                    "band_l1": float(ba._band_of(b1, h1, cmask, bi, ti, om)),
                    "nll_rep": base, "gain_l0_direct": nll(h2 - d) - base, "gain_l1": nll(h1) - base}

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    per_step = {k: np.zeros(steps) for k in KEYS}
    band1_series = np.zeros(steps + 1)
    rows = []
    max_split_err = 0.0
    if not lean:
        band1_series[0], u = band1_and_grad()
    for step in range(steps):
        if step % 25 == 0:
            rows.append({"step": step, **probe()})
        x, y = task.sample_batch(tc.batch_size, gen)
        Tb = x.shape[-1]
        mask = model.causal_mask[:Tb, :Tb]
        h0 = model.tok(x) + model.pos(torch.arange(Tb))
        h1 = b0(h0, mask)
        d = h1 - h0
        cut = stop_from <= step < stop_until
        if cut:      # the W7-1 forward: all of block 1 reads d without gradient; d reaches the read-out directly
            x_in = h1.detach() + (h0 - h0.detach())
            a1 = b1.attn(b1.ln1(x_in), mask)
            h2 = (h1 + a1) + b1.mlp(b1.ln2(x_in + a1))
        else:
            h2 = b1(h1, mask)
        loss = task.loss(model.head(model.ln_f(h2)), y)
        lr = lr_at(step, tc) if use_schedule else tc.lr
        if lean:
            grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
            for m, idx, opt in opts:
                opt.step([grads[i] for i in idx], lr * m)
            continue
        grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
        g_h2 = torch.autograd.grad(loss, h2, retain_graph=True)[0]
        g_l0_dir = torch.autograd.grad(d, l0, grad_outputs=g_h2, retain_graph=True, allow_unused=True,
                                       materialize_grads=True)
        ge_id = torch.autograd.grad(h0, emb, grad_outputs=g_h2, retain_graph=True)
        ge_dir = torch.autograd.grad(d, emb, grad_outputs=g_h2, retain_graph=True)
        tot_emb = [grads[index[n]] for n in emb_names]
        if cut:      # block 1 reads h0 with gradient and d without: the rest of the embedding gradient is l1_only
            ge_l1 = [t - a - b for t, a, b in zip(tot_emb, ge_id, ge_dir)]
            ge_l0l1 = [torch.zeros_like(t) for t in emb]
        else:
            g_x = torch.autograd.grad(loss, h1, retain_graph=True)[0] - g_h2          # what comes back through block 1
            ge_l1 = torch.autograd.grad(h0, emb, grad_outputs=g_x, retain_graph=True)
            ge_l0l1 = [t - a - b - c for t, a, b, c in zip(tot_emb, ge_id, ge_dir, ge_l1)]
            if step % 100 == 0:                                           # exact chain-rule check of the residual part
                chk = torch.autograd.grad(d, emb, grad_outputs=g_x, retain_graph=True)
                max_split_err = max(max_split_err, max(float((c - v).abs().max()) for c, v in zip(chk, ge_l0l1)))
        tot_l0 = [grads[index[n]] for n in l0_names]
        g_l0 = {"direct": g_l0_dir, "via_l1": [t - a for t, a in zip(tot_l0, g_l0_dir)]}
        ge = {"identity": ge_id, "l0_direct": ge_dir, "l1_only": ge_l1, "l0_then_l1": ge_l0l1}
        g_l1own = [grads[index[n]] for n in l1_names]
        before = [p.detach().clone() for p in tracked]
        for m, idx, opt in opts:
            opt.step([grads[i] for i in idx], lr * m)
        band1_series[step + 1], u_new = band1_and_grad()
        u_mid = [0.5 * (a + b) for a, b in zip(u, u_new)]                 # trapezoid rule
        with torch.no_grad():
            for p in PATHS_EMB:
                for mk, gk in zip(m_emb[p], ge[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            for p in PATHS_L0:
                for mk, gk in zip(m_l0[p], g_l0[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            for mk, gk in zip(m_l1, g_l1own):
                mk.lerp_(gk, 1.0 - beta1)
            t_now = opts[0][2].t
            bc2 = (1.0 - beta2 ** t_now) ** 0.5
            scales, denoms = [], []
            for i in tracked_idx:
                mlt, opt, k = where[i]
                scales.append(-(lr * mlt / (1.0 - beta1 ** t_now)))
                denoms.append(opt.exp_avg_sq[k].sqrt() / bc2 + ADAM_EPS)
            actual = [float(((p.detach() - b) * uk).sum()) for p, b, uk in zip(tracked, before, u_mid)]
            acc = {"emb": 0.0, "l0": 0.0, "l1": 0.0}
            for j, e in enumerate(("tok", "pos")):
                for p in PATHS_EMB:
                    v = float((scales[j] * m_emb[p][j] / denoms[j] * u_mid[j]).sum())
                    per_step[f"{e}/{p}"][step] = v
                    acc["emb"] += v
            for j, name in enumerate(l0_names):
                jj = n_e + j
                for p in PATHS_L0:
                    contrib = scales[jj] * m_l0[p][j] / denoms[jj] * u_mid[jj]
                    for gname, sl in l0_group(name):
                        v = float((contrib if sl is None else contrib[sl]).sum())
                        per_step[f"{gname}/{p}"][step] += v
                        acc["l0"] += v
            for j in range(len(l1_names)):
                jj = n_e + n_0 + j
                v = float((scales[jj] * m_l1[j] / denoms[jj] * u_mid[jj]).sum())
                per_step["l1pat/own"][step] += v
                acc["l1"] += v
            per_step["rest/emb"][step] = sum(actual[:n_e]) - acc["emb"]
            per_step["rest/l0"][step] = sum(actual[n_e:n_e + n_0]) - acc["l0"]
            per_step["rest/l1"][step] = sum(actual[n_e + n_0:]) - acc["l1"]
        u = u_new
    rows.append({"step": steps, **probe()})
    out = {"cell": cell, "seed": seed, "n_head": ba.N_HEAD[seed], "steps": steps, "stop_from": stop_from,
           "stop_until": stop_until, "lean": bool(lean), "rows": rows}
    if not lean:
        out["max_split_err"] = max_split_err
        out["band_l1_every25"] = [float(band1_series[s]) for s in range(0, steps + 1, 25)]
        out["per25"] = {k: [float(per_step[k][s:s + 25].sum()) for s in range(0, steps, 25)] for k in KEYS}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=tuple(ba.CELLS), default="lr01")
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in range(1048, 1072)))
    ap.add_argument("--steps", type=int, default=650)
    ap.add_argument("--stop-from", type=int, default=0)
    ap.add_argument("--stop-until", type=int, default=0)
    ap.add_argument("--lean", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    with Pool(a.jobs) as pool:
        res = pool.map(run, [(a.cell, s, a.steps, a.stop_from, a.stop_until, a.lean) for s in seeds])
    a.out.write_text(json.dumps(res) + "\n")
    st = [row["step"] for row in res[0]["rows"]]
    for k in ("band_l0", "band_l1", "gain_l0_direct", "gain_l1"):
        arr = np.array([[row[k] for row in r["rows"]] for r in res])
        print(k, " ".join(f"{s}:{np.median(arr[:, i]):.3f}" for i, s in enumerate(st) if s % 50 == 0 and s >= 200),
              flush=True)
    if not a.lean:
        n = a.steps // 25
        for r in res:
            tot = sum(sum(v) for v in r["per25"].values())
            act = r["band_l1_every25"][n] - r["band_l1_every25"][0]
            print(r["cell"], r["seed"], f"band_l1 actual {act:+.4f} accounted {tot:+.4f} "
                  f"split_err {r['max_split_err']:.1e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
