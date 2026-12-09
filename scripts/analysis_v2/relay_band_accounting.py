"""Exploratory diagnostic (not pre-registered): a full first-order account of Layer-0 band attention.

The Wave-5/6 gradient split (``relay_lit_controls_wave5.py``) projects the Adam step of Layer 0's own attention
parameters (``blocks.0.ln1``, ``blocks.0.attn.qkv``) onto the gradient of ``band_l0`` and splits it into the part that
reaches the loss through Layer 0's direct path and the part that goes through Layer 1. ``band_l0`` also depends on the
token and position embeddings, which that split leaves out. This script replays existing cells (no new training
condition: M1-base, or Layer-0 output learning rate x0.1) with the exact update rule and, at every step, accounts for
the change of ``band_l0`` to first order over *all* parameters it depends on:

* Layer-0 attention parameters: direct path (d -> final residual) and via Layer 1 (d -> block 1 -> final residual);
* embeddings (``tok`` and ``pos``, recorded separately): identity path (h0 -> final residual), through Layer 0's
  direct path (h0 -> d -> final residual), and through Layer 1, either read by block 1 directly (h0 -> block 1) or
  after Layer 0 (h0 -> d -> block 1);
* decoupled weight decay.

The loss gradient is split exactly by the chain rule, each part gets its own first-moment average, and all parts share
the real Adam denominator, so the parts add up to the real update. ``u = grad(band_l0)`` is evaluated at every step, so
the sum of ``u . delta(theta)`` over steps should reproduce the measured change of ``band_l0`` up to second order.

It also records, every ``--every`` steps on the probe set, the loss at the predictable positions with each layer's
write removed from the read-out (how much each layer currently contributes there; this includes a LayerNorm-scale
term), and the raw-gradient pull on Layer 1's band attention with and without Layer 0's direct write at the read-out
(``h2`` versus ``h2 - d``). The counterfactual pull turned out not to be interpretable: removing a write as large as
the embedding takes the forward pass far from the training distribution. It is kept for the record only.

Usage (repository root, CPU):
  python scripts/analysis_v2/relay_band_accounting.py --cell base --seeds 1048,1049,1060,1061 --steps 800 --out OUT.json
  python scripts/analysis_v2/relay_band_accounting.py --cell lr01 --seeds 1048,1049,1060,1061 --steps 800 --out OUT.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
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
N_HEAD = {**{s: 2 for s in range(1048, 1060)}, **{s: 4 for s in range(1060, 1072)}}
CELLS = {"base": lc.LCCell("BA-base", "band-accounting"),
         "lr01": lc.LCCell("BA-l0out-lr01", "band-accounting", l0_out_lr_scale=0.1)}
WINDOWS = ((200, 350), (350, 500), (200, 500), (500, 800))


def _band_mask(task, rep: np.ndarray, T: int):
    import torch

    bi, ti = np.nonzero(rep)
    om = np.zeros((len(bi), T), dtype=np.float32)
    for d in range(task.rep_min - 1, task.rep_max):
        ok = ti >= d
        om[ok, ti[ok] - d] = 1.0
    return torch.as_tensor(bi), torch.as_tensor(ti), torch.as_tensor(om)


def _band_of(block, h_in, cmask, bi, ti, om):
    """Mean attention mass of ``block`` on the band (offsets rep_min-1..rep_max-1) at the probe's repeat positions."""
    attn = block.attn
    x_in = block.ln1(h_in)
    B, T, C = x_in.shape
    q, k, _ = attn.qkv(x_in).split(C, dim=-1)
    q = q.reshape(B, T, attn.n_head, attn.d_head).transpose(1, 2)
    k = k.reshape(B, T, attn.n_head, attn.d_head).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
    att = att.masked_fill(~cmask, float("-inf")).softmax(dim=-1)
    return (att[bi, :, ti, :] * om[:, None, :]).sum(dim=-1).mean()


def run(args):
    cell, seed, steps, every = args
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import ADAM_EPS, LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    job = lc.make_job(CELLS[cell], seed, N_HEAD[seed], steps_override=12_000)   # full schedule, stopped early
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
    att_names = ["blocks.0.ln1.weight", "blocks.0.ln1.bias", "blocks.0.attn.qkv.weight", "blocks.0.attn.qkv.bias"]
    l1_names = ["blocks.1.ln1.weight", "blocks.1.ln1.bias", "blocks.1.attn.qkv.weight", "blocks.1.attn.qkv.bias"]
    emb = [params[index[n]] for n in emb_names]
    att = [params[index[n]] for n in att_names]
    l1p = [params[index[n]] for n in l1_names]
    tracked = emb + att
    tracked_idx = [index[n] for n in emb_names + att_names]
    for i in tracked_idx:
        assert where[i][0] == 1.0, "tracked parameters must run at the base learning rate"
    PATHS_EMB = ("identity", "l0_direct", "l1_only", "l0_then_l1")
    PATHS_ATT = ("l0_direct", "via_l1")
    m_emb = {p: [torch.zeros_like(t) for t in emb] for p in PATHS_EMB}
    m_att = {p: [torch.zeros_like(t) for t in att] for p in PATHS_ATT}
    beta1, beta2 = float(tc.beta1), float(tc.beta2)

    pr = task._probe
    xp, yp, rep = pr["x"], pr["y"], pr["rep"].numpy()
    T = xp.shape[1]
    cmask = model.causal_mask[:T, :T]
    bi, ti, om = _band_mask(task, rep, T)
    b0, b1 = model.blocks[0], model.blocks[1]
    pos_idx = torch.arange(T)

    def band0_and_grad():
        h0 = model.tok(xp) + model.pos(pos_idx)
        band = _band_of(b0, h0, cmask, bi, ti, om)
        return float(band.detach()), [g.detach() for g in torch.autograd.grad(band, tracked)]

    def l1_pull():
        """Raw-gradient pull on Layer 1's band attention on the probe, with and without Layer 0's direct write."""
        h0 = model.tok(xp) + model.pos(pos_idx)
        h1 = b0(h0, cmask)
        d = h1 - h0
        h2 = b1(h1, cmask)
        band1 = _band_of(b1, h1.detach(), cmask, bi, ti, om)
        u1 = torch.autograd.grad(band1, l1p)
        out = {"band_l1": float(band1.detach())}

        def rep_nll(res):
            lp = model.head(model.ln_f(res)).log_softmax(-1)
            return float(-lp[bi, ti, yp[bi, ti]].mean())

        for tag, res in (("actual", h2), ("no_l0_direct", h2 - d.detach())):
            loss = task.loss(model.head(model.ln_f(res)), yp)
            g = torch.autograd.grad(loss, l1p, retain_graph=True)
            out[f"l1_pull_{tag}"] = float(sum((-gi * ui).sum() for gi, ui in zip(g, u1)))
        with torch.no_grad():                       # loss at the predictable positions without each layer's write
            out["nll_rep"] = rep_nll(h2)
            out["nll_rep_no_l0_direct"] = rep_nll(h2 - d)
            out["nll_rep_no_l1"] = rep_nll(h1)
        return out

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    EMB_TAGS = ("tok", "pos")                                             # same order as ``emb``
    keys = ([f"{e}/{p}" for e in EMB_TAGS for p in PATHS_EMB] + [f"att/{p}" for p in PATHS_ATT]
            + [f"{e}/wd" for e in EMB_TAGS] + ["att/wd"])
    per_step = {k: np.zeros(steps) for k in keys}
    band_series = np.zeros(steps + 1)
    probes = []
    max_split_err = 0.0
    band_now, u = band0_and_grad()
    band_series[0] = band_now
    for step in range(steps):
        if step % every == 0:
            probes.append({"step": step, "band_l0": band_now, **l1_pull()})
        x, y = task.sample_batch(tc.batch_size, gen)
        Tb = x.shape[-1]
        mask = model.causal_mask[:Tb, :Tb]
        h0 = model.tok(x) + model.pos(torch.arange(Tb))
        h1 = b0(h0, mask)
        d = h1 - h0
        h2 = b1(h1, mask)
        loss = task.loss(model.head(model.ln_f(h2)), y)
        grads = list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True))
        g_h2, g_h1 = torch.autograd.grad(loss, [h2, h1], retain_graph=True)
        g_l1 = g_h1 - g_h2                                               # what comes back through block 1
        ga_dir = torch.autograd.grad(d, att, grad_outputs=g_h2, retain_graph=True)
        ge_id = torch.autograd.grad(h0, emb, grad_outputs=g_h2, retain_graph=True)
        ge_dir = torch.autograd.grad(d, emb, grad_outputs=g_h2, retain_graph=True)
        ge_l1 = torch.autograd.grad(h0, emb, grad_outputs=g_l1, retain_graph=True)    # block 1 reads h0 itself
        tot_att = [grads[index[n]] for n in att_names]
        tot_emb = [grads[index[n]] for n in emb_names]
        ga = {"l0_direct": ga_dir, "via_l1": [t - a for t, a in zip(tot_att, ga_dir)]}
        ge = {"identity": ge_id, "l0_direct": ge_dir, "l1_only": ge_l1,
              "l0_then_l1": [t - a - b - c for t, a, b, c in zip(tot_emb, ge_id, ge_dir, ge_l1)]}
        if step % 100 == 0:                                               # exact chain-rule check of the residual parts
            chk_a = torch.autograd.grad(d, att, grad_outputs=g_l1, retain_graph=True)
            chk_e2 = torch.autograd.grad(d, emb, grad_outputs=g_l1, retain_graph=True)
            err = max(max(float((c - v).abs().max()) for c, v in zip(chk_a, ga["via_l1"])),
                      max(float((c2 - v).abs().max()) for c2, v in zip(chk_e2, ge["l0_then_l1"])))
            max_split_err = max(max_split_err, err)
        lr = lr_at(step, tc) if use_schedule else tc.lr
        before = [p.detach().clone() for p in tracked]
        for m, idx, opt in opts:
            opt.step([grads[i] for i in idx], lr * m)
        with torch.no_grad():
            for p in PATHS_EMB:
                for mk, gk in zip(m_emb[p], ge[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            for p in PATHS_ATT:
                for mk, gk in zip(m_att[p], ga[p]):
                    mk.lerp_(gk, 1.0 - beta1)
            t_now = opts[0][2].t
            scale = -(lr / (1.0 - beta1 ** t_now))
            bc2 = (1.0 - beta2 ** t_now) ** 0.5
            denoms = []
            for i in tracked_idx:
                _, opt, k = where[i]
                denoms.append(opt.exp_avg_sq[k].sqrt() / bc2 + ADAM_EPS)
            n_emb = len(emb)
            for p in PATHS_EMB:
                for e, mk, dn, uk in zip(EMB_TAGS, m_emb[p], denoms[:n_emb], u[:n_emb]):
                    per_step[f"{e}/{p}"][step] = float((scale * mk / dn * uk).sum())
            for p in PATHS_ATT:
                per_step[f"att/{p}"][step] = sum(float((scale * mk / dn * uk).sum())
                                                 for mk, dn, uk in zip(m_att[p], denoms[n_emb:], u[n_emb:]))
            wd = lr * float(tc.weight_decay) if tc.optimizer == "adamw" else 0.0
            for e, b, uk in zip(EMB_TAGS, before[:n_emb], u[:n_emb]):
                per_step[f"{e}/wd"][step] = float((-wd * b * uk).sum())
            per_step["att/wd"][step] = sum(float((-wd * b * uk).sum()) for b, uk in zip(before[n_emb:], u[n_emb:]))
        band_now, u = band0_and_grad()
        band_series[step + 1] = band_now
    probes.append({"step": steps, "band_l0": band_now, **l1_pull()})
    windows = {}
    for lo, hi in WINDOWS:
        if hi > steps:
            continue
        parts = {k: float(per_step[k][lo:hi].sum()) for k in keys}
        total = sum(parts.values())
        for e in EMB_TAGS:                                                # both routes through block 1
            parts[f"{e}/via_l1"] = parts[f"{e}/l1_only"] + parts[f"{e}/l0_then_l1"]
        for p in PATHS_EMB + ("via_l1", "wd"):                            # token + position, for convenience
            parts[f"emb/{p}"] = parts[f"tok/{p}"] + parts[f"pos/{p}"]
        windows[f"{lo}-{hi}"] = {"actual": float(band_series[hi] - band_series[lo]), "first_order_total": total, **parts}
    return {"cell": cell, "seed": seed, "n_head": N_HEAD[seed], "steps": steps, "max_split_err": max_split_err,
            "windows": windows, "probes": probes,
            "band_l0_every25": [float(band_series[s]) for s in range(0, steps + 1, 25)],
            "per25": {k: [float(per_step[k][s:s + 25].sum()) for s in range(0, steps, 25)] for k in keys}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=tuple(CELLS), default="base")
    ap.add_argument("--seeds", type=str, default="1048,1049,1060,1061")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    with Pool(a.jobs) as pool:
        res = pool.map(run, [(a.cell, s, a.steps, a.every) for s in seeds])
    a.out.write_text(json.dumps(res) + "\n")
    for r in res:
        for w, v in r["windows"].items():
            print(r["cell"], r["seed"], w, "actual %+.3f first-order %+.3f" % (v["actual"], v["first_order_total"]),
                  {k: round(x, 3) for k, x in v.items() if k not in ("actual", "first_order_total")}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
