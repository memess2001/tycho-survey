"""Exploratory diagnostic (not pre-registered as a wave): why Layer 1 takes the band first under RoPE.

Lean replay (exact update rule of the runner, no accounting) of three variants of the 2-layer MLP model:

* ``abs``: M1-base (learned absolute positions);
* ``rope``: ``W7-5-rope-1e3`` (position table zeroed and frozen, RoPE on Q and K in every block);
* ``rope_const``: the RoPE model plus one learned constant vector added to the embedding at every position
  (initialised like a token embedding). It carries no position information: the model still knows distance only
  through RoPE, but Layer 0 now reads a content-independent component.

Every 25 steps (up to step 1,500, then every 500) it records, on the probe set and for each layer: the attention
mass on the band (offsets rep_min-1..rep_max-1 at the predictable positions); the share of the variance of the
attention scores that is a function of position alone (``pos_share``: variance over key positions of the batch-mean
score, over the variance over batch and key positions, query positions t >= 32); the share of the energy of the
layer's attention input that does not depend on content (``posconst_share``: batch mean at each position;
``const_share``: mean over batch and positions); and the loss increase at the predictable positions when each
layer's write is removed from the read-out. ``--final-eval`` adds the frozen behavioural criterion.

The ``rope`` variant reproduces the server's ``W7-5-rope-1e3`` medians (``band_l0`` 0.502 and ``band_l1`` 0.899 at
step 600; step-400 read-out gains -0.0021 and +0.0431).

Usage (repository root, CPU):
  python scripts/analysis_v2/relay_rope_handle.py --variant rope_const --steps 800 --out OUT.json
  python scripts/analysis_v2/relay_rope_handle.py --variant rope_const --seeds 1048,1060 --steps 12000 \
      --final-eval --out OUT.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


w7 = _load("relay_lit_controls_wave7")
p2 = w7.p2
N_HEAD = {**{s: 2 for s in range(1048, 1060)}, **{s: 4 for s in range(1060, 1072)}}


def run(args):
    variant, seed, steps, final_eval = args          # variant: "abs" | "rope" | "rope_const"
    import torch

    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    cell = w7.CELL_MAP["W7-5-rope-1e3"] if variant.startswith("rope") else w7.W7Cell("abs-base", "x")
    job = w7.make_job(cell, seed, N_HEAD[seed])
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    rope = variant.startswith("rope")
    if rope:
        p2.patch_model_for_rope(model)
    if variant == "rope_const":
        g = torch.Generator().manual_seed(7_000_003 + seed)
        model.const = torch.nn.Parameter(torch.empty(model.d_model).normal_(0.0, 0.02, generator=g))

        def forward(self, idx, return_hidden=False):
            T = idx.shape[-1]
            h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device)) + self.const
            mask = self.causal_mask[:T, :T]
            states = [h]
            for block in self.blocks:
                h = block(h, mask)
                states.append(h)
            logits = self.head(self.ln_f(h))
            return (logits, states) if return_hidden else logits

        model.forward = types.MethodType(forward, model)
    model.train()
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    opt = LeanOptimizer(params, tc)

    pr = task._probe
    xp, yp, rep = pr["x"], pr["y"], pr["rep"].numpy()
    T = xp.shape[1]
    bi, ti = np.nonzero(rep)
    om = np.zeros((len(bi), T), dtype=np.float32)
    for dd in range(task.rep_min - 1, task.rep_max):
        ok = ti >= dd
        om[ok, ti[ok] - dd] = 1.0
    bi_t, ti_t, om_t = torch.as_tensor(bi), torch.as_tensor(ti), torch.as_tensor(om)
    cmask = model.causal_mask[:T, :T]
    cs = [p2.rope_cos_sin(model.max_len, b.attn.d_head) for b in model.blocks] if rope else None

    def scores(block, x_in, li):
        attn = block.attn
        x = block.ln1(x_in)
        B, TT, C = x.shape
        q, k, _ = attn.qkv(x).split(C, dim=-1)
        q = q.reshape(B, TT, attn.n_head, attn.d_head).transpose(1, 2)
        k = k.reshape(B, TT, attn.n_head, attn.d_head).transpose(1, 2)
        if rope:
            q = p2.apply_rope(q, *cs[li])
            k = p2.apply_rope(k, *cs[li])
        return (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head)), x

    def probe():
        with torch.no_grad():
            _, st = model(xp, return_hidden=True)
            out = {}
            for li, block in enumerate(model.blocks):
                s, x = scores(block, st[li], li)                       # (B, H, T, T)
                att = s.masked_fill(~cmask, float("-inf")).softmax(-1)
                out[f"band_l{li}"] = float((att[bi_t, :, ti_t, :] * om_t[:, None, :]).sum(-1).mean())
                # share of the score variance (over batch and key position, per head and query position t >= 32)
                # that is a function of position alone (the batch mean)
                sm = s.mean(0, keepdim=True)                           # content-independent part
                tot, posv = 0.0, 0.0
                for t in range(32, T):
                    row = s[:, :, t, :t + 1]
                    mrow = sm[:, :, t, :t + 1]
                    tot += float(((row - row.mean(dim=(0, 2), keepdim=True)) ** 2).mean())
                    posv += float(((mrow - mrow.mean(dim=2, keepdim=True)) ** 2).mean())
                out[f"pos_share_l{li}"] = posv / max(tot, 1e-30)
                out[f"score_sd_l{li}"] = (tot / (T - 32)) ** 0.5
                xm = x.mean(dim=(0, 1))                                # constant part of the block's attention input
                out[f"const_share_l{li}"] = float((xm ** 2).sum() / (x ** 2).sum(-1).mean())
                xp_ = x.mean(dim=0)                                    # content-independent part at each position
                out[f"posconst_share_l{li}"] = float((xp_ ** 2).sum(-1).mean() / (x ** 2).sum(-1).mean())
            h0, h1, h2 = st[0], st[1], st[2]
            d = h1 - h0

            def nll(res):
                lp = model.head(model.ln_f(res)).log_softmax(-1)
                return float(-lp[bi_t, ti_t, yp[bi_t, ti_t]].mean())

            base = nll(h2)
            out.update(nll_rep=base, gain_l0_direct=nll(h2 - d) - base, gain_l1=nll(h1) - base)
            return out

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")
    rows = []
    for step in range(steps):
        if (step % 25 == 0 and step <= 1500) or step % 500 == 0:
            rows.append({"step": step, **probe()})
        x, y = task.sample_batch(tc.batch_size, gen)
        loss = task.loss(model(x), y)
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        opt.step(grads, lr_at(step, tc) if use_schedule else tc.lr)
    rows.append({"step": steps, **probe()})
    res = {"variant": variant, "seed": seed, "n_head": N_HEAD[seed], "steps": steps, "rows": rows}
    if final_eval:
        model.eval()
        smp = w7._get_sample_pair(task.rep_min, task.rep_max)
        with torch.no_grad():
            sc = p2.fp.score(p2.fp.true_token(p2.fp.probabilities(model, smp["x"]), smp), smp)
        res["loss_rep"] = float(sc["loss_rep"])
        res["decoy"] = float(sc["deep_decoy_over_clean"])
        res["is_bt"] = bool(res["loss_rep"] < p2.LOSS_T_THRESH and res["decoy"] >= p2.DECOY_T_THRESH)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("abs", "rope", "rope_const"), required=True)
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in range(1048, 1072)))
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--final-eval", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    with Pool(a.jobs) as pool:
        res = pool.map(run, [(a.variant, s, a.steps, a.final_eval) for s in seeds])
    a.out.write_text(json.dumps(res) + "\n")
    st = [row["step"] for row in res[0]["rows"]]
    shown = (0, 100, 200, 300, 400, 500, 600, 800)
    for k in ("band_l0", "band_l1", "pos_share_l0", "pos_share_l1", "const_share_l0", "const_share_l1",
              "posconst_share_l0", "posconst_share_l1", "gain_l0_direct", "gain_l1"):
        arr = np.array([[row[k] for row in r["rows"]] for r in res])
        print(f"{k:17s}", " ".join(f"{s}:{np.median(arr[:, i]):.4f}" for i, s in enumerate(st) if s in shown),
              flush=True)
    if a.final_eval:
        print("B_T:", sum(r["is_bt"] for r in res), "/", len(res),
              [(r["seed"], round(r["loss_rep"], 3), round(r["decoy"], 3)) for r in res])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
