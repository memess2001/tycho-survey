"""v0.6 Step-3 Blind RoPE Suite (4 cells x 24 confirmation seeds = 96 runs, 12,000 steps).

Pre-registered directional predictions:
  - Advisor Claude: `notes/v06_principle_and_race_model_plan_2026-12-14.md` §3 (`b9a5c81`),
                    `notes/v06_spec_check_2026-12-14.md` §2.6 (`383c7e4`),
                    `notes/v06_results_check_2026-12-14.md` §4 (`56ab29a`)
  - Antigravity:    `docs/results/v06_race_model_and_rho_spec.md` §5 (`178356c`, `378d4aa`)
Frozen quantitative blind predictions (Formulations B and A):
  - `docs/results/v2_analysis/v06_race_model_retrodiction.json` (`817997b`)

Cells (2L RoPE + MLP, lr=1e-3, AdamW wd=0.1, warmup=200, confirmation seeds 1048..1071, 12k steps):
  1. V06-S3-rope-const025x-k4 : learned const (0.25x init, std=0.005) + direct-gradient scale k=4.0 on [0, 1000)
  2. V06-S3-rope-const1x-k025 : learned const (1.0x init, std=0.02) + direct-gradient scale k=0.25 on [0, 1000)
  3. V06-S3-rope-bos          : vocab=65 with learnable <BOS>=64 (std=0.02) prepended at pos 0; loss & all
                                readouts skip pos 0 with predictable indices shifted +1
  4. V06-S3-rope-bos-blocked  : V06-S3-rope-bos + Layer-0 direct path blocked (h_out = h2 - d)

Cache (isolated): work/v06_step3_rope_suite/
Outputs:
  - docs/results/v2_analysis/v06_step3_rope_results.json
  - docs/results/v2_analysis/v06_step3_rope_early_curves_summary.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import types
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    p = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


s6 = _load("relay_lit_controls_wave7_s6")
w7 = s6.w7
p2 = s6.p2
an = s6.an
rc = s6.rc

CACHE_DIR = REPO / "work" / "v06_step3_rope_suite"
OUT_RESULTS = REPO / "docs" / "results" / "v2_analysis" / "v06_step3_rope_results.json"
OUT_EARLY = REPO / "docs" / "results" / "v2_analysis" / "v06_step3_rope_early_curves_summary.json"
FROZEN_MODEL_JSON = REPO / "docs" / "results" / "v2_analysis" / "v06_race_model_retrodiction.json"
W7_RESULTS_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_results.json"
S4_RESULTS_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_supp_results.json"
S6_RESULTS_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_s6_results.json"

SEEDS_H2 = list(range(1048, 1060))
SEEDS_H4 = list(range(1060, 1072))
SEEDS_ALL = SEEDS_H2 + SEEDS_H4

BOS_TOKEN_ID = 64

S3_EXTRA_KEYS = (
    "pos_share_l0", "pos_share_l1",
    "const_share_l0", "const_share_l1",
    "posconst_share_l0", "posconst_share_l1",
    "const_rms",
    "bos_attn_l0", "bos_attn_l1",
    "bos_attn_l0_all", "bos_attn_l1_all",
)
S3_STAT_KEYS = tuple(w7.W7_STAT_KEYS) + S3_EXTRA_KEYS


@dataclass(frozen=True)
class S3Cell:
    cell_id: str
    role: str
    use_const: bool = False
    const_scale: float = 1.0
    const_learnable: bool = True
    direct_k: float = 1.0
    switch_step: int = 1000
    use_bos: bool = False
    blocked: bool = False
    steps: int = 12_000
    note: str = ""


S3_CELLS: list[S3Cell] = [
    S3Cell(
        "V06-S3-rope-const025x-k4", "compensation",
        use_const=True, const_scale=0.25, const_learnable=True, direct_k=4.0, switch_step=1000,
        note="RoPE + learned const 0.25x + direct-grad scale k=4.0 on [0, 1000)",
    ),
    S3Cell(
        "V06-S3-rope-const1x-k025", "compensation",
        use_const=True, const_scale=1.0, const_learnable=True, direct_k=0.25, switch_step=1000,
        note="RoPE + learned const 1.0x + direct-grad scale k=0.25 on [0, 1000)",
    ),
    S3Cell(
        "V06-S3-rope-bos", "bos_boundary",
        use_const=False, direct_k=1.0, use_bos=True, blocked=False,
        note="RoPE + prepended learnable <BOS>=64 (vocab=65, max_len=65; loss & readouts skip pos 0)",
    ),
    S3Cell(
        "V06-S3-rope-bos-blocked", "bos_boundary",
        use_const=False, direct_k=1.0, use_bos=True, blocked=True,
        note="V06-S3-rope-bos + Layer-0 direct path blocked",
    ),
]
CELL_MAP = {c.cell_id: c for c in S3_CELLS}


def make_job(sp: S3Cell, seed: int, n_head: int, steps_override: int | None = None) -> dict[str, Any]:
    steps = sp.steps if steps_override is None else steps_override
    return {
        "name": f"{sp.cell_id}_h{n_head}_s{seed}",
        "cell_id": sp.cell_id,
        "role": sp.role,
        "seed": int(seed),
        "use_rope": True,
        "use_const": bool(sp.use_const),
        "const_scale": float(sp.const_scale),
        "const_learnable": bool(sp.const_learnable),
        "direct_k": float(sp.direct_k),
        "switch_step": int(sp.switch_step),
        "use_bos": bool(sp.use_bos),
        "blocked": bool(sp.blocked),
        "cfg": {
            "vocab": 64,
            "seq_len": 64,
            "rep_min": 12,
            "rep_max": 32,
            "layout": "single",
            "d_model": 64,
            "attn_only": False,
            "mlp_ratio": 4,
            "probe_size": 128,
            "n_head": int(n_head),
            "n_layer": 2,
            "p_repeat": 1.0,
            "data_seed": int(seed),
        },
        "train": {
            "steps": int(steps),
            "batch_size": 32,
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 0.1,
            "warmup_steps": 200,
            "lr_schedule": "constant",
        },
    }


def prepend_bos(x):
    import torch
    bos = torch.full((x.shape[0], 1), BOS_TOKEN_ID, dtype=x.dtype, device=x.device)
    return torch.cat([bos, x], dim=1)


def build_s3_model(task, seed: int, use_const: bool, const_scale: float, const_learnable: bool,
                   use_bos: bool, blocked: bool):
    import torch
    from tycho.models.transformer import TinyGPT

    if not use_bos:
        model = task.build_model()
    else:
        torch.manual_seed(int(seed))
        model = TinyGPT(
            vocab=int(task.vocab) + 1,
            d_model=int(task.cfg["d_model"]),
            n_layer=int(task.n_layer),
            n_head=int(task.n_head),
            max_len=int(task.seq_len) + 1,
            attn_only=bool(task.cfg["attn_only"]),
            mlp_ratio=int(task.cfg["mlp_ratio"]),
        )

    p2.patch_model_for_rope(model)

    if use_const:
        g = torch.Generator().manual_seed(7_000_003 + int(seed))
        v = torch.empty(model.d_model).normal_(0.0, 0.02, generator=g)
        if const_scale != 1.0:
            v = v * float(const_scale)
        model.const = torch.nn.Parameter(v, requires_grad=bool(const_learnable))

    # Install clean forward supporting const, blocked, and runtime _active_direct_k (1.0 during eval!)
    model._active_direct_k = 1.0

    def forward(self, idx, return_hidden: bool = False):
        T = idx.shape[-1]
        h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        if hasattr(self, "const"):
            h = h + self.const
        mask = self.causal_mask[:T, :T]
        states = [h]
        h0 = h
        for i, block in enumerate(self.blocks):
            h = block(h, mask)
            states.append(h)
            if i == 0:
                h1 = h
        d = h1 - h0
        if blocked:
            h_out = h - d
        elif self._active_direct_k != 1.0:
            k_eff = float(self._active_direct_k)
            h_out = h + (k_eff - 1.0) * (d - d.detach())
        else:
            h_out = h
        logits = self.head(self.ln_f(h_out))
        return (logits, states) if return_hidden else logits

    if use_const or blocked or True:
        # When use_const=False, blocked=False, _active_direct_k=1.0, exact same arithmetic as TinyGPT.forward!
        if use_const or blocked or use_bos:
            model.forward = types.MethodType(forward, model)
        else:
            # Keep TinyGPT.forward untouched only if not scale_k; callers using scale_k also install forward
            model.forward = types.MethodType(forward, model)
    return model


def measure_stats_s3(model, task, cs, *, use_bos: bool = False, eval_blocked: bool = False) -> dict[str, float]:
    """Compute all 15 W7_STAT_KEYS + 7 RoPE-handle diagnostics + 4 <BOS> attention diagnostics.

    When use_bos=True: prepends <BOS>=64 at pos 0; skips pos 0 in loss, NLL deltas, r1, band/source,
    and content-position handle shares; shifts predictable & source indices by +1.
    """
    import torch

    pr = task._probe
    x_raw, y_raw, rep_t = pr["x"], pr["y"], pr["rep"]
    rep, src = rep_t.numpy(), pr["src"].numpy()
    bi, ti = np.nonzero(rep)

    shift = 1 if use_bos else 0
    x = prepend_bos(x_raw) if use_bos else x_raw
    ti_s = ti + shift
    src_s = src[bi, ti] + shift
    if use_bos:
        rep_s = torch.cat([torch.zeros((rep_t.shape[0], 1), dtype=torch.bool), rep_t], dim=1)
    else:
        rep_s = rep_t

    out: dict[str, float] = {}
    with torch.no_grad():
        T = x.shape[1]
        cmask = model.causal_mask[:T, :T]
        h0 = model.tok(x) + model.pos(torch.arange(T, device=x.device))
        if hasattr(model, "const"):
            h0 = h0 + model.const

        b0, b1 = model.blocks[0], model.blocks[1]
        b0.attn.record = []
        try:
            y0 = b0.attn(b0.ln1(h0), cmask)
            att0 = b0.attn.record[0].numpy()
        finally:
            b0.attn.record = None

        h_mid0 = h0 + y0
        if b0.mlp is not None:
            m0 = b0.mlp(b0.ln2(h_mid0))
            rms_m0 = float(torch.sqrt((m0[rep_s] ** 2).mean()))
            h1 = h_mid0 + m0
        else:
            rms_m0 = 0.0
            h1 = h_mid0
        d = h1 - h0

        b1.attn.record = []
        try:
            a1 = b1.attn(b1.ln1(h1), cmask)
            att1 = b1.attn.record[0].numpy()
        finally:
            b1.attn.record = None

        if b1.mlp is not None:
            mlp1_full = b1.mlp(b1.ln2(h1 + a1))
            mlp1_nod = b1.mlp(b1.ln2(h0 + a1))
            h2 = h1 + a1 + mlp1_full
            num = float(torch.sqrt(((mlp1_full[rep_s] - mlp1_nod[rep_s]) ** 2).mean()))
            den = float(torch.sqrt((mlp1_full[rep_s] ** 2).mean()))
            leak_mlp1_rms = num / max(den, 1e-12)
        else:
            mlp1_full = mlp1_nod = None
            h2 = h1 + a1
            leak_mlp1_rms = 0.0
        d1 = h2 - h1

        for att, tag in ((att0, "l0"), (att1, "l1")):
            band = np.zeros((len(bi), att.shape[1]))
            for dd in range(task.rep_min - 1, task.rep_max):
                ok = ti >= dd
                band[ok] += att[bi[ok], :, ti_s[ok], ti_s[ok] - dd]
            out[f"band_{tag}"] = float(band.mean())
            out[f"source_{tag}"] = float(att[bi, :, ti_s, src_s].mean())
            if use_bos:
                out[f"bos_attn_{tag}"] = float(att[bi, :, ti_s, 0].mean())
                out[f"bos_attn_{tag}_all"] = float(att[:, :, 1:, 0].mean())
            else:
                out[f"bos_attn_{tag}"] = 0.0
                out[f"bos_attn_{tag}_all"] = 0.0

        out["max_src_upper_head"] = float(att1[bi, :, ti_s, src_s].mean(axis=0).max())
        out["l1_self_attn"] = float(att1[bi, :, ti_s, ti_s].mean())

        rms_emb = float(torch.sqrt((h0[rep_s] ** 2).mean()))
        rms_y0 = float(torch.sqrt((y0[rep_s] ** 2).mean()))
        out["rms_emb"] = rms_emb
        out["rms_y0"] = rms_y0
        out["rms_m0"] = rms_m0
        out["r1"] = rms_y0 / rms_emb if rms_emb > 0 else float("nan")

        def _rep_nll(h_state) -> float:
            h_eff = h_state[:, 1:, :] if use_bos else h_state
            logp = model.head(model.ln_f(h_eff)).log_softmax(dim=-1)
            nll = -logp.gather(-1, y_raw[..., None])[..., 0].double()
            return float(nll[rep_t].mean())

        nll_full = _rep_nll(h2)
        nll_nod = _rep_nll(h2 - d)
        h_eval = (h2 - d) if eval_blocked else h2
        nll_eval = nll_nod if eval_blocked else nll_full
        out["loss_rep"] = nll_eval
        out["direct_l0_nll_delta"] = nll_nod - nll_full
        out["l1_write_nll_delta"] = _rep_nll(h_eval - d1) - nll_eval
        out["leak_mlp1_rms"] = leak_mlp1_rms
        out["leak_l1_nll_delta"] = (_rep_nll(h_eval - mlp1_full + mlp1_nod) - nll_eval) if mlp1_full is not None else 0.0

        # RoPE handle diagnostics on content positions (skipping pos 0 when use_bos=True)
        states = (h0, h1)
        for li, block in enumerate(model.blocks):
            attn = block.attn
            x_in = block.ln1(states[li])
            B, TT, C = x_in.shape
            q, k, _ = attn.qkv(x_in).split(C, dim=-1)
            q = q.reshape(B, TT, attn.n_head, attn.d_head).transpose(1, 2)
            k = k.reshape(B, TT, attn.n_head, attn.d_head).transpose(1, 2)
            q = p2.apply_rope(q, *cs[li])
            k = p2.apply_rope(k, *cs[li])
            s = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
            sm = s.mean(0, keepdim=True)
            tot, posv = 0.0, 0.0
            for t in range(32 + shift, T):
                row = s[:, :, t, :t + 1]
                mrow = sm[:, :, t, :t + 1]
                tot += float(((row - row.mean(dim=(0, 2), keepdim=True)) ** 2).mean())
                posv += float(((mrow - mrow.mean(dim=2, keepdim=True)) ** 2).mean())
            out[f"pos_share_l{li}"] = posv / max(tot, 1e-30)

            x_content = x_in[:, shift:, :]
            xm = x_content.mean(dim=(0, 1))
            denom = float((x_content ** 2).sum(-1).mean())
            out[f"const_share_l{li}"] = float((xm ** 2).sum()) / max(denom, 1e-30)
            xp_ = x_content.mean(dim=0)
            out[f"posconst_share_l{li}"] = float((xp_ ** 2).sum(-1).mean()) / max(denom, 1e-30)
        out["const_rms"] = float((model.const.detach() ** 2).mean().sqrt()) if hasattr(model, "const") else 0.0
    return out


def train_s3(job: dict[str, Any], dense: bool = True):
    import torch
    import torch.nn.functional as F
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    use_bos = bool(job["use_bos"])
    blocked = bool(job["blocked"])
    direct_k = float(job["direct_k"])
    switch_step = int(job["switch_step"])

    model = build_s3_model(
        task,
        seed=int(job["seed"]),
        use_const=bool(job["use_const"]),
        const_scale=float(job["const_scale"]),
        const_learnable=bool(job["const_learnable"]),
        use_bos=use_bos,
        blocked=blocked,
    )
    model.train()

    params = [p for _, p in model.named_parameters() if p.requires_grad]
    opt = LeanOptimizer(params, tc)

    steps = tc.steps
    if dense:
        msteps = sorted(
            set(range(0, min(1500, steps) + 1, 25))
            | set(range(1500, steps + 1, 250))
            | set(rc.measure_steps(steps))
            | {0, steps}
        )
    else:
        msteps = sorted({0, steps})
    mset = set(msteps)

    cs = [p2.rope_cos_sin(model.max_len, b.attn.d_head) for b in model.blocks]

    def measure_full() -> dict[str, float]:
        model._active_direct_k = 1.0
        return measure_stats_s3(model, task, cs, use_bos=use_bos, eval_blocked=blocked)

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")

    stats_by_step: dict[int, dict[str, float]] = {}
    if 0 in mset:
        stats_by_step[0] = measure_full()

    for step in range(steps):
        x, y = task.sample_batch(tc.batch_size, gen)
        model._active_direct_k = direct_k if step < switch_step else 1.0
        if use_bos:
            logits_all = model(prepend_bos(x))
            logits_eff = logits_all[:, 1:, :]
            loss = F.cross_entropy(logits_eff.reshape(-1, logits_eff.shape[-1]), y.reshape(-1))
        else:
            loss = task.loss(model(x), y)
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        lr_now = lr_at(step, tc) if use_schedule else tc.lr
        opt.step(grads, lr_now)
        step1 = step + 1
        if step1 in mset:
            stats_by_step[step1] = measure_full()

    model._active_direct_k = 1.0
    return model, task, msteps, stats_by_step


def _run_s3_worker(job: dict[str, Any]) -> tuple[str, float, float, float]:
    out_path = CACHE_DIR / f"{job['name']}.npz"
    if out_path.exists():
        with np.load(out_path, allow_pickle=False) as f:
            return job["name"], float(f["stat_loss_rep"][-1]), float(f["stat_band_l0"][-1]), 0.0

    t0 = time.perf_counter()
    model, _, msteps, stats_by_step = train_s3(job, dense=True)
    wall = time.perf_counter() - t0

    meta = dict(job)
    meta["wall_s"] = round(wall, 3)
    save: dict[str, Any] = {
        "meta_json": np.array(json.dumps(meta)),
        "lc_step": np.array(msteps, dtype=np.int64),
    }
    for k in S3_STAT_KEYS:
        save[f"stat_{k}"] = np.array([stats_by_step[s][k] for s in msteps], dtype=np.float32)
    for k, v in model.state_dict().items():
        save[f"param/{k}"] = v.detach().cpu().numpy()

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save)
    tmp.replace(out_path)
    return job["name"], float(stats_by_step[msteps[-1]]["loss_rep"]), float(stats_by_step[msteps[-1]]["band_l0"]), wall


def _probabilities_s3(model, x, use_bos: bool) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(x), 250):
            xb = x[i:i + 250, :-1]
            if use_bos:
                logits = model(prepend_bos(xb))[:, 1:, :]
            else:
                logits = model(xb)
            out.append(logits.to(torch.float64).softmax(-1).numpy())
    return np.concatenate(out)


def _classify_s3_worker(p_str: str) -> dict[str, Any]:
    import torch
    from tycho.tasks.induction import Induction

    torch.set_num_threads(1)
    npz_path = Path(p_str)
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        state = {k[6:]: torch.as_tensor(f[k]) for k in f.files if k.startswith("param/")}
        steps = f["lc_step"].astype(np.int64)
        stats = {k: f[f"stat_{k}"].astype(np.float64) for k in S3_STAT_KEYS if f"stat_{k}" in f.files}

    cfg = meta["cfg"]
    seed = int(meta["seed"])
    nh = int(cfg["n_head"])
    rep_min, rep_max = int(cfg["rep_min"]), int(cfg["rep_max"])
    use_bos = bool(meta["use_bos"])

    task = Induction(cfg, seed)
    model = build_s3_model(
        task,
        seed=seed,
        use_const=bool(meta["use_const"]),
        const_scale=float(meta["const_scale"]),
        const_learnable=bool(meta["const_learnable"]),
        use_bos=use_bos,
        blocked=bool(meta["blocked"]),
    )
    model.load_state_dict(state)
    model._active_direct_k = 1.0
    model.eval()

    smp = w7._get_sample_pair(rep_min, rep_max)
    probs = _probabilities_s3(model, smp["x"], use_bos=use_bos)
    sc = p2.fp.score(p2.fp.true_token(probs, smp), smp)

    pr = task._probe
    x_pr, rep_pr, src_pr = pr["x"], pr["rep"].numpy(), pr["src"].numpy()
    x_in = prepend_bos(x_pr) if use_bos else x_pr
    maps = [a.numpy() for a in model.attention_maps(x_in)]
    shift = 1 if use_bos else 0
    bi, ti = np.nonzero(rep_pr)
    ti_s = ti + shift
    src_s = src_pr + shift
    lag = ti - src_pr[bi, ti] + 1
    lags = sorted(set(lag.tolist()))

    T_att = maps[0].shape[2]
    ts = np.arange(1 + shift, T_att)
    d1_l0_max = max(float(maps[0][:, h, ts, ts - 1].mean()) for h in range(nh))

    best_head = None
    best_src_att = 0.0
    for lyr in range(1, int(cfg["n_layer"])):
        for h in range(nh):
            a = maps[lyr][:, h]
            src_att = float(a[bi, ti_s, src_s[bi, ti]].mean())
            if src_att > best_src_att:
                best_src_att = src_att

            def profile(sel: np.ndarray) -> np.ndarray:
                prof = np.full(len(an.DELTAS), np.nan)
                for k, dl in enumerate(an.DELTAS):
                    j = src_s[bi[sel], ti[sel]] + dl
                    ok = (j >= shift) & (j <= ti_s[sel])
                    if ok.any():
                        prof[k] = a[bi[sel][ok], ti_s[sel][ok], j[ok]].mean()
                return prof

            by_lag = np.array([profile(lag == L) for L in lags])
            top_by_lag = [an.DELTAS[int(np.nanargmax(row))] for row in by_lag]
            modal, _ = Counter(top_by_lag).most_common(1)[0]
            med_att = float(np.nanmedian(by_lag[:, an.DELTAS.index(modal)]))
            if best_head is None or med_att > best_head["med_att"]:
                best_head = {"layer": lyr, "head": f"l{lyr}h{h}", "delta": int(modal), "med_att": med_att}

    relay_delta = int(best_head["delta"])
    loss_rep = float(sc["loss_rep"])
    decoy = float(sc["deep_decoy_over_clean"])
    source_l1_end = float(stats["source_l1"][-1])

    is_bt = bool(math.isfinite(loss_rep) and math.isfinite(decoy) and loss_rep < p2.LOSS_T_THRESH and decoy >= p2.DECOY_T_THRESH)
    if not math.isfinite(loss_rep) or loss_rep >= 2.0:
        cat = "U"
    elif is_bt:
        cat = "T_beh"
    elif relay_delta != 0:
        cat = "R"
    elif source_l1_end > 0.5:
        cat = "S"
    else:
        cat = "M"

    u_subtype = ("U_solo" if loss_rep <= 3.9 else "U_unst") if cat == "U" else None
    m_subtype = ("M_high_decoy" if (math.isfinite(decoy) and decoy >= 0.85) else "M_low_decoy") if cat == "M" else None

    def at_step(key: str, s: int) -> float:
        idx = np.where(steps == s)[0]
        return float(stats[key][idx[0]]) if len(idx) and key in stats else float("nan")

    b0_arr = stats["band_l0"]
    hit70 = np.where((steps <= 1500) & (b0_arr >= 0.70))[0]
    first_step_b0_ge70 = int(steps[hit70[0]]) if len(hit70) else -1

    return {
        "name": meta["name"],
        "cell_id": meta["cell_id"],
        "role": meta["role"],
        "seed": seed,
        "n_head": nh,
        "loss_rep": loss_rep,
        "deep_decoy_over_clean": decoy,
        "is_bt": is_bt,
        "cat": cat,
        "u_subtype": u_subtype,
        "m_subtype": m_subtype,
        "relay_delta": relay_delta,
        "relay_head": best_head["head"],
        "best_src_att": float(best_src_att),
        "d1_l0_max": float(d1_l0_max),
        "band_l0_end": float(stats["band_l0"][-1]),
        "band_l1_end": float(stats["band_l1"][-1]),
        "source_l1_end": source_l1_end,
        "r1_step600": at_step("r1", 600),
        "band_l0_step200": at_step("band_l0", 200),
        "band_l1_step200": at_step("band_l1", 200),
        "band_l0_step400": at_step("band_l0", 400),
        "band_l1_step400": at_step("band_l1", 400),
        "band_l0_step600": at_step("band_l0", 600),
        "band_l1_step600": at_step("band_l1", 600),
        "l0_band_dom_step600": bool(at_step("band_l0", 600) > at_step("band_l1", 600)),
        "first_step_b0_ge70": first_step_b0_ge70,
        "bos_attn_l0_step200": at_step("bos_attn_l0", 200),
        "bos_attn_l1_step200": at_step("bos_attn_l1", 200),
        "bos_attn_l0_step600": at_step("bos_attn_l0", 600),
        "bos_attn_l1_step600": at_step("bos_attn_l1", 600),
        "bos_attn_l0_end": float(stats["bos_attn_l0"][-1]),
        "bos_attn_l1_end": float(stats["bos_attn_l1"][-1]),
        "posconst_share_l0_step0": at_step("posconst_share_l0", 0),
        "posconst_share_l1_step0": at_step("posconst_share_l1", 0),
        "posconst_share_l1_step200": at_step("posconst_share_l1", 200),
        "direct_l0_nll_step400": at_step("direct_l0_nll_delta", 400),
        "l1_write_nll_step400": at_step("l1_write_nll_delta", 400),
        "direct_l0_nll_step600": at_step("direct_l0_nll_delta", 600),
        "direct_l0_nll_end": float(stats["direct_l0_nll_delta"][-1]),
        "wall_s": float(meta.get("wall_s", 0.0)),
    }


def verify_ic_s3() -> dict[str, Any]:
    """Run all 4 mandatory integrity checks prior to training."""
    import torch
    import torch.nn.functional as F
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator

    # IC-1: use_bos=False reproduces W7-5-rope-1e3 (train_s6 with use_const=False, blocked=False) bit-for-bit over 5 steps
    j_s3 = make_job(S3Cell("ic-nobos", "ic", use_const=False, direct_k=1.0, use_bos=False, blocked=False), 1048, 2, steps_override=5)
    j_s6 = s6.make_job(s6.S6Cell("ic-nobos", "ic", use_const=False, const_scale=1.0, const_learnable=False, blocked=False), 1048, 2, steps_override=5)
    m3, t3, _, _ = train_s3(j_s3, dense=False)
    m6, _, _, _ = s6.train_s6(j_s6, dense=False)
    x_chk = t3._probe["x"][:8]
    with torch.no_grad():
        ic1_logit_diff = float((m3(x_chk) - m6(x_chk)).abs().max())
        ic1_param_diff = max(float((p3 - p6).abs().max()) for p3, p6 in zip(m3.parameters(), m6.parameters()))

    # IC-2 & IC-3: scale_k step-0 logits bit-exact + single-step direct gradient ratio exact == k
    ic_k_checks = {}
    for cid, k_val, c_scale in (("V06-S3-rope-const025x-k4", 4.0, 0.25), ("V06-S3-rope-const1x-k025", 0.25, 1.0)):
        job = make_job(CELL_MAP[cid], 1048, 2, steps_override=1)
        task = make_task("induction", job["cfg"], job["seed"])
        m_base = build_s3_model(task, 1048, True, c_scale, True, False, False)
        m_k = build_s3_model(task, 1048, True, c_scale, True, False, False)
        gen = torch_generator(1048, "data")
        xb, yb = task.sample_batch(32, gen)
        m_base._active_direct_k = 1.0
        m_k._active_direct_k = k_val
        with torch.no_grad():
            step0_diff = float((m_k(xb) - m_base(xb)).abs().max())
        # Verify pure direct-path gradient ratio on blocks.0.attn.qkv.weight (zeroing via-L1 path by detaching h1 into b1)
        T = xb.shape[1]
        cmask = m_k.causal_mask[:T, :T]
        grads_dir = []
        for kk in (1.0, k_val):
            h0 = m_k.tok(xb) + m_k.pos(torch.arange(T)) + m_k.const
            h1 = m_k.blocks[0](h0, cmask)
            d = h1 - h0
            h2 = m_k.blocks[1](h1.detach(), cmask) + (h1 - h1.detach())
            z = h2 + (kk - 1.0) * (d - d.detach())
            loss = task.loss(m_k.head(m_k.ln_f(z)), yb)
            g = torch.autograd.grad(loss, m_k.blocks[0].attn.qkv.weight)[0]
            grads_dir.append(g)
        ratio_err = float((grads_dir[1] - k_val * grads_dir[0]).abs().max() / grads_dir[0].abs().max())
        ic_k_checks[cid] = {"step0_logit_diff": step0_diff, "direct_grad_rel_err": ratio_err}

    # IC-4: <BOS> pos 0 receives zero direct loss gradient
    job_bos = make_job(CELL_MAP["V06-S3-rope-bos"], 1048, 2, steps_override=1)
    task_b = make_task("induction", job_bos["cfg"], job_bos["seed"])
    m_bos = build_s3_model(task_b, 1048, False, 1.0, True, True, False)
    gen_b = torch_generator(1048, "data")
    xb, yb = task_b.sample_batch(32, gen_b)
    logits_all = m_bos(prepend_bos(xb))
    logits_all.retain_grad()
    loss_bos = F.cross_entropy(logits_all[:, 1:, :].reshape(-1, logits_all.shape[-1]), yb.reshape(-1))
    loss_bos.backward()
    pos0_loss_grad = float(logits_all.grad[:, 0, :].abs().max())

    all_pass = (
        ic1_logit_diff == 0.0
        and ic1_param_diff == 0.0
        and all(v["step0_logit_diff"] == 0.0 and v["direct_grad_rel_err"] < 1e-5 for v in ic_k_checks.values())
        and pos0_loss_grad == 0.0
    )
    out = {
        "ic1_nobos_vs_rope_base_logit_diff": ic1_logit_diff,
        "ic1_nobos_vs_rope_base_param_diff": ic1_param_diff,
        "ic2_3_scale_k": ic_k_checks,
        "ic4_bos_pos0_loss_grad": pos0_loss_grad,
        "all_pass": all_pass,
    }
    assert all_pass, f"Step-3 integrity checks failed: {out}"
    return out


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def analyze_and_save(ic_report: dict[str, Any], jobs: int) -> None:
    npz_paths = sorted(str(CACHE_DIR / f"{make_job(c, s, 2 if s < 1060 else 4)['name']}.npz") for c in S3_CELLS for s in SEEDS_ALL)
    missing = [p for p in npz_paths if not Path(p).exists()]
    assert not missing, f"Missing {len(missing)} checkpoints, e.g. {missing[:3]}"

    print(f"Classifying {len(npz_paths)} Step-3 runs...", flush=True)
    if jobs <= 1:
        runs = [_classify_s3_worker(p) for p in npz_paths]
    else:
        with Pool(min(jobs, 24)) as pool:
            runs = pool.map(_classify_s3_worker, npz_paths)

    # Load dense early curves summary
    early_summary: dict[str, Any] = {}
    for c in S3_CELLS:
        arrs: dict[str, list[np.ndarray]] = {}
        steps_ref = None
        for s in SEEDS_ALL:
            nh = 2 if s < 1060 else 4
            p = CACHE_DIR / f"{make_job(c, s, nh)['name']}.npz"
            with np.load(p, allow_pickle=False) as f:
                steps_ref = f["lc_step"].astype(int).tolist()
                for k in S3_STAT_KEYS:
                    if f"stat_{k}" in f.files:
                        arrs.setdefault(k, []).append(f[f"stat_{k}"].astype(np.float64))
        cur: dict[str, Any] = {"steps": steps_ref}
        for k, mats in arrs.items():
            mat = np.stack(mats, axis=0)
            cur[k] = {
                "median": [round(float(x), 5) for x in np.median(mat, axis=0)],
                "q25": [round(float(x), 5) for x in np.quantile(mat, 0.25, axis=0)],
                "q75": [round(float(x), 5) for x in np.quantile(mat, 0.75, axis=0)],
            }
        early_summary[c.cell_id] = cur
    OUT_EARLY.write_text(json.dumps(early_summary, indent=2) + "\n")

    # Summarize per cell + dual-column scoring against frozen directional & Model B/A predictions
    frozen_model = json.load(open(FROZEN_MODEL_JSON))
    model_by_cid = {p["cell_id"]: p for p in frozen_model["step3_new_cell_predictions"]}

    cells_summary: dict[str, Any] = {}
    by_cell_runs: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_cell_runs.setdefault(r["cell_id"], []).append(r)

    for c in S3_CELLS:
        cid = c.cell_id
        cr = sorted(by_cell_runs[cid], key=lambda x: x["seed"])
        cats = Counter(r["cat"] for r in cr)
        u_sub = Counter(r["u_subtype"] for r in cr if r["u_subtype"])
        m_sub = Counter(r["m_subtype"] for r in cr if r["m_subtype"])
        r_deltas = Counter(r["relay_delta"] for r in cr if r["cat"] == "R")

        bt_all = sum(r["is_bt"] for r in cr)
        bt_h2 = sum(r["is_bt"] for r in cr if r["n_head"] == 2)
        bt_h4 = sum(r["is_bt"] for r in cr if r["n_head"] == 4)
        l0dom600 = sum(r["l0_band_dom_step600"] for r in cr)

        # Native Stage-1 indicator
        l1_first = cats["T_beh"] + cats["S"] + m_sub.get("M_high_decoy", 0)
        l0_first = cats["R"] + u_sub.get("U_solo", 0) + m_sub.get("M_low_decoy", 0)
        n_native = l1_first + l0_first

        # Median curve hit70_step
        st = early_summary[cid]["steps"]
        b0_med = early_summary[cid]["band_l0"]["median"]
        hit70_med = next((int(s) for s, v in zip(st, b0_med) if s <= 1500 and v >= 0.70), -1)

        mp = model_by_cid[cid]
        mb, ma = mp["formulation_B"], mp["formulation_A"]

        cells_summary[cid] = {
            "n": len(cr),
            "bt": bt_all,
            "bt_h2": bt_h2,
            "bt_h4": bt_h4,
            "n_native": n_native,
            "obs_l1_first": l1_first,
            "obs_l0_first": l0_first,
            "counts": dict(cats),
            "u_subtypes": dict(u_sub),
            "m_subtypes": dict(m_sub),
            "relay_deltas": {str(k): v for k, v in sorted(r_deltas.items())},
            "l0_band_dom_step600": l0dom600,
            "med_curve_hit70_step": hit70_med,
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_band_l0_step200": float(np.median([r["band_l0_step200"] for r in cr])),
            "med_band_l0_step600": float(np.median([r["band_l0_step600"] for r in cr])),
            "med_band_l1_step600": float(np.median([r["band_l1_step600"] for r in cr])),
            "med_bos_attn_l0_step600": float(np.median([r["bos_attn_l0_step600"] for r in cr])),
            "med_bos_attn_l1_step600": float(np.median([r["bos_attn_l1_step600"] for r in cr])),
            "med_bos_attn_l0_end": float(np.median([r["bos_attn_l0_end"] for r in cr])),
            "med_bos_attn_l1_end": float(np.median([r["bos_attn_l1_end"] for r in cr])),
            "med_direct_l0_nll_step400": float(np.median([r["direct_l0_nll_step400"] for r in cr])),
            "frozen_model_scoring": {
                "B_p_hat": mb["p_hat"],
                "B_expected_bt": mb["expected_bt_of_24"],
                "B_pi90": mb["pi90_of_24"],
                "B_in_pi90_bt": bool(mb["pi90_of_24"][0] <= bt_all <= mb["pi90_of_24"][1]),
                "B_pred_hit70": mb["pred_hit70_step"],
                "A_p_hat": ma["p_hat"],
                "A_expected_bt": ma["expected_bt_of_24"],
                "A_pi90": ma["pi90_of_24"],
                "A_in_pi90_bt": bool(ma["pi90_of_24"][0] <= bt_all <= ma["pi90_of_24"][1]),
                "A_pred_hit70": ma["pred_hit70_step"],
            },
        }

    # Paired contrasts against existing committed baselines (W7-5-rope-1e3, S4-rope-blocked, S6-const-1x, S6-const-025x)
    ref_runs: dict[str, list[dict[str, Any]]] = {}
    for fn in (W7_RESULTS_JSON, S4_RESULTS_JSON, S6_RESULTS_JSON):
        d = json.load(open(fn))
        for r in d["runs"]:
            ref_runs.setdefault(r["cell_id"], []).append(r)

    def _bt_map(cid: str) -> dict[tuple[int, int], bool]:
        src = by_cell_runs.get(cid, ref_runs.get(cid, []))
        return {(int(r["seed"]), int(r["n_head"])): bool(r["is_bt"]) for r in src}

    def _dom_map(cid: str) -> dict[tuple[int, int], bool]:
        src = by_cell_runs.get(cid, ref_runs.get(cid, []))
        return {(int(r["seed"]), int(r["n_head"])): bool(r["l0_band_dom_step600"]) for r in src}

    contrast_specs = [
        ("const025x_k4_vs_const025x_BT", "W7S-S6-rope-const-025x", "V06-S3-rope-const025x-k4", "bt"),
        ("const025x_k4_vs_const025x_L0dom600", "W7S-S6-rope-const-025x", "V06-S3-rope-const025x-k4", "dom"),
        ("const1x_k025_vs_const1x_BT", "W7S-S6-rope-const-1x", "V06-S3-rope-const1x-k025", "bt"),
        ("const1x_k025_vs_const1x_L0dom600", "W7S-S6-rope-const-1x", "V06-S3-rope-const1x-k025", "dom"),
        ("bos_vs_rope_base_BT", "W7-5-rope-1e3", "V06-S3-rope-bos", "bt"),
        ("bos_vs_rope_base_L0dom600", "W7-5-rope-1e3", "V06-S3-rope-bos", "dom"),
        ("bos_blocked_vs_bos_BT", "V06-S3-rope-bos", "V06-S3-rope-bos-blocked", "bt"),
        ("bos_blocked_vs_rope_blocked_BT", "W7S-S4-rope-1e3-blocked", "V06-S3-rope-bos-blocked", "bt"),
    ]
    contrasts = {}
    raw_ps = []
    keys_order = []
    for name, a_cid, b_cid, kind in contrast_specs:
        fn_map = _bt_map if kind == "bt" else _dom_map
        res = s6.mcnemar_exact(fn_map(a_cid), fn_map(b_cid))
        res["a_cell"] = a_cid
        res["b_cell"] = b_cid
        contrasts[name] = res
        raw_ps.append(res["p_exact"])
        keys_order.append(name)
    for k, hp in zip(keys_order, holm_adjust(raw_ps)):
        contrasts[k]["p_holm"] = hp

    payload = {
        "meta": {
            "script": "scripts/analysis_v2/v06_step3_rope_suite.py",
            "spec": "docs/results/v06_race_model_and_rho_spec.md",
            "n_cells": len(S3_CELLS),
            "n_runs": len(runs),
        },
        "integrity_checks": ic_report,
        "cells": cells_summary,
        "contrasts": contrasts,
        "runs": runs,
    }
    OUT_RESULTS.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== STEP-3 BLIND ROPE SUITE SUMMARY ===")
    for cid, v in cells_summary.items():
        fm = v["frozen_model_scoring"]
        print(
            f"  {cid:26s}: B_T={v['bt']:2d}/24 (2h={v['bt_h2']}, 4h={v['bt_h4']}) | L0dom@600={v['l0_band_dom_step600']:2d}/24 | "
            f"hit70={v['med_curve_hit70_step']:4d} | cats={v['counts']} | "
            f"ModelB={fm['B_expected_bt']:4.1f} {fm['B_pi90']} ({'HIT' if fm['B_in_pi90_bt'] else 'MISS'}) | "
            f"ModelA={fm['A_expected_bt']:4.1f} {fm['A_pi90']} ({'HIT' if fm['A_in_pi90_bt'] else 'MISS'})",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=40)
    args = ap.parse_args()

    ic = verify_ic_s3()
    print("Integrity checks PASSED:", json.dumps(ic), flush=True)
    if args.ic_only:
        return 0

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not args.analyze_only:
        jobs_list = [make_job(c, s, 2 if s < 1060 else 4) for c in S3_CELLS for s in SEEDS_ALL]
        print(f"Running {len(jobs_list)} Step-3 jobs (4 cells x 24 seeds, 12k steps) with jobs={args.jobs}...", flush=True)
        t0 = time.perf_counter()
        if args.jobs <= 1:
            done = [_run_s3_worker(j) for j in jobs_list]
        else:
            with Pool(args.jobs) as pool:
                done = pool.map(_run_s3_worker, jobs_list)
        print(f"Completed {len(done)} runs in {time.perf_counter() - t0:.1f}s.", flush=True)

    analyze_and_save(ic, jobs=args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
