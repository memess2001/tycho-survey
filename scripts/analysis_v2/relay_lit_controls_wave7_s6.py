"""Wave 7 Supplement S6: RoPE Constant-Vector Handle (Formal 24-Seed 12k Suite).

Pre-registered spec: docs/results/relay_lit_controls_wave7_s6_spec.md
Cache (isolated): work/relay_lit_controls_wave7_s6/

Cells (5 x 24 confirmation seeds 1048-1071 = 120 runs, 12,000 steps):
  Primary (matching advisor predictions 52320fa & relay_rope_handle.py --variant rope_const):
    1. W7S-S6-rope-const-1x         : learned const vector (std=0.02), standard direct path
    2. W7S-S6-rope-const-025x       : learned const vector (std=0.005, 1/4 scale), standard direct path
  Mechanistic controls:
    3. W7S-S6-rope-const-1x-blocked : learned const vector (std=0.02) + Layer-0 direct path blocked
    4. W7S-S6-rope-const-frozen-1x  : frozen const vector (std=0.02, requires_grad=False)
    5. W7S-S6-rope-const-frozen-025x: frozen const vector (std=0.005, requires_grad=False)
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


w7 = _load("relay_lit_controls_wave7")
p2 = w7.p2
an = w7.an
rc = w7.rc

CACHE_DIR = REPO / "work" / "relay_lit_controls_wave7_s6"
OUT_RESULTS = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_s6_results.json"
OUT_R1_TABLE = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_s6_r1_600_table.json"
OUT_EARLY = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_s6_early_curves_summary.json"

W7_RESULTS_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_results.json"
S4_RESULTS_JSON = REPO / "docs" / "results" / "v2_analysis" / "relay_lit_controls_wave7_supp_results.json"

SEEDS_H2 = list(range(1048, 1060))
SEEDS_H4 = list(range(1060, 1072))
SEEDS_ALL = SEEDS_H2 + SEEDS_H4

S6_EXTRA_KEYS = (
    "pos_share_l0", "pos_share_l1",
    "const_share_l0", "const_share_l1",
    "posconst_share_l0", "posconst_share_l1",
    "const_rms",
)
S6_STAT_KEYS = tuple(w7.W7_STAT_KEYS) + S6_EXTRA_KEYS


@dataclass(frozen=True)
class S6Cell:
    cell_id: str
    role: str
    use_const: bool = True
    const_scale: float = 1.0
    const_learnable: bool = True
    blocked: bool = False
    steps: int = 12_000
    note: str = ""


S6_CELLS: list[S6Cell] = [
    S6Cell("W7S-S6-rope-const-1x", "primary", use_const=True, const_scale=1.0, const_learnable=True, blocked=False,
           note="W7-5-rope-1e3 + learned position-free const vector (std=0.02, matches relay_rope_handle.py)"),
    S6Cell("W7S-S6-rope-const-025x", "primary", use_const=True, const_scale=0.25, const_learnable=True, blocked=False,
           note="W7-5-rope-1e3 + learned position-free const vector (std=0.005, 1/4 initial scale)"),
    S6Cell("W7S-S6-rope-const-1x-blocked", "control", use_const=True, const_scale=1.0, const_learnable=True, blocked=True,
           note="W7S-S6-rope-const-1x + Layer-0 direct path blocked (causal closure)"),
    S6Cell("W7S-S6-rope-const-frozen-1x", "control", use_const=True, const_scale=1.0, const_learnable=False, blocked=False,
           note="W7-5-rope-1e3 + frozen const vector (std=0.02, requires_grad=False)"),
    S6Cell("W7S-S6-rope-const-frozen-025x", "control", use_const=True, const_scale=0.25, const_learnable=False, blocked=False,
           note="W7-5-rope-1e3 + frozen const vector (std=0.005, requires_grad=False, pure initial dose)"),
]
CELL_MAP = {c.cell_id: c for c in S6_CELLS}


def make_job(sp: S6Cell, seed: int, n_head: int, steps_override: int | None = None) -> dict[str, Any]:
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


def install_s6_model(model, seed: int, use_const: bool, const_scale: float, const_learnable: bool, blocked: bool) -> None:
    """Apply RoPE, optional position-free constant vector, and optional direct-path blocking.

    Exact parity with scripts/analysis_v2/relay_rope_handle.py (--variant rope_const) when
    use_const=True, const_scale=1.0, const_learnable=True, blocked=False.
    """
    import torch

    p2.patch_model_for_rope(model)
    if use_const:
        g = torch.Generator().manual_seed(7_000_003 + int(seed))
        v = torch.empty(model.d_model).normal_(0.0, 0.02, generator=g)
        if const_scale != 1.0:
            v = v * float(const_scale)
        model.const = torch.nn.Parameter(v, requires_grad=bool(const_learnable))

    if use_const or blocked:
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
            h_out = (h - (h1 - h0)) if blocked else h
            logits = self.head(self.ln_f(h_out))
            return (logits, states) if return_hidden else logits

        model.forward = types.MethodType(forward, model)


def measure_stats_s6(model, task, cs, *, eval_blocked: bool = False) -> dict[str, float]:
    """Compute all 15 W7_STAT_KEYS + 7 RoPE-handle diagnostics using the true h0 (including model.const)."""
    import torch

    pr = task._probe
    x, y, rep_t = pr["x"], pr["y"], pr["rep"]
    rep, src = rep_t.numpy(), pr["src"].numpy()
    bi, ti = np.nonzero(rep)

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
            rms_m0 = float(torch.sqrt((m0[rep_t] ** 2).mean()))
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
            num = float(torch.sqrt(((mlp1_full[rep_t] - mlp1_nod[rep_t]) ** 2).mean()))
            den = float(torch.sqrt((mlp1_full[rep_t] ** 2).mean()))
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
                band[ok] += att[bi[ok], :, ti[ok], ti[ok] - dd]
            out[f"band_{tag}"] = float(band.mean())
            out[f"source_{tag}"] = float(att[bi, :, ti, src[bi, ti]].mean())

        out["max_src_upper_head"] = float(att1[bi, :, ti, src[bi, ti]].mean(axis=0).max())
        out["l1_self_attn"] = float(att1[bi, :, ti, ti].mean())

        rms_emb = float(torch.sqrt((h0[rep_t] ** 2).mean()))
        rms_y0 = float(torch.sqrt((y0[rep_t] ** 2).mean()))
        out["rms_emb"] = rms_emb
        out["rms_y0"] = rms_y0
        out["rms_m0"] = rms_m0
        out["r1"] = rms_y0 / rms_emb if rms_emb > 0 else float("nan")

        def _rep_nll(h_state) -> float:
            logp = model.head(model.ln_f(h_state)).log_softmax(dim=-1)
            nll = -logp.gather(-1, y[..., None])[..., 0].double()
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

        # RoPE handle diagnostics matching scripts/analysis_v2/relay_rope_handle.py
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
            for t in range(32, T):
                row = s[:, :, t, :t + 1]
                mrow = sm[:, :, t, :t + 1]
                tot += float(((row - row.mean(dim=(0, 2), keepdim=True)) ** 2).mean())
                posv += float(((mrow - mrow.mean(dim=2, keepdim=True)) ** 2).mean())
            out[f"pos_share_l{li}"] = posv / max(tot, 1e-30)
            xm = x_in.mean(dim=(0, 1))
            denom = float((x_in ** 2).sum(-1).mean())
            out[f"const_share_l{li}"] = float((xm ** 2).sum()) / max(denom, 1e-30)
            xp_ = x_in.mean(dim=0)
            out[f"posconst_share_l{li}"] = float((xp_ ** 2).sum(-1).mean()) / max(denom, 1e-30)
        out["const_rms"] = float((model.const.detach() ** 2).mean().sqrt()) if hasattr(model, "const") else 0.0
    return out


def train_s6(job: dict[str, Any], dense: bool = True):
    import torch
    from tycho.tasks import make_task
    from tycho.tasks.base import torch_generator
    from tycho.train.runner import LeanOptimizer
    from tycho.train.schedule import lr_at
    from tycho.train.spec import TrainConfig

    torch.set_num_threads(1)
    tc = TrainConfig.from_dict(job["train"])
    task = make_task("induction", job["cfg"], job["seed"])
    model = task.build_model()
    install_s6_model(
        model,
        seed=int(job["seed"]),
        use_const=bool(job["use_const"]),
        const_scale=float(job["const_scale"]),
        const_learnable=bool(job["const_learnable"]),
        blocked=bool(job["blocked"]),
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
        return measure_stats_s6(model, task, cs, eval_blocked=bool(job["blocked"]))

    gen = torch_generator(job["seed"], "data")
    use_schedule = (tc.warmup_steps > 0) or (tc.lr_schedule != "constant")

    stats_by_step: dict[int, dict[str, float]] = {}
    if 0 in mset:
        stats_by_step[0] = measure_full()

    for step in range(steps):
        x, y = task.sample_batch(tc.batch_size, gen)
        loss = task.loss(model(x), y)
        grads = list(torch.autograd.grad(loss, params, allow_unused=True, materialize_grads=True))
        lr_now = lr_at(step, tc) if use_schedule else tc.lr
        opt.step(grads, lr_now)
        step1 = step + 1
        if step1 in mset:
            stats_by_step[step1] = measure_full()

    return model, task, msteps, stats_by_step


def _run_s6_worker(job: dict[str, Any]) -> tuple[str, float, float, float]:
    out_path = CACHE_DIR / f"{job['name']}.npz"
    if out_path.exists():
        with np.load(out_path, allow_pickle=False) as f:
            return job["name"], float(f["stat_loss_rep"][-1]), float(f["stat_band_l0"][-1]), 0.0

    t0 = time.perf_counter()
    model, _, msteps, stats_by_step = train_s6(job, dense=True)
    wall = time.perf_counter() - t0

    meta = dict(job)
    meta["wall_s"] = round(wall, 3)
    save: dict[str, Any] = {
        "meta_json": np.array(json.dumps(meta)),
        "lc_step": np.array(msteps, dtype=np.int64),
    }
    for k in S6_STAT_KEYS:
        save[f"stat_{k}"] = np.array([stats_by_step[s][k] for s in msteps], dtype=np.float32)
    for k, v in model.state_dict().items():
        save[f"param/{k}"] = v.detach().cpu().numpy()

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **save)
    tmp.replace(out_path)
    return job["name"], float(stats_by_step[msteps[-1]]["loss_rep"]), float(stats_by_step[msteps[-1]]["band_l0"]), wall


def _classify_s6_worker(p_str: str) -> dict[str, Any]:
    import torch
    from tycho.tasks.induction import Induction

    torch.set_num_threads(1)
    npz_path = Path(p_str)
    with np.load(npz_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        state = {k[6:]: torch.as_tensor(f[k]) for k in f.files if k.startswith("param/")}
        steps = f["lc_step"].astype(np.int64)
        stats = {k: f[f"stat_{k}"].astype(np.float64) for k in S6_STAT_KEYS if f"stat_{k}" in f.files}

    cfg = meta["cfg"]
    seed = int(meta["seed"])
    nh = int(cfg["n_head"])
    rep_min, rep_max = int(cfg["rep_min"]), int(cfg["rep_max"])

    task = Induction(cfg, seed)
    model = task.build_model()
    install_s6_model(
        model,
        seed=seed,
        use_const=bool(meta["use_const"]),
        const_scale=float(meta["const_scale"]),
        const_learnable=bool(meta["const_learnable"]),
        blocked=bool(meta["blocked"]),
    )
    model.load_state_dict(state)
    model.eval()

    smp = w7._get_sample_pair(rep_min, rep_max)
    probs = p2.fp.probabilities(model, smp["x"])
    sc = p2.fp.score(p2.fp.true_token(probs, smp), smp)

    pr = task._probe
    x_pr, rep_pr, src_pr = pr["x"], pr["rep"].numpy(), pr["src"].numpy()
    maps = [a.numpy() for a in model.attention_maps(x_pr)]
    bi, ti = np.nonzero(rep_pr)
    lag = ti - src_pr[bi, ti] + 1
    lags = sorted(set(lag.tolist()))

    # Max Layer-0 prev-token (d=1) attention across heads
    T_att = maps[0].shape[2]
    ts = np.arange(1, T_att)
    d1_l0_max = max(float(maps[0][:, h, ts, ts - 1].mean()) for h in range(nh))

    best_head = None
    best_src_att = 0.0
    for lyr in range(1, int(cfg["n_layer"])):
        for h in range(nh):
            a = maps[lyr][:, h]
            src_att = float(a[bi, ti, src_pr[bi, ti]].mean())
            if src_att > best_src_att:
                best_src_att = src_att

            def profile(sel: np.ndarray) -> np.ndarray:
                prof = np.full(len(an.DELTAS), np.nan)
                for k, dl in enumerate(an.DELTAS):
                    j = src_pr[bi[sel], ti[sel]] + dl
                    ok = (j >= 0) & (j <= ti[sel])
                    if ok.any():
                        prof[k] = a[bi[sel][ok], ti[sel][ok], j[ok]].mean()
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

    u_subtype = None
    if cat == "U":
        u_subtype = "U_solo" if loss_rep <= 3.9 else "U_unst"
    m_subtype = None
    if cat == "M":
        m_subtype = "M_high_decoy" if (math.isfinite(decoy) and decoy >= 0.85) else "M_low_decoy"

    def at_step(key: str, s: int) -> float:
        idx = np.where(steps == s)[0]
        return float(stats[key][idx[0]]) if len(idx) and key in stats else float("nan")

    # First step where band_l0 >= 0.70
    b0_arr = stats["band_l0"]
    hit70 = np.where(b0_arr >= 0.70)[0]
    first_step_b0_ge70 = int(steps[hit70[0]]) if len(hit70) else -1

    rec = {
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
        "r1_step300": at_step("r1", 300),
        "r1_step600": at_step("r1", 600),
        "r1_step1000": at_step("r1", 1000),
        "band_l0_step200": at_step("band_l0", 200),
        "band_l1_step200": at_step("band_l1", 200),
        "band_l0_step300": at_step("band_l0", 300),
        "band_l1_step300": at_step("band_l1", 300),
        "band_l0_step400": at_step("band_l0", 400),
        "band_l1_step400": at_step("band_l1", 400),
        "band_l0_step600": at_step("band_l0", 600),
        "band_l1_step600": at_step("band_l1", 600),
        "l0_band_dom_step600": bool(at_step("band_l0", 600) > at_step("band_l1", 600)),
        "first_step_b0_ge70": first_step_b0_ge70,
        "pos_share_l0_step200": at_step("pos_share_l0", 200),
        "pos_share_l0_step400": at_step("pos_share_l0", 400),
        "const_share_l0_step0": at_step("const_share_l0", 0),
        "const_share_l0_step200": at_step("const_share_l0", 200),
        "const_rms_step0": at_step("const_rms", 0),
        "const_rms_step200": at_step("const_rms", 200),
        "const_rms_step600": at_step("const_rms", 600),
        "direct_l0_nll_step400": at_step("direct_l0_nll_delta", 400),
        "l1_write_nll_step400": at_step("l1_write_nll_delta", 400),
        "direct_l0_nll_step600": at_step("direct_l0_nll_delta", 600),
        "l1_write_nll_step600": at_step("l1_write_nll_delta", 600),
        "direct_l0_nll_end": float(stats["direct_l0_nll_delta"][-1]),
        "l1_write_nll_end": float(stats["l1_write_nll_delta"][-1]),
        "wall_s": float(meta.get("wall_s", 0.0)),
    }
    return rec


def mcnemar_exact(a_map: dict[tuple[int, int], bool], b_map: dict[tuple[int, int], bool]) -> dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    n01 = sum((not a_map[k]) and b_map[k] for k in keys)
    n10 = sum(a_map[k] and (not b_map[k]) for k in keys)
    n = n01 + n10
    p = float(binomtest(min(n01, n10), n, 0.5).pvalue) if n > 0 else 1.0
    a_cnt = sum(a_map[k] for k in keys)
    b_cnt = sum(b_map[k] for k in keys)
    return {"n": len(keys), "a": a_cnt, "b": b_cnt, "delta": b_cnt - a_cnt, "n01": n01, "n10": n10, "p_exact": p}


def verify_ic_s6() -> dict[str, Any]:
    import torch

    def max_w_diff(m1, m2) -> float:
        s1, s2 = m1.state_dict(), m2.state_dict()
        assert set(s1) == set(s2), f"Key mismatch: {set(s1) ^ set(s2)}"
        return max(float((s1[k] - s2[k]).abs().max()) for k in s1)

    # IC-S6.1: no-const matches W7-5-rope-1e3 to 0.0 at step 20 (seed 300)
    sp_no = S6Cell("IC-no-const", "ic", use_const=False, const_scale=0.0, const_learnable=False, blocked=False)
    m_s6_no, _, _, _ = train_s6(make_job(sp_no, 300, 2, steps_override=20), dense=False)
    m_w7_rp, _, _, _ = w7.train_w7(w7.make_job(w7.CELL_MAP["W7-5-rope-1e3"], 300, 2, steps_override=20), dense=False)
    d_no = max_w_diff(m_s6_no, m_w7_rp)
    assert d_no == 0.0, f"IC-S6.1 failed: {d_no}"

    # IC-S6.2: const-1x has 1D position-free const, matches exact step-0/25 invariants
    m_c1, t_c1, _, st_c1 = train_s6(make_job(CELL_MAP["W7S-S6-rope-const-1x"], 1048, 2, steps_override=25), dense=True)
    assert tuple(m_c1.const.shape) == (64,) and m_c1.const.requires_grad
    assert st_c1[0]["const_share_l0"] > 0.35, f"Expected ~0.50 const_share_l0 at step 0, got {st_c1[0]['const_share_l0']}"

    # IC-S6.3: frozen-025x keeps const bit-exact unchanged and RMS == 0.25 * frozen-1x; blocked differs at step 0
    m_f1, _, _, st_f1 = train_s6(make_job(CELL_MAP["W7S-S6-rope-const-frozen-1x"], 300, 2, steps_override=20), dense=False)
    m_f25, _, _, st_f25 = train_s6(make_job(CELL_MAP["W7S-S6-rope-const-frozen-025x"], 300, 2, steps_override=20), dense=False)
    assert not m_f1.const.requires_grad and not m_f25.const.requires_grad
    d_f25_unchanged = float(abs(st_f25[20]["const_rms"] - st_f25[0]["const_rms"]))
    ratio_f = st_f25[0]["const_rms"] / st_f1[0]["const_rms"]
    assert d_f25_unchanged == 0.0, f"IC-S6.3 frozen changed: {d_f25_unchanged}"
    assert abs(ratio_f - 0.25) < 1e-6, f"IC-S6.3 ratio != 0.25: {ratio_f}"

    m_blk, _, _, st_blk = train_s6(make_job(CELL_MAP["W7S-S6-rope-const-1x-blocked"], 300, 2, steps_override=20), dense=False)
    assert m_blk.const.requires_grad and math.isfinite(st_blk[20]["loss_rep"])

    return {
        "IC_S6_1_no_const_vs_W7_rope_at20": d_no,
        "IC_S6_2_s1048_step0_const_share_l0": round(st_c1[0]["const_share_l0"], 4),
        "IC_S6_2_s1048_step25_band_l0": round(st_c1[25]["band_l0"], 4),
        "IC_S6_2_s1048_step25_loss_rep": round(st_c1[25]["loss_rep"], 4),
        "IC_S6_3_frozen025_rms_drift": d_f25_unchanged,
        "IC_S6_3_frozen_rms_ratio": round(ratio_f, 6),
        "IC_S6_3_blocked_step20_loss": round(st_blk[20]["loss_rep"], 4),
    }


def _thresh12_range(runs: list[dict[str, Any]]) -> list[int]:
    lo = sum(1 for r in runs if math.isfinite(r["loss_rep"]) and math.isfinite(r["deep_decoy_over_clean"])
             and r["loss_rep"] < 0.25 and r["deep_decoy_over_clean"] >= 0.90)
    hi = sum(1 for r in runs if math.isfinite(r["loss_rep"]) and math.isfinite(r["deep_decoy_over_clean"])
             and r["loss_rep"] < 0.50 and r["deep_decoy_over_clean"] >= 0.80)
    return [lo, hi]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=84)
    ap.add_argument("--ic-only", action="store_true")
    a = ap.parse_args()

    ic = verify_ic_s6()
    print("IC-S6.1..3 PASSED:", json.dumps(ic, indent=2), flush=True)
    if a.ic_only:
        return 0

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, Any]] = []
    for sp in S6_CELLS:
        for s in SEEDS_H2:
            jobs.append(make_job(sp, s, 2))
        for s in SEEDS_H4:
            jobs.append(make_job(sp, s, 4))

    print(f"Launching {len(jobs)} S6 RoPE-handle 12k runs on {a.jobs} workers -> {CACHE_DIR}", flush=True)
    t0 = time.perf_counter()
    with Pool(a.jobs) as pool:
        for idx, (nm, loss_end, b0_end, wall) in enumerate(pool.imap_unordered(_run_s6_worker, jobs), 1):
            if idx % 12 == 0 or idx == len(jobs):
                print(f"  [{idx:3d}/{len(jobs)}] ({time.perf_counter()-t0:6.1f}s) done {nm} ({wall:.1f}s, loss={loss_end:.3f}, b0={b0_end:.3f})", flush=True)

    paths = [str(CACHE_DIR / f"{j['name']}.npz") for j in jobs]
    with Pool(min(a.jobs, 32)) as pool:
        records = list(pool.map(_classify_s6_worker, paths))

    by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cell.setdefault(r["cell_id"], []).append(r)

    cells_summary: dict[str, Any] = {}
    r1_table: list[dict[str, Any]] = []
    early_summary: dict[str, Any] = {}

    for sp in S6_CELLS:
        cr = sorted(by_cell[sp.cell_id], key=lambda r: (r["n_head"], r["seed"]))
        cats = Counter(r["cat"] for r in cr)
        u_solo = sum(1 for r in cr if r["u_subtype"] == "U_solo")
        u_unst = sum(1 for r in cr if r["u_subtype"] == "U_unst")
        m_hi = sum(1 for r in cr if r["m_subtype"] == "M_high_decoy")
        m_lo = sum(1 for r in cr if r["m_subtype"] == "M_low_decoy")

        # Load dense curves from npz for median summary
        first_npz = CACHE_DIR / f"{cr[0]['name']}.npz"
        with np.load(first_npz, allow_pickle=False) as f:
            steps = f["lc_step"].astype(int).tolist()
        curve_mats: dict[str, list[np.ndarray]] = {k: [] for k in S6_STAT_KEYS}
        for r in cr:
            with np.load(CACHE_DIR / f"{r['name']}.npz", allow_pickle=False) as f:
                for k in S6_STAT_KEYS:
                    curve_mats[k].append(f[f"stat_{k}"].astype(np.float64))
        ec_entry: dict[str, Any] = {"steps": steps}
        for k in S6_STAT_KEYS:
            mat = np.vstack(curve_mats[k])
            ec_entry[k] = {
                "median": [round(float(x), 5) for x in np.nanmedian(mat, axis=0)],
                "q25": [round(float(x), 5) for x in np.nanpercentile(mat, 25, axis=0)],
                "q75": [round(float(x), 5) for x in np.nanpercentile(mat, 75, axis=0)],
            }
        early_summary[sp.cell_id] = ec_entry

        # First step where median band_l0 >= 0.70
        med_b0 = ec_entry["band_l0"]["median"]
        med_hit70 = [steps[i] for i, v in enumerate(med_b0) if v >= 0.70]
        first_med_b0_ge70 = med_hit70[0] if med_hit70 else -1

        cells_summary[sp.cell_id] = {
            "role": sp.role,
            "n": len(cr),
            "bt_all": sum(1 for r in cr if r["is_bt"]),
            "bt_h2": sum(1 for r in cr if r["is_bt"] and r["n_head"] == 2),
            "bt_h4": sum(1 for r in cr if r["is_bt"] and r["n_head"] == 4),
            "cats": {k: int(cats.get(k, 0)) for k in ("T_beh", "R", "M", "U", "S")},
            "u_solo": u_solo,
            "u_unst": u_unst,
            "m_high_decoy": m_hi,
            "m_low_decoy": m_lo,
            "loss_lt_2": sum(1 for r in cr if r["loss_rep"] < 2.0),
            "loss_ge_2": sum(1 for r in cr if r["loss_rep"] >= 2.0),
            "band_l0_end_ge06": sum(1 for r in cr if r["band_l0_end"] >= 0.60),
            "l0_band_dom_step600": sum(1 for r in cr if r["l0_band_dom_step600"]),
            "first_med_b0_ge70_step": first_med_b0_ge70,
            "med_loss_rep": float(np.median([r["loss_rep"] for r in cr])),
            "med_decoy_ratio": float(np.median([r["deep_decoy_over_clean"] for r in cr])),
            "med_band_l0_step200": float(np.median([r["band_l0_step200"] for r in cr])),
            "med_band_l0_step400": float(np.median([r["band_l0_step400"] for r in cr])),
            "med_band_l0_step600": float(np.median([r["band_l0_step600"] for r in cr])),
            "med_band_l1_step600": float(np.median([r["band_l1_step600"] for r in cr])),
            "med_pos_share_l0_step200": float(np.median([r["pos_share_l0_step200"] for r in cr])),
            "med_pos_share_l0_step400": float(np.median([r["pos_share_l0_step400"] for r in cr])),
            "med_const_share_l0_step0": float(np.median([r["const_share_l0_step0"] for r in cr])),
            "med_const_rms_step0": float(np.median([r["const_rms_step0"] for r in cr])),
            "med_const_rms_step200": float(np.median([r["const_rms_step200"] for r in cr])),
            "med_const_rms_step600": float(np.median([r["const_rms_step600"] for r in cr])),
            "med_direct_l0_nll_step600": float(np.median([r["direct_l0_nll_step600"] for r in cr])),
            "med_l1_write_nll_step600": float(np.median([r["l1_write_nll_step600"] for r in cr])),
            "thresh12_range": _thresh12_range(cr),
            "note": sp.note,
        }
        for r in cr:
            r1_table.append({
                "cell_id": r["cell_id"], "n_head": r["n_head"], "seed": r["seed"],
                "r1_step600": r["r1_step600"], "band_l0_step600": r["band_l0_step600"],
                "band_l1_step600": r["band_l1_step600"], "is_bt": r["is_bt"], "cat": r["cat"],
            })

    # Paired contrasts vs W7-5-rope-1e3 (and vs S6-const-1x)
    contrasts: dict[str, Any] = {}
    if W7_RESULTS_JSON.exists():
        w7_d = json.loads(W7_RESULTS_JSON.read_text())
        rope_base = {(int(r["n_head"]), int(r["seed"])): r for r in w7_d["runs"] if r["cell_id"] == "W7-5-rope-1e3"}
        rb_bt = {k: bool(r["is_bt"]) for k, r in rope_base.items()}
        rb_r = {k: (r["cat"] == "R") for k, r in rope_base.items()}
        for cid in [c.cell_id for c in S6_CELLS]:
            cm = {(int(r["n_head"]), int(r["seed"])): r for r in by_cell[cid]}
            contrasts[f"{cid}_vs_rope_base_bt"] = mcnemar_exact(rb_bt, {k: bool(r["is_bt"]) for k, r in cm.items()})
            contrasts[f"{cid}_vs_rope_base_relay"] = mcnemar_exact(rb_r, {k: (r["cat"] == "R") for k, r in cm.items()})
    c1_bt = {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell["W7S-S6-rope-const-1x"]}
    for cid in ("W7S-S6-rope-const-025x", "W7S-S6-rope-const-1x-blocked", "W7S-S6-rope-const-frozen-1x", "W7S-S6-rope-const-frozen-025x"):
        c_bt = {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell[cid]}
        contrasts[f"{cid}_vs_const1x_bt"] = mcnemar_exact(c1_bt, c_bt)
    f1_bt = {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell["W7S-S6-rope-const-frozen-1x"]}
    f25_bt = {(int(r["n_head"]), int(r["seed"])): bool(r["is_bt"]) for r in by_cell["W7S-S6-rope-const-frozen-025x"]}
    contrasts["frozen025x_vs_frozen1x_bt"] = mcnemar_exact(f1_bt, f25_bt)

    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.write_text(json.dumps({
        "meta": {"spec": "docs/results/relay_lit_controls_wave7_s6_spec.md", "n_runs": len(records), "n_cells": len(S6_CELLS)},
        "integrity_checks": ic,
        "cells": cells_summary,
        "contrasts": contrasts,
        "runs": records,
    }, indent=2) + "\n")
    OUT_R1_TABLE.write_text(json.dumps(r1_table, indent=2) + "\n")
    OUT_EARLY.write_text(json.dumps(early_summary, indent=2) + "\n")

    print("\n=== S6 Summary (24 Confirmation Seeds, 12k Steps) ===")
    for cid, s in cells_summary.items():
        print(f"  {cid:32s}: BT={s['bt_all']:2d}/24 (2h={s['bt_h2']:2d}, 4h={s['bt_h4']:2d}) "
              f"cats={s['cats']} U(solo={s['u_solo']},unst={s['u_unst']}) M(hi={s['m_high_decoy']},lo={s['m_low_decoy']}) "
              f"L0dom@600={s['l0_band_dom_step600']:2d}/24 b0@600={s['med_band_l0_step600']:.3f} hit70={s['first_med_b0_ge70_step']}")
    print("Contrasts:", json.dumps(contrasts, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
