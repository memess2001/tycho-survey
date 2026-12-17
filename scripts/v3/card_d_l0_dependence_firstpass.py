"""Card D first pass: how layer-0 dependence changes over training, from the committed Stage-1 archive only.

For each checkpoint prints the share of the (untuned) logit-lens gain made by layer 0 and the loss increase (bpb) when
layer 0's attention or MLP is mean-ablated. No model is loaded.
Usage: python scripts/v3/card_d_l0_dependence_firstpass.py [model_dir_name ...]
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs/results/v3_stage1/checkpoints")
DEFAULT = ["allenai__OLMo-2-0425-1B", "allenai__OLMo-1B-0724-hf", "EleutherAI__pythia-1b"]


def load(name):
    out = []
    for f in glob.glob(os.path.join(ROOT, name, "*.json")):
        j = json.load(open(f))
        rev = j["revision"]
        step = int(re.search(r"step(\d+)", rev).group(1))
        m = re.search(r"tokens(\d+)B", rev)
        tok = float(m.group(1)) if m else step * 2.097152e-3
        lens = j["ch1_summary"]["lens_bpb_by_layer"]
        tot = lens[0] - lens[-1]
        c2 = j["ch2_summary"]
        out.append((step, tok, (lens[0] - lens[1]) / tot if tot > 1e-6 else float("nan"),
                    c2["single_mean_dbpb_attn"][0], c2["single_mean_dbpb_mlp"][0], max(c2["single_mean_dbpb_mlp"][1:])))
    return sorted(out)


for name in sys.argv[1:] or DEFAULT:
    print(name, "| tokens (B) | lens-gain share of layer 0 | dbpb Attn0 | dbpb MLP0 | max dbpb MLP(l>=1)")
    for step, tok, f0, a0, m0, mx in load(name):
        if step:
            print(f"  {tok:8.1f} {f0:6.2f} {a0:6.2f} {m0:6.2f} {mx:6.2f}")
