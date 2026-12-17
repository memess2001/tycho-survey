"""Card A first pass: does the per-head ranking of the layer-0 handle amplitude H lock in early?

Reads the committed handle-probe results only (no model is loaded). Prints, per model, the Spearman correlation of
the per-head H ranking at selected checkpoints with the final ranking. Usage: python scripts/v3/card_a_head_lockin_firstpass.py
"""
import json, glob, os, re, statistics as st
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'docs/results/v3_stage1_handle/checkpoints')
def step(rev): return int(re.search(r'step(\d+)', rev).group(1))
def spearman(a, b):
    def rank(x):
        o = sorted(range(len(x)), key=lambda i: x[i]); r = [0]*len(x)
        for k, i in enumerate(o): r[i] = k
        return r
    ra, rb = rank(a), rank(b); n = len(a); ma = (n-1)/2
    num = sum((x-ma)*(y-ma) for x, y in zip(ra, rb)); den = sum((x-ma)**2 for x in ra)
    return num/den if den else float('nan')
out = {}
for d in sorted(glob.glob(ROOT + '/*')):
    js = sorted((json.load(open(f)) for f in glob.glob(d + '/*.json')), key=lambda j: step(j['revision']))
    m = os.path.basename(d)
    H = [j['batches']['D_core_bos']['qk_and_attn']['H_per_head'] for j in js]
    Ha = [j['batches']['D_alt_bos']['qk_and_attn']['H_per_head'] for j in js]
    S = [step(j['revision']) for j in js]
    fin = H[-1]; nh = len(fin)
    tot = [sum(h) for h in H]; half = next(i for i in range(len(tot)) if tot[i] >= 0.5*max(tot))
    row = {s: spearman(h, fin) for s, h in zip(S, H)}
    top = max(range(nh), key=lambda i: fin[i])
    # earliest step from which the final top head stays top through the end
    locked = None
    for i in range(len(H)):
        if all(max(range(nh), key=lambda k: H[j][k]) == top for j in range(i, len(H))): locked = S[i]; break
    print(f"{m:30s} heads {nh:2d} t50(H) step {S[half]:>7} | rho(final) at: " + ' '.join(f"{s}:{row[s]:+.2f}" for s in S if s in (0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 40000, 64000, 10000, 20000, 100000, 300000)) + f" | top head locked from {locked} | core-vs-alt rho final {spearman(fin, Ha[-1]):+.2f}")
