"""Independent re-check of card K (34df848) from docs/results/v3_card_k/card_k_summary.json.

Numpy only (no scipy). Three checks:
  1. Anchored power law R = a + (1-a) D^k (the pre-registered K-a model) versus two alternatives:
     a straight line R = c + b D with a free intercept (k = 1 plus a fast drop 1 - c - b below D = 1),
     and a free power R = c + b D^k. Same number of parameters for the first two.
  2. Size of the fast drop at each OLMo start, against the learning rate at that start.
  3. Step counts behind the K-d matched-D comparison on Pythia.
Usage: python3 -I scripts/v3/card_k_refit_check.py docs/results/v3_card_k/card_k_summary.json
"""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
SI6 = ['w_q', 'w_k', 'w_v', 'w_o', 'w_up', 'w_down']
KG = np.geomspace(0.02, 50, 2001)


def fit_anchored(D, y):
    L = np.log(D); Dk = np.exp(np.outer(KG, L)); U = 1 - Dk
    a = np.clip(((y - Dk) * U).sum(1) / np.maximum((U * U).sum(1), 1e-18), 0, 0.9999)
    sse = (((a[:, None] + (1 - a[:, None]) * Dk) - y) ** 2).sum(1)
    i = sse.argmin()
    return a[i], KG[i], sse[i]


def fit_line(D, y):
    b, c = np.polyfit(D, y, 1)
    return c, b, ((c + b * D - y) ** 2).sum()


def fit_free(D, y):
    best = (0.0, 0.0, 0.0, np.inf)
    for k in KG[::4]:
        X = np.c_[np.ones_like(D), D ** k]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        s = ((X @ coef - y) ** 2).sum()
        if s < best[3]:
            best = (coef[0], coef[1], k, s)
    return best


def r2(y, sse):
    return 1 - sse / ((y - y.mean()) ** 2).sum()


def compare(runs, roles, label, q='R'):
    rows = []
    for run in runs:
        D = np.array(d['runs'][run]['D_vals'])
        for m in d['per_matrix_fits'][run].values():
            if m['role'] not in roles:
                continue
            y = np.array(m[q + '_vals'])
            a, k, s1 = fit_anchored(D, y)
            c, b, s2 = fit_line(D, y)
            c4, b4, k4, s4 = fit_free(D, y)
            rows.append([k, a, r2(y, s1), 1 - c - b, c, b, r2(y, s2), k4, r2(y, s4)])
    A = np.array(rows)
    m = np.median(A, 0)
    wins = int((A[:, 6] > A[:, 2]).sum())
    print(f"{label:24s} n={len(A):3d} | anchored k={m[0]:.2f} a={m[1]:.3f} R2={m[2]:.4f} | "
          f"line: drop={m[3]:+.4f} c={m[4]:.3f} b={m[5]:.3f} R2={m[6]:.4f} | free k={m[7]:.2f} R2={m[8]:.4f} "
          f"| line beats anchored in {wins}/{len(A)}")


O2 = ['olmo2-1b_t1340000_primary', 'olmo2-1b_t1530000_primary']
O1 = ['olmo1-1b-0724_t364000_primary', 'olmo1-1b-0724_t727000_primary']
print('== 1. Model comparison (median over matrices)')
compare(O2, set(SI6), 'OLMo-2 six SI, R')
compare(O2, set(SI6), 'OLMo-2 six SI, cos', 'cos')
for role in SI6 + ['w_gate']:
    compare(O2, {role}, f'OLMo-2 {role}, R')
compare(O2, {'lm_head'}, 'OLMo-2 lm_head, R')
compare(O1, {'w_o', 'w_down'}, 'OLMo-1 O/down, R')
compare(O1, {'w_q', 'w_k'}, 'OLMo-1 Q/K, R')
for r in ['pythia-70m_t36000_primary', 'pythia-160m_t36000_primary', 'pythia-410m_t87000_primary']:
    compare([r], {'w_o', 'w_down'}, r.split('_')[0] + ' ' + r.split('_')[1] + ' O/down, R')

print('\n== 2. Fast drop (line model) per start, median per role')
for run in ['olmo2-1b_t500000_primary', 'olmo2-1b_t950000_primary'] + O2 + O1:
    r = d['runs'][run]; D = np.array(r['D_vals']); out = []
    for role in SI6:
        js = [1 - sum(fit_line(D, np.array(m['R_vals']))[:2])
              for m in d['per_matrix_fits'][run].values() if m['role'] == role]
        out.append(f'{role}={np.median(js):.4f}')
    print(f"{run:31s} lr0={r['lr0']:.2e} first step +{r['steps'][0] - r['t0']:5d} D1={D[0]:.3f} | " + ' '.join(out))

print('\n== 3. K-d matched D ~ 0.45 from t0 = 36k: steps and learning rate behind each point')
LIN = set(SI6)
for model, t1 in [('pythia-70m', 46000), ('pythia-160m', 52000), ('pythia-410m', 73000),
                  ('pythia-1b', 84000), ('pythia-1.4b', 143000)]:
    run = f'{model}_t36000_primary'; r = d['runs'][run]; j = r['steps'].index(t1)
    ms = [m for m in d['per_matrix_fits'][run].values() if m['role'] in LIN]
    w0 = np.array([m['norm0'] ** 2 for m in ms]); Rj = np.array([m['R_vals'][j] for m in ms])
    print(f"{model:12s} 36k->{t1:6d} steps={t1 - 36000:6d} D={r['D_vals'][j]:.4f} lr0={r['lr0']:.2e} "
          f"linear R={(Rj * w0).sum() / w0.sum():.4f}")
