"""Independent re-check of card L (f4231bf) from docs/results/v3_card_l/card_l_summary.json. Numpy only.
Usage: python3 -I scripts/v3/card_l_recheck.py docs/results/v3_card_l/card_l_summary.json
"""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
ROLES = ['w_q', 'w_k', 'w_v', 'w_o', 'w_up', 'w_gate', 'w_down']
SI6 = ['w_q', 'w_k', 'w_v', 'w_o', 'w_up', 'w_down']
KG = np.geomspace(0.02, 50, 2001)


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(x, y):
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])


def r2(y, yh):
    return 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def fit_free(D, y):
    best = (np.inf, None)
    for k in KG[::2]:
        X = np.c_[np.ones_like(D), D ** k]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        s = ((X @ coef - y) ** 2).sum()
        if s < best[0]:
            best = (s, k)
    return best[1]


starts = ['250000', '500000', '750000', '1000000', '1250000']
print('== L-a: tail (delta >= 10k) fits, per start, median over matrices')
stats = {}
for s in ['222000'] + starts:
    run = d['la_runs'][s]
    dl = np.array(run['deltas']); D = np.array(run['D_vals']); tau = -np.log(D); tail = dl >= 10000
    rows = {r: [] for r in ROLES}
    for m in run['per_matrix'].values():
        if m['role'] not in rows:
            continue
        R = np.array(m['R_vals']); cs = np.array(m['cos_vals'])
        b, c = np.polyfit(D[tail], R[tail], 1)
        st, ct = np.polyfit(tau[tail], R[tail], 1)
        k = fit_free(D[tail], R[tail]) if s in ('250000', '500000', '750000') else np.nan
        i1 = list(dl).index(1000)
        rows[m['role']].append((1 - c - b, r2(R[tail], c + b * D[tail]), r2(R[tail], ct + st * tau[tail]),
                                1 - R[i1], 1 - cs[i1], k, R[-1], tau[-1]))
    stats[s] = {r: np.median(np.array(v), 0) for r, v in rows.items()}
    allv = np.array([x for v in rows.values() for x in v])
    print(f"{s:>8} lr0={run['lr0']:.2e} tau_end={tau[-1]:.2f} | f_hat<0 in {int((allv[:,0] < 0).sum())}/{len(allv)} | "
          f"R2 D-line {np.median(allv[:,1]):.4f} vs tau-line {np.median(allv[:,2]):.4f} | "
          f"kappa_tail {np.nanmedian(allv[:,5]):.3f} | R_end {np.median(allv[:,6]):.3f}")

print('\n== L-a1 as registered (f_hat, 5 starts) and model-free 1-R(1k)')
lrs = np.array([d['la_runs'][s]['lr0'] for s in starts])
for r in ROLES:
    fh = np.array([stats[s][r][0] for s in starts]); raw = np.array([stats[s][r][3] for s in starts])
    p_raw = np.polyfit(np.log(lrs), np.log(raw), 1)[0]
    p_fh = np.polyfit(np.log(lrs), np.log(fh), 1)[0] if (fh > 0).all() else float('nan')
    print(f"{r:7s} f_hat " + ' '.join(f'{x:+.4f}' for x in fh) + f" rho={spearman(fh, lrs):+.2f} p={p_fh:.2f} | "
          f"1-R(1k) rho={spearman(raw, lrs):+.2f} p={p_raw:.2f}")
k3 = [stats[s][r][5] for s in ('250000', '500000', '750000') for r in ROLES]
print('L-a4 kappa (role medians pooled over 3 starts):', f'{np.median(k3):.3f}')

print('\n== L-b: stage-2 anneal, 1-R(1k), 1-cos(1k), 1-nr(1k) (median over SI6 matrices)')
lb = ['2000', '6000', '10000', '14000', '18000', '21000']
lrb, rows = [], []
for s in lb:
    run = d['lb_runs'][s]; lrb.append(run['lr0']); i1 = list(run['deltas']).index(1000)
    v = [(1 - m['R_vals'][i1], 1 - m['cos_vals'][i1], 1 - m['norm_ratio_vals'][i1], 1 - run['D_vals'][i1])
         for m in run['per_matrix'].values() if m.get('role') in SI6]
    rows.append(np.median(np.array(v), 0))
rows = np.array(rows); lrb = np.array(lrb)
for s, lr, x in zip(lb, lrb, rows):
    print(f"t0={s:>5} lr={lr:.2e} 1-R={x[0]:.5f} 1-cos={x[1]:.5f} 1-nr={x[2]:.5f} 1-D={x[3]:.5f}")
print(f"rho(1-R, t0)={spearman(rows[:,0], [int(s) for s in lb]):+.2f}  "
      f"p(1-R)={np.polyfit(np.log(lrb), np.log(rows[:,0]), 1)[0]:.2f}  "
      f"p(1-cos)={np.polyfit(np.log(lrb), np.log(rows[:,1]), 1)[0]:.2f}  "
      f"p(1-nr)={np.polyfit(np.log(lrb[:-1]), np.log(rows[:-1,2]), 1)[0]:.2f} (first five)")
