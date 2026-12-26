"""Baseline-only feasibility pilot for the second task: paper-default 2L model on the in-context Markov task.

No intervention arms. Uses torch.optim.AdamW (not the paper LeanOptimizer), so timings are indicative only.
Usage: python3 scripts/analysis_v2/second_task_markov_pilot.py SEED N_HEAD VOCAB STEPS OUT_DIR
"""
import json, math, sys, time
import numpy as np, torch
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from tycho.tasks import make_task
from tycho.tasks.icl_markov import MIN_CONTEXT

seed, n_head, vocab, steps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(1)
task = make_task('icl_markov', {'vocab': vocab, 'seq_len': 64, 'd_model': 64, 'n_layer': 2, 'n_head': n_head,
                                'attn_only': False, 'eval_size': 512}, seed)
model = task.build_model()
decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': nodecay, 'weight_decay': 0.0}],
                        lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
gen = torch.Generator().manual_seed(seed)
xt, yt = task.eval_splits()['test']
uni, big = task._test_strategies
def kl(p, logq): return float(np.mean(np.sum(p * (np.log(p) - logq), -1)[:, MIN_CONTEXT:]))
rows = []; t0 = time.time()
for step in range(steps + 1):
    if step % 250 == 0 or (step < 2000 and step % 50 == 0):
        with torch.no_grad():
            lg = model(xt); lp = torch.log_softmax(lg.double(), -1).numpy()
            rows.append({'step': step, 'loss': float(task.loss(lg, yt)), 'kl_uni': kl(uni, lp), 'kl_bi': kl(big, lp)})
    if step == steps: break
    for g in opt.param_groups: g['lr'] = 1e-3 * min(1.0, (step + 1) / 200)
    x, y = task.sample_batch(32, gen)
    loss = task.loss(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
json.dump({'seed': seed, 'n_head': n_head, 'vocab': vocab, 'wall_s': time.time() - t0, 'rows': rows},
          open(f'{sys.argv[5]}/out_v{vocab}_h{n_head}_s{seed}.json', 'w'))
