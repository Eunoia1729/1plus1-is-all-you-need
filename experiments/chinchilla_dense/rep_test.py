"""Does data repetition change the loss? Same config and compute, full data vs first half (twice the epochs)."""
from common2 import *
CONFIGS = [(20, 2, 1e12, 2e-2), (24, 2, 2e12, 2e-2), (32, 2, 5e12, 1e-2)]
res = []
for d, L, C, lr in CONFIGS:
    for n_train in (N_TRAIN, N_TRAIN // 2):
        for seed in (0, 1, 2):
            r = run2(d, L, C, lr, seed, n_train=n_train); r.pop("train_curve"); res.append(r)
            print(f"d={d} C={C:.0e} n_train={n_train} ep={r['epochs']:.2f} seed={seed} eval={r['eval_loss']:.5f} acc={r['acc']:.3f}", flush=True)
            json.dump(res, open("rep_test.json", "w"))
