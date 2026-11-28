"""Main IsoFLOP grid: for each compute budget C, train each model size N for T = C/(6N) tokens."""
from common import *
SHAPES = [(32, 1), (48, 1), (48, 2), (64, 2), (80, 3), (96, 4), (128, 4), (160, 5), (192, 6), (256, 6), (256, 8)]
LR_CANDS = {32: (1e-2, 3e-2), 48: (3e-3, 1e-2), 64: (3e-3, 1e-2), 80: (3e-3, 1e-2), 96: (3e-3, 1e-2),
            128: (1e-3, 3e-3), 160: (1e-3, 3e-3), 192: (1e-3, 3e-3), 256: (3e-4, 1e-3)}
BUDGETS = [1e12, 3e12, 1e13, 3e13, 1e14, 3e14]
SEEDS = (0, 1, 2)
BS = 256
res = []
t_start = time.time()
for C in BUDGETS:
    for d, L in SHAPES:
        N = n_params(d, L); T = C / (6 * N); steps = T / (BS * SEQ)
        if steps < 100 or T > 4 * EPOCH_TOKENS:
            continue
        for lr in LR_CANDS[d]:
            for seed in SEEDS:
                r = run(d, L, tokens=T, lr=lr, seed=seed, bs=BS); r["C_target"] = C; res.append(r)
                print(f"C={C:.0e} d={d:3d} L={L} N={N:>9,} lr={lr:.0e} s={seed} steps={r['steps']:>6} ep={r['epochs']:.2f} "
                      f"eval={r['eval_loss']:.4f} ans={r['ans_loss']:.3f} acc={r['acc']:.3f} train_end={r['train_loss_end']:.3f} "
                      f"({r['secs']:.0f}s, total {(time.time()-t_start)/60:.0f} min)", flush=True)
                json.dump(res, open("sweep.json", "w"))
print("DONE", (time.time() - t_start) / 60, "min")
