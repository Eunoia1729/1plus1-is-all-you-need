"""Tighter IsoFLOP grid: L=2 family (vary width), exact FLOPs, <=4 epochs, adaptive 2x-spaced LR bracket, 5 seeds at the chosen LR."""
from common2 import *
WIDTHS = [8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80]
BUDGETS = [1e11, 2e11, 5e11, 1e12, 2e12, 5e12]
LR_START = {8: 2e-2, 12: 2e-2, 16: 2e-2, 20: 1e-2, 24: 1e-2, 28: 1e-2, 32: 1e-2, 40: 5e-3, 48: 5e-3, 64: 5e-3, 80: 5e-3}
BS, MAX_EP = 256, 4
def n_opt_prior(C):                       # previous estimate, only used to centre the window of widths
    return 9.1e3 * (C / 1e12) ** 0.44
res = []
def save(): json.dump(res, open("sweep5.json", "w"))
def med(d, C, lr):
    return float(np.median([r["eval_loss"] for r in res if r["d"] == d and r["C_target"] == C and r["lr"] == lr]))
t0 = time.time()
for C in BUDGETS:
    for d in WIDTHS:
        L = 2; fpt = flops_per_token(d, L); T = C / fpt
        N = 12 * L * d * d
        if T / (BS * SEQ) < 100 or T > MAX_EP * EPOCH_TOKENS or not (n_opt_prior(C) / 7 <= N <= n_opt_prior(C) * 7):
            continue
        lrs = [LR_START[d] * f for f in (0.5, 1, 2, 4)]
        def do(lr, seeds):
            for s in seeds:
                r = run2(d, L, C, lr, s); r.pop("train_curve"); res.append(r); save()
                print(f"C={C:.0e} d={d:2d} N={r['N']:>6} lr={lr:.2e} s={s} ep={r['epochs']:.2f} eval={r['eval_loss']:.5f} "
                      f"acc={r['acc']:.3f} ({r['secs']:.0f}s, {(time.time()-t0)/60:.0f} min)", flush=True)
        for lr in lrs:
            do(lr, (0, 1, 2))
        for _ in range(2):                                 # extend the bracket if the best LR is at an edge
            best = min(lrs, key=lambda x: med(d, C, x))
            if best == lrs[-1]:
                lrs.append(lrs[-1] * 2); do(lrs[-1], (0, 1, 2))
            elif best == lrs[0]:
                lrs.insert(0, lrs[0] / 2); do(lrs[0], (0, 1, 2))
            else:
                break
        best = min(lrs, key=lambda x: med(d, C, x))
        do(best, (3, 4))
print("DONE", (time.time() - t0) / 60, "min")
