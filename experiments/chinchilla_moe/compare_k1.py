"""k=1 vs k=2 vs dense at the same active compute: per (budget, width) and best-per-budget, plus a figure."""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
E0 = json.load(open("floor.json"))["eval_floor"]
SRC = {"dense": "sweep_dense.json", "MoE k=2": "sweep_moe.json", "MoE k=1": "sweep_moe_k1.json"}
COL = {"dense": "C0", "MoE k=2": "C3", "MoE k=1": "C2"}
BUDGETS = [5e11, 1e12, 2e12]
def points(R):
    g = {}
    for r in R:
        g.setdefault((r["C_target"], r["d"]), {}).setdefault(r["lr"], []).append(r)
    out = {}
    for key, by in g.items():
        lr = min(by, key=lambda l: np.median([r["eval_loss"] for r in by[l] if r["seed"] < 3]))
        v = np.array([r["eval_loss"] for r in by[lr]])
        out[key] = dict(N=by[lr][0]["N_active"], N_total=by[lr][0]["N_total"], lr=lr, med=float(np.median(v)),
                        q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)), vals=v.tolist(),
                        acc=float(np.median([r["acc"] for r in by[lr]])),
                        share=float(np.median([max(r["expert_fracs"]) for r in by[lr]])) if by[lr][0]["expert_fracs"] else np.nan)
    return out
P = {k: points(json.load(open(f))) for k, f in SRC.items()}
print(f"{'C':>7} {'d':>3} | " + " | ".join(f"{k:^24}" for k in SRC))
for C in BUDGETS:
    ds = sorted({d for (c, d) in P["MoE k=1"] if c == C})
    for d in ds:
        cells = []
        for k in SRC:
            p = P[k].get((C, d))
            cells.append(f"{p['med']:.4f} acc {p['acc']:.2f} lr {p['lr']:.0e}" if p else f"{'-':^24}")
        print(f"{C:7.2g} {d:3d} | " + " | ".join(cells))
print("\nBest (lowest median) per budget, reducible loss = loss - floor:")
for C in BUDGETS:
    row = []
    for k in SRC:
        cand = [(p["med"], d, p) for (c, d), p in P[k].items() if c == C]
        m, d, p = min(cand)
        row.append(f"{k}: {m - E0:.4f} (d={d}, acc {p['acc']:.3f})")
    print(f"  C={C:.2g}: " + " | ".join(row))
k1_shares = [p["share"] for p in P["MoE k=1"].values()]
print(f"\nMoE k=1 largest expert share: median {np.median(k1_shares):.3f}, max {np.max(k1_shares):.3f} (balanced = 0.125)")
fig, ax = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
for a, C in zip(ax, BUDGETS):
    for k in SRC:
        pts = sorted([(p["N"], p) for (c, d), p in P[k].items() if c == C], key=lambda t: t[0])
        if not pts:
            continue
        N = [n for n, _ in pts]; med = [p["med"] - E0 for _, p in pts]
        a.errorbar(N, med, yerr=[[p["med"] - p["q1"] for _, p in pts], [p["q3"] - p["med"] for _, p in pts]],
                   fmt="o-", color=COL[k], capsize=3, label=k)
        for n, p in pts:
            a.scatter([n] * len(p["vals"]), np.array(p["vals"]) - E0, color=COL[k], alpha=0.15, s=10)
    a.set_xscale("log"); a.set_yscale("log"); a.grid(alpha=0.3, which="both")
    a.set_title(f"C = {C:.2g} active FLOPs"); a.set_xlabel("Active parameters")
ax[0].set_ylabel("Eval loss − floor (median; bars = IQR; dots = seeds)"); ax[0].legend()
fig.suptitle("MoE k=1 vs k=2 vs dense at equal active compute (notebook implementation, only k changed)")
fig.tight_layout(); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "k1_compare.png", dpi=120); print("saved")
