"""IsoFLOP analysis for sweep5 (L=2, exact N and C): approach 2 with sensitivity checks and a seed bootstrap."""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
E0 = json.load(open("floor.json"))["eval_floor"]
R = json.load(open("sweep5.json"))
BUDGETS = sorted({r["C_target"] for r in R})
rng = np.random.default_rng(0)

groups = {}
for r in R:
    groups.setdefault((r["C_target"], r["d"]), {}).setdefault(r["lr"], []).append(r)

def points(stat="median", resample=False, fresh_only=False):
    """One point per (C, d): LR chosen by median of seeds 0-2; value = stat over the chosen LR's seeds."""
    pts = []
    for (C, d), by_lr in groups.items():
        def vals(rs, seeds):
            v = np.array([r["eval_loss"] for r in rs if r["seed"] in seeds])
            return rng.choice(v, len(v)) if resample else v
        lr = min(by_lr, key=lambda lr: np.median(vals(by_lr[lr], (0, 1, 2))))
        rs = by_lr[lr]
        v = vals(rs, (3, 4) if fresh_only else (0, 1, 2, 3, 4))
        if fresh_only and len(v) == 0:
            continue
        val = np.median(v) if stat == "median" else np.mean(v)
        pts.append(dict(C=C, d=d, N=rs[0]["N"], C_exact=rs[0]["C"], tokens=rs[0]["tokens"], lr=lr, val=float(val),
                        lo=float(v.min()), hi=float(v.max()), n=len(v), epochs=rs[0]["epochs"],
                        lr_edge=lr in (min(by_lr), max(by_lr)), acc=float(np.median([r["acc"] for r in rs]))))
    return pts

def fit(pts, window=5, space="logred", drop=(), nkey="N"):
    opt = []
    for C in BUDGETS:
        if C in drop:
            continue
        P = sorted([p for p in pts if p["C"] == C], key=lambda p: p[nkey])
        if len(P) < 3:
            continue
        x = np.log10([p[nkey] for p in P])
        y = np.log10([max(p["val"] - E0, 1e-5) for p in P]) if space == "logred" else np.array([p["val"] for p in P])
        i = int(np.argmin(y)); h = window // 2
        lo, hi = max(0, i - h), min(len(P), i + h + 1)
        if hi - lo < 3:
            continue
        a, b, c = np.polyfit(x[lo:hi], y[lo:hi], 2)
        xo = -b / (2 * a) if a > 0 else np.nan
        interior = bool(a > 0 and 0 < i < len(P) - 1 and x[lo] <= xo <= x[hi - 1])
        Cx = float(np.exp(np.interp(xo, x, np.log([p["C_exact"] for p in P])))) if interior else C
        opt.append(dict(C=C, C_exact=Cx, interior=interior, N_opt=10**xo if interior else np.nan,
                        fit=(a, b, c), rng=(x[lo], x[hi - 1]),
                        L_min=(E0 + 10**np.polyval([a, b, c], xo)) if (interior and space == "logred") else np.nan))
    good = [o for o in opt if o["interior"]]
    if len(good) < 3:
        return opt, np.nan
    slope = np.polyfit(np.log10([o["C_exact"] for o in good]), np.log10([o["N_opt"] for o in good]), 1)[0]
    return opt, slope

pts = points()
opt, aN = fit(pts)
print(f"{'C':>7} {'N_opt':>8} {'T_opt':>9} {'T/N':>6} {'ep':>5} {'red.loss':>9}  points (N:median loss, * = LR at edge of bracket)")
for o in opt:
    P = sorted([p for p in pts if p["C"] == o["C"]], key=lambda p: p["N"])
    row = " ".join(f"{p['N']/1e3:.1f}k:{p['val']:.4f}{'*' if p['lr_edge'] else ''}" for p in P)
    if o["interior"]:
        T = o["C_exact"] / (6 * o["N_opt"])          # tokens at the optimum (approx: exact FLOPs/token ~ 6N)
        print(f"{o['C']:7.0e} {o['N_opt']:8.0f} {T:9.3g} {T/o['N_opt']:6.0f} {T/10.67e6:5.2f} {o['L_min']-E0:9.5f}  {row}")
    else:
        print(f"{o['C']:7.0e}   -- not interior --                         {row}")
print(f"\nBASELINE: N_opt ∝ C^{aN:.3f}  (interior budgets: {[f'{o['C']:.0e}' for o in opt if o['interior']]})")

sens = {}
sens["mean instead of median"] = fit(points("mean"))[1]
sens["fresh seeds only (3,4) — no selection bias"] = fit(points(fresh_only=True))[1]
sens["window 3"] = fit(pts, 3)[1]; sens["window 7"] = fit(pts, 7)[1]
sens["raw loss parabola"] = fit(pts, space="raw")[1]
sens["N = 12·L·d² (matmul params)"] = fit([dict(p, N=24 * p["d"]**2) for p in pts])[1]
for C in BUDGETS:
    sens[f"drop {C:.0e}"] = fit(pts, drop=(C,))[1]
print("\nSENSITIVITY:")
for k, v in sens.items():
    print(f"  {k:45s} {v:.3f}" if np.isfinite(v) else f"  {k:45s} (fewer than 3 interior budgets)")

boot = []
for _ in range(1000):
    s = fit(points(resample=True))[1]
    if np.isfinite(s):
        boot.append(s)
boot = np.array(boot)
print(f"\nBOOTSTRAP over seeds (incl. LR re-selection): {len(boot)}/1000 resamples with >=3 interior budgets; "
      f"median {np.median(boot):.3f}, 90% interval {np.percentile(boot, 5):.3f} .. {np.percentile(boot, 95):.3f}")
json.dump(dict(points=pts, opt=[{k: v for k, v in o.items() if k not in ("fit", "rng")} for o in opt], exponent=aN,
               sensitivity=sens, bootstrap=dict(n=len(boot), median=float(np.median(boot)),
               p5=float(np.percentile(boot, 5)), p95=float(np.percentile(boot, 95)))),
          open("analysis3.json", "w"), indent=1, default=float)

# ---- figure ----
fig, ax = plt.subplots(1, 3, figsize=(19, 6))
cmap = plt.get_cmap("plasma"); col = {C: cmap(0.85 * i / (len(BUDGETS) - 1)) for i, C in enumerate(BUDGETS)}
for axx, ylog in ((ax[0], False), (ax[1], True)):
    for o in opt:
        C = o["C"]; P = sorted([p for p in pts if p["C"] == C], key=lambda p: p["N"])
        Ns = [p["N"] for p in P]; ys = [p["val"] - (E0 if ylog else 0) for p in P]
        err = [[p["val"] - p["lo"] for p in P], [p["hi"] - p["val"] for p in P]]
        axx.plot(Ns, ys, "-", color=col[C], alpha=0.35, lw=1)
        axx.errorbar(Ns, ys, yerr=err, fmt="o", color=col[C], capsize=3, ms=5,
                     label=f"C = {C:.0e}" + ("" if o["interior"] else " (no interior min)"))
        if o["interior"]:
            xs = np.linspace(o["rng"][0], o["rng"][1], 60); f = 10**np.polyval(o["fit"], xs)
            axx.plot(10**xs, f if ylog else f + E0, "-", color=col[C], lw=2.2)
            axx.plot(o["N_opt"], o["L_min"] - (E0 if ylog else 0), "*", color=col[C], ms=17, mec="k", zorder=5)
    axx.set_xscale("log"); axx.grid(alpha=0.3, which="both"); axx.set_xlabel("Parameters N (exact count, L = 2)")
    if ylog:
        axx.set_yscale("log"); axx.set_ylabel(f"Eval loss − floor ({E0:.4f})")
        axx.set_title("Reducible loss (log). Bold = parabola fit, ★ = optimum")
    else:
        axx.axhline(E0, color="gray", ls=":", label=f"irreducible {E0:.4f}")
        axx.set_ylabel("Eval loss (median of 5 seeds; bars = min–max)"); axx.set_title("IsoFLOP curves")
        axx.legend(fontsize=8, loc="upper left")
good = [o for o in opt if o["interior"]]
cs = np.array([o["C_exact"] for o in good]); ns = np.array([o["N_opt"] for o in good])
k = np.polyfit(np.log10(cs), np.log10(ns), 1)
cf = np.logspace(np.log10(cs.min()), np.log10(cs.max()), 20)          # fit line drawn only over fitted budgets
a2 = ax[2]
a2.loglog(cs, ns, "o", color="C0", ms=9, label="N_opt (fitted per budget)")
a2.loglog(cf, 10**k[1] * cf**k[0], "-", color="C0",
          label=f"N_opt ∝ C^{aN:.2f}  (90% CI {np.percentile(boot,5):.2f}–{np.percentile(boot,95):.2f})")
a2.loglog(cs, cs / (6 * ns), "s", color="C1", ms=9, label="T_opt = C / 6N_opt (tokens)")
a2.set_xlabel("Compute C (exact training FLOPs)"); a2.set_title("Compute-optimal allocation (fitted range only)")
a2.legend(fontsize=9); a2.grid(alpha=0.3, which="both")
fig.suptitle("Dense IsoFLOP analysis — L = 2 family, exact FLOPs, ≤ 4 epochs, 2×-spaced LR bracket, 5 seeds", fontsize=13)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130); print("saved", sys.argv[1])
