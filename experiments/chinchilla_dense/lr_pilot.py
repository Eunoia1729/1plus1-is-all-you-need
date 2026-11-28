from common import *
SHAPES = [(32, 1), (48, 1), (48, 2), (64, 2), (80, 3), (96, 4), (128, 4), (160, 5), (192, 6), (256, 6), (256, 8)]
LRS = [3e-4, 1e-3, 3e-3, 1e-2]
res = []
for d, L in SHAPES:
    for lr in LRS:
        r = run(d, L, tokens=2000 * 256 * SEQ, lr=lr, seed=0); r.pop("train_curve"); res.append(r)
        print(f"d={d:3d} L={L} N={r['N']:>9,} lr={lr:.0e}: eval {r['eval_loss']:.4f} ans {r['ans_loss']:.3f} acc {r['acc']:.3f} ({r['secs']:.0f}s)", flush=True)
        json.dump(res, open("lr_pilot.json", "w"))
print("\nbest lr per shape:")
for d, L in SHAPES:
    rs = [r for r in res if r["d"] == d and r["L"] == L]
    b = min(rs, key=lambda r: r["eval_loss"])
    print(f"d={d:3d} L={L} N={b['N']:>9,}: best lr {b['lr']:.0e}  " + "  ".join(f"{r['lr']:.0e}:{r['eval_loss']:.3f}" for r in rs))
