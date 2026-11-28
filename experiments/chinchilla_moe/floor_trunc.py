"""Exact irreducible loss of the 30k eval set: -log P(next char | prefix) under the uniform (i, j) distribution."""
import json, math, random
from collections import Counter
random.seed(42)                                       # same generation + shuffle as the notebook (cell 3/4)
ds = [(str(i) + '+' + str(j) + '=' + str(i + j)).ljust(12) for i in range(1000) for j in range(1000)]
random.shuffle(ds)
ev = ds[int(len(ds) * 0.97):][: (len(ds) - int(len(ds) * 0.97)) // 256 * 256]
cnt = Counter()
for s in ds:                                          # answer is determined after '=', so prefixes up to '=' suffice
    e = s.index('=')
    for t in range(1, e + 2):
        cnt[s[:t]] += 1
tot = 0.0
for s in ev:
    e = s.index('=')
    for t in range(1, 12):                            # predicted positions 1..11 (targets Y)
        if t <= e:
            tot += -math.log(cnt[s[:t + 1]] / cnt[s[:t]])
print(f"exact floor on eval set: {tot / (len(ev) * 11):.5f}   (population value 1.0557)")
json.dump({"eval_floor": tot / (len(ev) * 11)}, open("floor.json", "w"))
