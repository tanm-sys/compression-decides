"""McNemar exact tests on the canonical transfer experiment's per-image outcomes."""
import json
from math import comb

d = json.load(open("../results/transfer_canonical.json"))

def outcomes(v):
    return [1 if p < 0.5 else 0 for p in v["pf_cont"]]

conds = {k: outcomes(d[k]) for k in ("indist2", "indist3a", "indist3b")}

def mcnemar(a, b):
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** (n - 1)
    return n10, n01, min(1.0, p)

for x, y in [("indist2", "indist3a"), ("indist2", "indist3b"), ("indist3a", "indist3b")]:
    n10, n01, p = mcnemar(conds[x], conds[y])
    print(f"{x} vs {y}: {n10} vs {n01} discordant, exact p = {p:.4f}")
