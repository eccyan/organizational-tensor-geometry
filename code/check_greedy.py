"""Exact finite-grid cross-check for Proposition 2a (epsilon=1/10)."""
from itertools import product
from math import comb

N = 22
states = [(d, s, 11*d*s + 10*z, d*s) for d, s, z in product((0, 1), repeat=3)]
groups = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
labels = ("none", "D", "S", "T", "DS", "DT", "ST")
ranges = [{} for _ in groups]
count = 0

def visit(i, left, d, s, t, w):
    global count
    vd, vs, vt, vw = states[i]
    if i == len(states) - 1:
        count += 1
        a = (d + vd*left, s + vs*left, t + vt*left)
        value = w + vw*left
        for group, table in zip(groups, ranges):
            key = tuple(a[j] for j in group)
            bounds = table.get(key)
            if bounds is None:
                table[key] = [value, value]
            else:
                if value < bounds[0]:
                    bounds[0] = value
                if value > bounds[1]:
                    bounds[1] = value
        return
    for q in range(left + 1):
        visit(i + 1, left-q, d+vd*q, s+vs*q, t+vt*q, w+vw*q)

visit(0, N, 0, 0, 0, 0)
widths = [max(hi-lo for lo, hi in table.values()) for table in ranges]
assert count == comb(N + 7, 7) == 1_560_780
assert widths == [22, 22, 22, 20, 11, 20, 20]
print("Count vectors:", count)
for name, width in zip(labels, widths):
    print(f"{name}: {width}/{N}")
