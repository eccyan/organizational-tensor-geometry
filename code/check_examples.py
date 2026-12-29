from itertools import product, combinations
from math import prod

states = list(product((-1, 1), repeat=3))
for sign in (1, -1):
    p = [(1 + sign * prod(a)) / 8 for a in states]
    assert sum(p) == 1
    moments = {
        S: sum(w * prod(a[i] for i in S) for a, w in zip(states, p))
        for k in (1, 2, 3)
        for S in combinations(range(3), k)
    }
    value = sum(w for a, w in zip(states, p) if a == (1, 1, 1))
    assert all(v == 0 for S, v in moments.items() if len(S) <= 2)
    assert moments[(0, 1, 2)] == sign
    assert value == (0.25 if sign == 1 else 0)
    print(sign, moments, value)

binary = list(product((0, 1), repeat=3))
for d, s, o in binary:
    if o <= d:
        assert d*s*o == s*o
    if o <= s <= d:
        assert d*s*o == o

