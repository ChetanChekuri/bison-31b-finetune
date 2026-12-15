"""Group-aware scores for local selection and confirmation. No official score estimate."""

import math
from collections import defaultdict
from statistics import mean

DOCS = ("invoice", "resume", "paper")


def group_rows(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["group"]].append(r)
    return list(out.values())


def measure(group, ps):
    k = group[0]["kind"]
    if k == "symmetry":
        assert len(group) == 4
        prob = []
        win = []
        acc = []
        for r in group:
            a = ps[r["id"]][0]
            j = a.index(max(a))
            prob.append(a[j])
            win.append(r["remap"][j])
            acc.append(j == r["y"][0])
        n = len(a)
        stable = len(set(win)) == 1
        return dict(
            score=100 * stable * max(0, 1 - (max(prob) - min(prob)) * n / (n - 1)),
            accuracy=mean(acc),
            agreement=float(stable),
        )
    assert len(group) == 1
    r = group[0]
    good = []
    confidence = []
    for a, y, d in zip(ps[r["id"]], r["y"], r["d"], strict=True):
        assert 0 <= y < len(a)
        top = max(v for j, v in enumerate(a) if j != d)
        winners = [j for j, v in enumerate(a) if v == top and j != d]
        good.append(int(y in winners) / len(winners))
        confidence.append(top)
    c = math.prod(good)
    p = math.prod(confidence)
    out = dict(
        score=50 * (1 + 2 * p * c - p * p),
        accuracy=c,
        confident_miss=float(p >= 0.9) * (1 - c),
    )
    if k in DOCS:
        assert len(good) == 15
        out.update(fields=mean(good), screen=mean(good[:5]), facts=mean(good[5:]))
    return out


def summary(rows, ps):
    vals = defaultdict(list)
    for g in group_rows(rows):
        vals[g[0]["kind"]].append(measure(g, ps))
    return {
        k: {field: mean(r[field] for r in data) for field in data[0]}
        for k, data in vals.items()
    }
