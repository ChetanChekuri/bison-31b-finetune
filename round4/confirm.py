"""Offline paired holdout scoring. Never automatically replace the parent."""

import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from round4.measure import DOCS, group_rows, measure

R = Path("data/round4")


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(rows, parent, candidate):
    for p in [parent, candidate]:
        assert set(p) == {r["id"] for r in rows}
        for r in rows:
            for a, n in zip(p[r["id"]], r["sizes"], strict=True):
                assert (
                    len(a) == n
                    and all(0 <= v <= 1 for v in a)
                    and abs(sum(a) - 1) < 1e-5
                )
    buckets = defaultdict(list)
    for g in group_rows(rows):
        buckets[g[0]["kind"]].append([measure(g, p) for p in (parent, candidate)])
    rng = np.random.default_rng(9563)
    joint = np.zeros(10000)
    report = {}
    reasons = []
    for k, pairs in buckets.items():
        a = np.array([[p["score"] for p in row] for row in pairs])
        delta = a[:, 1] - a[:, 0]
        boot = delta[rng.integers(len(a), size=(len(joint), len(a)))].mean(1)
        weight = 0.10 if k in DOCS or k == "replay" else 0.15
        joint += weight * boot
        report[k] = dict(
            groups=len(a),
            weight=weight,
            interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            metrics={},
        )
        for field in pairs[0][0]:
            before, after = np.mean(
                [[p[field] for p in pair] for pair in pairs], axis=0
            )
            report[k]["metrics"][field] = [before, after, after - before]
            if (after - before) * (-1 if field == "confident_miss" else 1) < -1e-8:
                reasons.append(k + " " + field)
    assert abs(sum(v["weight"] for v in report.values()) - 1) < 1e-7
    lo, hi = np.quantile(joint, [0.025, 0.975])
    if lo <= 0:
        reasons.append("No clear gain on the local composite")
    return dict(
        sections=report,
        interval=[lo, hi],
        change=sum(v["weight"] * v["metrics"]["score"][2] for v in report.values()),
        blocks=reasons,
        decision="keep parent" if reasons else "eligible for independent review",
    )


def main():
    path = Path(sys.argv[1])
    key = R / "blind-key.gz"
    assert sha(key) == json.loads((R / "manifest.json").read_text())["sha256"][str(key)]
    rows = list(read(key))
    if "--self-test" in sys.argv:
        perfect = {
            r["id"]: [
                [float(j == y) for j in range(n)] for y, n in zip(r["y"], r["sizes"])
            ]
            for r in rows
        }
        assert evaluate(rows, perfect, perfect)["decision"] == "keep parent"
        shifted = {i: [v[1:] + v[:1] for v in ps] for i, ps in perfect.items()}
        assert evaluate(rows, shifted, perfect)["interval"][0] > 0
        assert evaluate(rows, perfect, shifted)["decision"] == "keep parent"
        print("Holdout fixtures passed")
        return
    selection = json.loads((path / "selection.json").read_text())
    if selection["selected"] == 0:
        print("Keep parent at dev selection")
        return

    def predictions(model):
        data = list(read(path / (model + ".jsonl")))
        assert len(data) == len(rows)
        return {d["id"]: d["p"] for d in data}

    report = evaluate(rows, predictions("parent"), predictions("candidate"))
    (path / "paired.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["decision"], report["change"], report["interval"], report["blocks"])


if __name__ == "__main__":
    main()
