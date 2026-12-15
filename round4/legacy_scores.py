"""Calculate paired comparisons on earlier suites after selection is final."""

import json
from pathlib import Path

import numpy as np

from challenge.score import ROOT, WEIGHTS, compare, load, read

D = Path("data/round4/results")


def followup(a, b):
    assert a.keys() == b.keys()
    rng = np.random.default_rng(42172)
    result = {}
    for k in ["all"] + sorted({v[0] for v in a}):
        ids = [i for i in a if i[0] == k or k == "all"]
        stats = result[k] = dict(groups=len(ids))
        for field in ["score", "accuracy"]:
            p, q = [np.array([x[i][field] for i in ids]) for x in (a, b)]
            delta = q - p
            stats[field] = [p.mean(), q.mean(), delta.mean()]
            if field == "score":
                stats["delta_95"] = np.quantile(
                    rng.choice(delta, (10000, len(ids))).mean(1), [0.025, 0.975]
                ).tolist()
    return result


def main():
    metrics = {}
    for name, folder in [("challenge", ROOT), ("followup", ROOT / "followup")]:
        labels = read(folder / "labels.jsonl.gz")
        paths = [D / f"{arm}-{name}.jsonl" for arm in ["r2", "r4"]]
        a, b = [load(labels, path) for path in paths]
        stats = (compare if name == "challenge" else followup)(a, b)
        metrics[name] = stats
        print(name)
        for k, v in stats.items():
            if name == "followup" or k in WEIGHTS or k == "internal":
                print(k, *[round(x, 4) for x in v["score"] + v["delta_95"]])
    (D / "legacy.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
