"""Local grouped metrics for the fixed internal diagnostic. No model required."""

import gzip, hashlib, json, sys, math
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path("data/challenge")
WEIGHTS = dict(
    document=0.30,
    workplace=0.15,
    knowledge=0.15,
    reasoning=0.15,
    symmetry=0.15,
    tools=0.10,
)


def read(p):
    with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as f:
        return [json.loads(l) for l in f]


def score(y, p):
    return 50 * (1 + 2 * p * y - p * p)


def metrics(rows):
    kind = rows[0][0]["kind"]
    if kind == "symmetry":
        assert len(rows) == 4
        mapped = []
        hits = []
        for r, ps in rows:
            p = np.asarray(ps[0])[np.argsort(r["remap"])]
            mapped.append(p)
            hits.append(float(p.argmax() == r["remap"][r["y"][0]]))
        a = np.array(mapped)
        stable = len(set(a.argmax(1))) == 1
        spread = float(np.ptp(a, axis=0).max())
        return dict(
            score=100 * stable * max(0.0, 1 - 2 * float(np.ptp(a.max(1)))),
            stable=float(stable),
            within_5pp=float(stable and spread <= 0.05),
            accuracy=float(np.mean(hits)),
            all_correct=min(hits),
        )
    decisions = []
    for r, ps in rows:
        hits = []
        confidence = []
        abstained = []
        for y, p, d in zip(r["y"], ps, r["decline"], strict=True):
            top = max(v for j, v in enumerate(p) if j != d)
            winners = [j for j, v in enumerate(p) if v == top and j != d]
            hits.append(float(y in winners) / len(winners))
            confidence.append(top)
            abstained.append(float(d >= 0 and p[d] >= top))
        hit = math.prod(hits)
        prob = math.prod(confidence)
        record = dict(
            score=score(hit, prob),
            accuracy=hit,
            confidence=prob,
            brier=hit * (1 - prob) ** 2 + (1 - hit) * prob**2,
            confident_miss=(1 - hit) * float(prob >= 0.90),
        )
        if kind == "document":
            assert len(hits) == 15
            record["field_accuracy"] = float(np.mean(hits))
        if kind in ("knowledge", "reasoning"):
            record.update(
                decline=abstained[0], answered_correctly=hit * (1 - abstained[0])
            )
        decisions.append(record)
    result = {k: float(np.mean([x[k] for x in decisions])) for k in decisions[0]}
    if kind in ("tools", "workplace"):
        assert len(rows) == 2
        result["both_correct"] = math.prod(m["accuracy"] for m in decisions)
    return result


def load(labels, path):
    data = read(path)
    preds = {d["id"]: d["p"] for d in data}
    assert len(data) == len(preds) == len(labels)
    groups = defaultdict(list)
    for r in labels:
        ps = preds[r["id"]]
        for p, n in zip(ps, r["sizes"], strict=True):
            assert (
                len(p) == n and all(0 <= v <= 1 for v in p) and abs(sum(p) - 1) < 1e-5
            )
        groups[(r["kind"], r["family"], r["group"])].append((r, ps))
    return {key: metrics(rows) for key, rows in groups.items()}


def compare(base, adapt):
    assert base.keys() == adapt.keys()
    rng = np.random.default_rng(19477)
    delta = np.zeros(10000)
    report = {}
    weighted = [0.0, 0.0]
    for section in list(WEIGHTS) + sorted(
        {k[1] for k in base if k[0] in ["document", "reasoning", "knowledge"]}
    ):
        keys = sorted(k for k in base if section in k[:2])
        assert keys
        result = {"groups": len(keys)}
        for metric in base[keys[0]]:
            a, b = [np.array([r[k][metric] for k in keys]) for r in (base, adapt)]
            d = b - a
            result[metric] = [float(a.mean()), float(b.mean()), float(d.mean())]
            if metric == "score":
                boot = d[rng.integers(len(d), size=(len(delta), len(d)))].mean(1)
                result["delta_95"] = np.quantile(boot, [0.025, 0.975]).tolist()
                if section in WEIGHTS:
                    delta += boot * WEIGHTS[section]
                    for j in [0, 1]:
                        weighted[j] += WEIGHTS[section] * result[metric][j]
        report[section] = result
    report["internal"] = {
        "score": weighted + [weighted[1] - weighted[0]],
        "delta_95": np.quantile(delta, [0.025, 0.975]).tolist(),
    }
    return report


def main():
    for name, h in json.loads((ROOT / "manifest.json").read_text())["files"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == h, name
    labels = read(ROOT / "labels.jsonl.gz")
    results = [load(labels, ROOT / ("single-" + n + ".jsonl")) for n in ("base", "block4")]
    report = compare(*results)
    (ROOT / "scores.json").write_text(json.dumps(report, indent=2))
    for name, v in report.items():
        print(
            name,
            *(round(x, 3) for x in v["score"] + v["delta_95"]),
            [round(x, 4) for x in v.get("accuracy", [])],
        )


if __name__ == "__main__":
    main()
