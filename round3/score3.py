"""Conservative promotion rule. Scores come from fixed labels kept off the rental."""

import json, sys, hashlib
from pathlib import Path
import numpy as np
from check import verify, R, D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "challenge"))
from score import load, read, compare, ROOT

out = R / "results"
old = R.parent / "round2"
keys = {
    "hold": R / "hold-key.gz",
    "confirm": old / "confirm-key.gz",
    "challenge": ROOT / "labels.jsonl.gz",
    "followup": ROOT / "followup/labels.jsonl.gz",
    "transfer": old / "transfer-key.gz",
}


def diff(a, b):
    rng = np.random.default_rng(42172)
    report = {}
    for k in ["all"] + sorted({key[0] for key in a}):
        ids = [key for key in a if key[0] == k or k == "all"]
        v = report[k] = {"n": len(ids)}
        for metric in a[ids[0]]:
            if not all(metric in a[key] for key in ids):
                continue
            left, right = [np.array([r[key][metric] for key in ids]) for r in [a, b]]
            delta = right - left
            v[metric] = [left.mean(), right.mean(), delta.mean()]
            if metric == "score":
                v["delta_95"] = np.quantile(
                    rng.choice(delta, (10000, len(ids))).mean(1), [0.025, 0.975]
                ).tolist()
    return report


def parent_file(name):
    if name == "hold":
        return out / "parent-hold.jsonl"
    return old / "results" / ("candidate-" + name + ".jsonl")


def validate_parent(name):
    if name == "hold":
        return
    check = read(out / f"parent-check-{name}.jsonl")
    original = read(parent_file(name))
    assert len(check) == 16 and check == original[:16], name


def evaluate():
    verify()
    metrics = {}
    for name, key in keys.items():
        validate_parent(name)
        labels = read(key)
        if name in ["confirm", "hold"]:
            labels = [
                dict(x, group=x["id"], family="independent", decline=[-1])
                for x in labels
            ]
        a, b = [
            load(labels, p)
            for p in (parent_file(name), out / f"candidate-{name}.jsonl")
        ]
        metrics[name] = compare(a, b) if name == "challenge" else diff(a, b)
    return metrics


def regression(metrics):
    # Any observed deterioration blocks promotion even if statistically inconclusive.
    flags = []
    for suite, row in metrics.items():
        for task, v in row.items():
            for metric in [
                "score",
                "accuracy",
                "field_accuracy",
                "both_correct",
                "all_correct",
                "stable",
                "within_5pp",
                "answered_correctly",
                "brier",
                "confident_miss",
            ]:
                if metric not in v:
                    continue
                delta = v[metric][2]
                if (-delta if metric in ("brier", "confident_miss") else delta) < -1e-8:
                    flags.append((suite, task, metric, delta))
    return flags


def main():
    m = evaluate()
    flags = regression(m)
    promote = not flags and m["hold"]["all"]["delta_95"][0] > 0
    rep = dict(metrics=m, regressions=flags, promote=promote)
    (out / "score3.json").write_text(json.dumps(rep, indent=2, allow_nan=False))
    for name, rows in m.items():
        for task, v in rows.items():
            print(
                name,
                task,
                *[round(x, 3) for x in v["score"] + v["delta_95"]],
                *[round(x, 4) for x in v.get("accuracy", [])],
            )
    print("promote", promote, "guard failures", len(flags))


if __name__ == "__main__":
    main()
