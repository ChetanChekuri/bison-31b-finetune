"""Run locally. Choose no checkpoints here. Report the fixed candidate and baseline."""

import json, sys, gzip, hashlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "challenge"))
from score import read, load, compare, ROOT, WEIGHTS

R = Path("data/round2")


def evaluate(result):
    manifest = json.loads((R / "manifest.json").read_text())
    assert (
        hashlib.sha256((R / "confirm-key.gz").read_bytes()).hexdigest()
        == manifest["files"]["confirm-key.gz"]
    )
    selection = json.loads((result / "selection.json").read_text())
    dev = json.loads((result / "dev.json").read_text())
    assert len(dev) == 5 and selection["block"] == max(
        range(1, 5), key=lambda i: dev[i]["score"]
    )
    answer = {"selection": selection, "dev": [x["score"] for x in dev]}
    for name, p in [
        ("challenge", ROOT),
        ("followup", ROOT / "followup"),
        ("confirm", R),
    ]:
        labels = read(
            p / "labels.jsonl.gz" if name != "confirm" else p / "confirm-key.gz"
        )
        if name == "confirm":
            labels = [
                dict(x, group=x["id"], family="independent", decline=[-1])
                for x in labels
            ]
        assert len({x["id"] for x in labels}) == len(labels)
        base, model = [
            load(labels, result / (prefix + "-" + name + ".jsonl"))
            for prefix in ["base", "candidate"]
        ]
        if name == "challenge":
            answer[name] = compare(base, model)
            continue
        rng = np.random.default_rng(4189)
        report = {}
        for kind in sorted({x[0] for x in base}) + (
            ["all"] if name == "confirm" else []
        ):
            keys = sorted(k for k in base if k[0] == kind or kind == "all")
            report[kind] = v = {"groups": len(keys)}
            for metric in ["score", "accuracy", "brier", "confidence"]:
                a, b = [
                    np.array([x[key][metric] for key in keys]) for x in (base, model)
                ]
                v[metric] = [a.mean(), b.mean(), (b - a).mean()]
                if metric == "score":
                    v["delta_95"] = np.quantile(
                        rng.choice(b - a, size=(10000, len(keys))).mean(axis=1),
                        [0.025, 0.975],
                    ).tolist()
        answer[name] = report
    (result / "report.json").write_text(json.dumps(answer, indent=2, allow_nan=False))
    print("Block", selection["block"], "dev", answer["dev"])
    for section, keys in [
        ("confirm", ["all", "dispatch", "bundles", "cashflow", "retention"]),
        ("challenge", ["internal", *WEIGHTS]),
        ("followup", ["tools", "workplace", "reasoning"]),
    ]:
        for k in keys:
            v = answer[section][k]
            print(
                section,
                k,
                "score and interval",
                *[round(x, 3) for x in v["score"] + v["delta_95"]],
            )
    return answer


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "results")
