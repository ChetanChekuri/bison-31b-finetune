"""Export the exact batch order as private human-readable and tokenized records."""

from check import read, verify, R, D, sha
from collections import defaultdict, Counter
from pathlib import Path
import json, gzip


def save(p, rows):
    with gzip.GzipFile(filename=str(p), mode="wb", mtime=0) as f:
        for x in rows:
            f.write((json.dumps(x, ensure_ascii=False) + "\n").encode())


def export():
    verify()
    stats = json.loads((R / "results/sample.json").read_text())
    available = {
        row["id"]: row for k in ["pool", "replay"] for row in read(D / (k + ".gz"))
    }
    audit = read(R / "audit.gz")
    selected = stats["ids"]
    assert len(set(selected)) == len(selected)
    rows = [available[i] for i in selected]
    examples = []
    pairs = defaultdict(list)
    cnt = Counter()
    dec = Counter()
    tokens = Counter()
    positions = Counter()
    for t in rows:
        a = audit[t["id"]]
        k = a["kind"]
        cnt[k] += 1
        tokens[k] += t["n"]
        dec[k] += len(t["y"])
        t["w"] = (0.55 if k == "replay" else 1.0) / len(t["y"]) ** 0.5
        if k != "replay":
            pairs[a["group"]].append(a)
        req = dict(state=a["state"], questions={})
        targets = {}
        for i, (text, opts, y) in enumerate(a["qs"]):
            req["questions"][f"q{i}"] = dict(
                type="choice",
                instructions=text,
                criteria={f"c{j}": o for j, o in enumerate(opts)},
            )
            targets[f"q{i}"] = f"c{y}"
            positions[f"{len(opts)}:{y}"] += 1
        examples.append(
            dict(
                id=t["id"],
                group=t["group"],
                kind=k,
                request=req,
                targets=targets,
                weight=t["w"],
            )
        )
    assert all(len(v) == 2 for v in pairs.values())
    assert (
        sum(tokens.values()) == stats["tokens"] and dict(tokens) == stats["token_mix"]
    )
    assert 0.15 <= tokens["replay"] / stats["tokens"] < 0.16
    save(R / "selected.jsonl.gz", examples)
    save(R / "selected.tokens.gz", rows)
    assert read(R / "selected.tokens.gz") == rows
    saved = sum((len(t["y"]) - 1) * len(t["parts"][0]) for t in rows)
    flips = sum(
        y1 != y2
        for a, b in pairs.values()
        for (_, _, y1), (_, _, y2) in zip(a["qs"], b["qs"], strict=True)
    )
    manifest = dict(
        rows=len(rows),
        decisions=sum(dec.values()),
        tokens=sum(tokens.values()),
        per_family=dict(rows=cnt, decisions=dec, tokens=tokens),
        answer_positions=positions,
        paired_changes=flips,
        prefix_tokens_saved=saved,
        unique_pairs=len(pairs),
        sha256={
            f: sha(R / f)
            for f in ("selected.jsonl.gz", "selected.tokens.gz", "results/sample.json")
        },
    )
    (R / "selected.json").write_text(json.dumps(manifest, indent=2))
    print(manifest)


if __name__ == "__main__":
    export()
