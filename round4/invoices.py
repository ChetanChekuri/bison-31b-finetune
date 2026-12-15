"""Post-selection invoice error counts for the private local report."""

import json
import re
from collections import Counter

from round4.confirm import R, read

root = R / "results"


def main():
    cases = {
        v["id"]: v
        for v in read(R / "audit.gz")
        if v["kind"] == "invoice" and v["split"] == "blind"
    }
    assert len(cases) == 40
    out = {}
    for model in ["parent", "candidate"]:
        misses = Counter()
        by_document = Counter()
        for row in read(root / (model + ".jsonl")):
            if row["id"] not in cases:
                continue
            bad = 0
            for v, p in zip(cases[row["id"]]["qs"], row["p"], strict=True):
                assert p.count(max(p)) == 1
                miss = int(v["y"] != p.index(max(p)))
                field = re.sub(r"\b[A-Z]{2}\b", "X", v["text"])
                misses[field] += miss
                bad += miss
            by_document[bad] += 1
        assert sum(by_document.values()) == 40 and len(misses) == 15
        out[model] = dict(misses=misses, errors_per_document=by_document)
    (root / "invoice-errors.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["candidate"], indent=2))


if __name__ == "__main__":
    main()
