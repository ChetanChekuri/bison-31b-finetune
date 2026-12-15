"""Check reports with known probabilities. No synthetic outputs go into production results."""

import json, tempfile
from pathlib import Path

if __name__ == "__main__":
    from evaluate import R, ROOT, read, evaluate

    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        (d / "dev.json").write_text(
            json.dumps([dict(score=x) for x in [25, 35, 45, 32, 40]])
        )
        (d / "selection.json").write_text(json.dumps(dict(block=2)))
        for suite, key in [
            ("challenge", ROOT / "labels.jsonl.gz"),
            ("followup", ROOT / "followup/labels.jsonl.gz"),
            ("confirm", R / "confirm-key.gz"),
        ]:
            items = read(key)
            for name in ["base", "candidate"]:
                with (d / (name + "-" + suite + ".jsonl")).open("w") as f:
                    for x in items:
                        scores = [
                            [
                                float(k == y) if name == "candidate" else 1 / n
                                for k in range(n)
                            ]
                            for y, n in zip(x["y"], x["sizes"], strict=True)
                        ]
                        print(json.dumps(dict(id=x["id"], p=scores)), file=f)
        result = evaluate(d)
        for key in ["challenge", "confirm", "followup"]:
            for section in result[key].values():
                assert section["score"][1] == 100
        assert result["confirm"]["all"]["delta_95"][0] > 0
        print("Reference comparison passed.")
