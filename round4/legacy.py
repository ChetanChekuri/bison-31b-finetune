"""Repeat the original challenge and harder follow-up in inference mode only."""

import gzip
import json
from pathlib import Path

from run import device, predict, root, sha, torch
from train4 import Reader, restore

assert device == "cuda"
sel = json.loads((root / "selection.json").read_text())
assert sel["selected"] == 4 and sel["tokens"] == 603414
m = Reader(device)
m.head = m.head[:4].contiguous()
assert (
    sha("parent.safetensors")
    == "5a52e7d51a9846d92118f3c29009073ab660ce1662dcfc67070b725132fc00cd"
)
with torch.no_grad():
    for name, file in (
        ("r2", "parent.safetensors"),
        ("r4", root / "adapter-4.safetensors"),
    ):
        restore(m, file)
        for test in ["challenge", "followup"]:
            with gzip.open(Path("legacy") / (test + ".gz")) as f:
                rows = [json.loads(line) for line in f]
            assert all(not any(x["y"]) and max(x["sizes"]) <= 4 for x in rows)
            predict(m, rows, f"{name}-{test}.jsonl")
print("Complete")
