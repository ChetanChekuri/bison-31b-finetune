"""Verify the private inputs and adapter checkpoints locally."""

import json, sys, gzip, hashlib, math
from pathlib import Path
from collections import Counter

R = Path("data/round2")


def read(p):
    with gzip.open(p) as f:
        return [json.loads(l) for l in f]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs():
    meta = json.loads((R / "manifest.json").read_text())
    records = {x["id"]: x for x in read(R / "audit.gz")}
    heldout = {x["id"]: x for x in read(R / "confirm-key.gz")}
    for name, digest in meta["files"].items():
        assert digest == sha(
            (R if name in ["audit.gz", "confirm-key.gz"] else R / "kit/inputs") / name
        )
    prior = set()
    for name in ("challenge", "challenge/followup"):
        for x in read(Path("data") / name / "questions.jsonl.gz"):
            prior.add(tuple(x["parts"][0]))
            assert not any(x["y"])
    used = set()
    for split in ("dev", "confirm", "train"):
        rows = read(R / "kit/inputs" / (split + ".gz"))
        assert sum(x["n"] for x in rows) == meta["splits"][split]["tokens"]
        for x in rows:
            k = x["id"]
            doc = records[k]
            assert doc["split"] == split and x["n"] == sum(map(len, x["parts"])) <= 2048
            pre = tuple(x["parts"][0])
            assert pre not in used | prior
            used.add(pre)
            if split == "confirm":
                assert not any(x["y"])
            targets = (heldout[k] if split == "confirm" else x)["y"]
            for (text, opts, y), target, n in zip(
                doc["qs"], targets, x["sizes"], strict=True
            ):
                assert 0 <= y == target < n and len(set(opts)) == n
        if split == "train":
            assert (
                sum(x["n"] for x in rows if x["kind"] == "replay")
                / sum(x["n"] for x in rows)
                >= 0.15
            )
    assert len(used) == len(records)
    print("Verified inputs, private keys, replay and split separation.")


def checkpoints(target, tiny=False):
    import torch
    from safetensors import safe_open

    ck = torch.load(target / "latest.pt", map_location="cpu", weights_only=True)
    sig = ck["signature"]
    assert (
        sig["kit"] == sha(R / "kit/SUMS")
        and sig["tiny"] == tiny
        and sig["experiment"] == "fresh-r2"
    )
    sel = json.loads((target / "selection.json").read_text())
    assert ck["step"] == sig["steps"] == sel["steps"][-1] and ck["block"] == 4
    assert len(ck["optimizer"]["state"]) == len(ck["adapter"]) == (8 if tiny else 240)
    for state in ck["optimizer"]["state"].values():
        assert int(state["step"]) == ck["step"]
        assert all(torch.isfinite(t).all() for t in state.values())
    for n in range(1, 5):
        with safe_open(str(target / f"adapter-{n}.safetensors"), framework="pt") as f:
            assert (
                set(f.keys()) == ck["adapter"].keys()
                and int(f.metadata()["block"]) == n
            )
            assert (
                int(f.metadata()["step"]) == sel["steps"][n - 1]
                and json.loads(f.metadata()["signature"]) == sig
            )
            for k in f.keys():
                v = f.get_tensor(k)
                assert torch.isfinite(v).all()
                if n == 4:
                    assert torch.equal(v, ck["adapter"][k])
    print("All four adapters and final optimizer verified at step", ck["step"])


if __name__ == "__main__":
    inputs()
    if len(sys.argv) > 1:
        checkpoints(Path(sys.argv[1]), "--tiny" in sys.argv)
