from collections import Counter, defaultdict
import json, gzip, hashlib
from pathlib import Path

R = Path("data/round3")
D = R / "kit/inputs"


def read(p):
    with gzip.open(p) as f:
        return [json.loads(l) for l in f]


def verify():
    for f, h in json.loads((R / "manifest.json").read_text())["hashes"].items():
        p = D / f if (D / f).exists() else R / f
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    seen = set()
    for key in ("hold", "challenge", "followup", "confirm", "transfer", "guard"):
        for x in read(D / (key + ".gz")):
            if key != "guard":
                assert not any(x["y"])
            seen.add(tuple(x["parts"][0]))
    audit = read(R / "audit.gz")
    for k in ("pool", "replay", "dev"):
        pairs = defaultdict(list)
        for x in read(D / (k + ".gz")):
            state = tuple(x["parts"][0])
            assert state not in seen
            seen.add(state)
            assert x["n"] == sum(map(len, x["parts"])) <= 2176
            source = audit[x["id"]]
            assert source["split"] == k and x["y"] == [q[2] for q in source["qs"]]
            assert all(0 <= y < n <= 4 for y, n in zip(x["y"], x["sizes"], strict=True))
            pairs[x["group"]].append(source)
        if k != "replay":
            for a, b in pairs.values():
                assert [q[:2] for q in a["qs"]] == [q[:2] for q in b["qs"]] and a[
                    "qs"
                ] != b["qs"]
    print("Inputs verified")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checkpoints(target, tiny=False):
    import torch
    from safetensors import safe_open

    ck = torch.load(target / "latest.pt", map_location="cpu", weights_only=True)
    sig = ck["signature"]
    assert (
        sig["kit"] == sha(R / "kit/SUMS")
        and sig["tiny"] == tiny
        and sig["experiment"] == "r3"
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

    assert sig["parent"] == sha(R.parent / "round2/results/adapter-4.safetensors")
    assert sig["selection"] == sha(target / "sample.json")


if __name__ == "__main__":
    import sys

    verify()
    if len(sys.argv) > 1:
        checkpoints(Path(sys.argv[1]), "--tiny" in sys.argv)
