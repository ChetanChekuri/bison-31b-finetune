"""Offline check of Round 4 checkpoint identity, layout, and finite values."""

import argparse
import gzip
import hashlib
import json
import random
import struct
from pathlib import Path

import numpy as np

ROOT = Path("data/round4")
KIT = ROOT / "kit"
PARENT = ROOT.parent / "round2/results/adapter-4.safetensors"
PIN = "5a52e7d51a9846d92118f3c29009073ab660ce1662dcfc67070b725132fc00cd"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse(path):
    with path.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        assert 0 < size < 1048576
        header = json.loads(stream.read(size))
        meta = header.pop("__metadata__")
        pos = 0
        for field in sorted(header.values(), key=lambda f: f["data_offsets"][0]):
            start, end = field["data_offsets"]
            assert start == pos and field["dtype"] == "F32"
            assert (
                end - start == 4 * np.prod(field["shape"])
                and 0 < end - start < 32 * 1024**2
            )
            data = stream.read(end - start)
            assert (
                len(data) == end - start
                and np.isfinite(np.frombuffer(data, "<f4")).all()
            )
            pos = end
        assert not stream.read(1)
    return meta, {k: v["shape"] for k, v in header.items()}


def schedule(tiny):
    groups = {}
    seen = {}
    tokens = 0
    with gzip.open(KIT / "inputs/train.gz") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["group"]
            used = seen.setdefault(row["kind"], set())
            if tiny and len(used) >= 4 and key not in used:
                continue
            used.add(key)
            groups[key] = groups.get(key, 0) + row["n"]
            tokens += row["n"]
    sizes = list(groups.values())
    random.Random(9024).shuffle(sizes)
    count, length = 1, 0
    for n in sizes:
        assert 0 < n <= 2176
        if length + n > 2176:
            count += 1
            length = 0
        length += n
    steps = (count + 1) // 2
    return tokens, [round(steps * j / 4) for j in range(1, 5)]


def verify(folder, tiny=False):
    assert digest(PARENT) == PIN
    shapes = (
        parse(PARENT)[1] if not tiny else parse(folder / "adapter-1.safetensors")[1]
    )
    assert len(shapes) == (8 if tiny else 240)
    selection = json.loads((folder / "selection.json").read_text())
    tokens, boundaries = schedule(tiny)
    assert selection["tokens"] == tokens and selection["steps"] == boundaries
    utilities = selection["utility"]
    assert len(utilities) == 5 and np.isfinite(utilities).all() and utilities[0] == 0
    assert selection["selected"] == int(np.argmax(utilities))
    assert len(json.loads((folder / "dev.json").read_text())) == 5
    sig = dict(
        kit=digest(KIT / "SUMS"),
        parent=PIN,
        rank=16,
        alpha=32,
        lr=5e-6,
        seed=71813,
        tiny=tiny,
        control=False,
        steps=boundaries[-1],
    )
    hashes = set()
    for i, step in enumerate(boundaries, 1):
        path = folder / f"adapter-{i}.safetensors"
        meta, layout = parse(path)
        assert (
            layout == shapes and int(meta["step"]) == step and int(meta["block"]) == i
        )
        assert json.loads(meta["signature"]) == sig
        hashes.add(digest(path))
    assert len(hashes) == 4 and (folder / "latest.pt").stat().st_size > 0
    print(
        "Verified all four adapter files, steps",
        boundaries,
        "tokens",
        tokens,
        "tiny",
        tiny,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    verify(args.folder, args.tiny)
