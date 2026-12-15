"""Evaluate the base and saved blocks on a separate development subset, no training."""

import json
import os
from pathlib import Path

import torch
from model import META, Reader
from safetensors import safe_open
from torch import distributed as dist
from train import evaluate, rank


@torch.no_grad()
def compare():
    dev = "cuda:" + os.environ["LOCAL_RANK"]
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl")
    try:
        report = json.loads(Path("run/checked.json").read_text())
        META["splits"]["extended"] = json.loads(
            Path("inputs/extended.json").read_text()
        )
        reader = Reader(dev).eval()
        for block in range(5):
            if block:
                with safe_open(
                    f"run/adapter-{block}.safetensors", framework="pt", device="cpu"
                ) as f:
                    if json.loads(f.metadata()["signature"]) != report[
                        "signature"
                    ] or set(f.keys()) != set(reader.params()):
                        raise ValueError("Unexpected adapter")
                    for key, weight in reader.params().items():
                        weight.copy_(f.get_tensor(key))
            evaluate(reader, "extended", Path(f"run/extended-{block}.json"))
        if not rank:
            print("Comparison complete")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    compare()
