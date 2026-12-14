"""Check model compatibility before transferring any weights."""

import hashlib
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from model import structure

REV = "bf8350b2c59eb6c36e95d02a2af870aec18724a7"
FILES = {
    "model-00001-of-00002.safetensors": (
        49989076892,
        "55b01d0ec3e7e36547a32544d013ece6ff0cf4447be0f2444ad46452422fc5e7",
    ),
    "model-00002-of-00002.safetensors": (
        15375833844,
        "1d9f8e96e15b50c160a3f5dc69d40daf579ced5c62b628a6c7328b808f40bb62",
    ),
}


def main():
    _, index = structure()
    if set(index.values()) != set(FILES):
        raise ValueError("Model shard list changed")
    if sys.argv[1:] == ["--offline"]:
        print("Text keys and shard list passed")
        return
    folder = Path("weights")
    folder.mkdir(exist_ok=True)
    required = sum(
        size for name, (size, _) in FILES.items() if not (folder / name).is_file()
    )
    if shutil.disk_usage(folder).free < required + 15_000_000_000:
        raise SystemExit("Need space for weights and 15 GB spare")
    if not torch.cuda.is_available() or not torch.distributed.is_nccl_available():
        raise SystemExit("CUDA PyTorch and NCCL required")
    for i in range(4):
        with torch.cuda.device(i):
            if (
                torch.cuda.mem_get_info()[0] < 100_000_000_000
                or not torch.cuda.is_bf16_supported()
            ):
                raise SystemExit(
                    f"Expected four large, free BF16 GPUs. Check device {i}"
                )
            print(i, torch.cuda.get_device_name(i), flush=True)
    for name, (size, digest) in FILES.items():
        p = folder / name
        if not p.exists():
            hf_hub_download(
                "baselabs/bison-1", name, revision=REV, local_dir=folder, token=False
            )
        print("Checking", name, flush=True)
        with p.open("rb") as f:
            if (
                p.stat().st_size != size
                or hashlib.file_digest(f, "sha256").hexdigest() != digest
            ):
                raise ValueError(
                    f"Bad shard {p}. Check bandwidth budget before replacing it."
                )
    Path(".verified").write_text(REV)


if __name__ == "__main__":
    main()
