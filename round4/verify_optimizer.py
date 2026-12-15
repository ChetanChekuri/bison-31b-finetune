"""Compare adapter and optimizer bytes without deserializing any pickle objects."""

import hashlib
import json
import pickletools
import struct
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def verify(folder):
    tensors = Counter()
    with (folder / "adapter-4.safetensors").open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        assert size < 1048576
        fields = json.loads(f.read(size))
        last = int(fields.pop("__metadata__")["step"])
        for v in fields.values():
            start, end = v["data_offsets"]
            f.seek(8 + size + start)
            tensors[hashlib.sha256(f.read(end - start)).digest()] += 1
    n = len(fields)
    with ZipFile(folder / "latest.pt") as z:
        assert (
            len(z.infolist()) == 4 * n + 6
            and sum(v.file_size for v in z.infolist()) < 360000000
        )
        assert z.read("latest/byteorder") == b"little"
        assert z.testzip() is None
        globals_used = {
            arg
            for op, arg, offset in pickletools.genops(z.read("latest/data.pkl"))
            if op.name == "GLOBAL"
        }
        assert globals_used == {
            "torch FloatStorage",
            "torch._utils _rebuild_tensor_v2",
            "torch._utils _rebuild_parameter",
            "collections OrderedDict",
        }
        for j in range(4 * n):
            raw = z.read("latest/data/" + str(j))
            a = np.frombuffer(raw, "<f4")
            assert np.isfinite(a).all()
            if j < n:
                key = hashlib.sha256(raw).digest()
                assert tensors[key] > 0
                tensors[key] -= 1
            elif (j - n) % 3 == 0:
                assert len(a) == 1 and a[0] == last
            elif (j - n) % 3 == 2:
                assert (a >= 0).all()
        assert not any(tensors.values())
    print(
        f"Optimizer archive verified. All {n} tensors match checkpoint 4. All step counters at {last}."
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
