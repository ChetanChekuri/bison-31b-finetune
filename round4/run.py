"""Fresh Bison LoRA. Selection is based exclusively on the development split."""

import gzip, hashlib, json, math, os, random, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from model import Reader, packs

tiny = "--tiny" in sys.argv
device = "cpu" if tiny else "cuda"
root = Path("tiny" if tiny else "run")
root.mkdir(exist_ok=True)


def read(name):
    with gzip.open("inputs/" + name + ".gz") as f:
        return [json.loads(line) for line in f]


def atomic(name, fn):
    dest = root / name
    tmp = dest.with_suffix(".tmp")
    fn(tmp)
    os.replace(tmp, dest)


def write(name, obj):
    atomic(name, lambda p: p.write_text(json.dumps(obj, allow_nan=False, indent=2)))


def log(*args):
    print(*args, flush=True)


def checktime():
    if not tiny and time.time() > int(Path("deadline").read_text()) - 60:
        raise SystemExit("Budget cutoff")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def score_one(z, y):
    prob, pick = z.softmax(-1).max(-1)
    hit = (pick == y).float()
    conf = prob.prod()
    all_right = hit.prod()
    return torch.stack(
        [50 * (1 + 2 * conf * all_right - conf**2), hit.mean(), all_right, conf]
    )


@torch.no_grad()
def dev(m, rows):
    m.eval()
    stats = {}
    for row in rows:
        z, y, _ = m([row])
        stats.setdefault(row["kind"], []).append(score_one(z, y))
    vals = {k: torch.stack(v).mean(0).tolist() for k, v in stats.items()}
    # Equal weight per family. Joint score on multi-field requests.
    overall = sum(x[0] for x in vals.values()) / len(vals)
    assert math.isfinite(overall)
    return dict(score=overall, sections=vals)


@torch.no_grad()
def predict(m, rows, file):
    m.eval()

    def writer(path):
        with path.open("w") as f:
            for j, r in enumerate(rows):
                if j % 100 == 0:
                    log(file, j, len(rows))
                    checktime()
                    f.flush()
                z = m([r])[0].float().softmax(-1).cpu()
                ps = [z[k, :n].tolist() for k, n in enumerate(r["sizes"])]
                f.write(json.dumps({"id": r["id"], "p": ps}, allow_nan=False) + "\n")

    atomic(file, writer)


def save(m, opt, step, block, sig):
    data = dict(
        step=step,
        block=block,
        signature=sig,
        adapter=m.params(),
        optimizer=opt.state_dict(),
    )
    atomic("latest.pt", lambda p: torch.save(data, p))
    if block:
        atomic(
            f"adapter-{block}.safetensors",
            lambda p: save_file(
                {k: v.detach().contiguous() for k, v in m.params().items()},
                str(p),
                metadata={
                    "signature": json.dumps(sig),
                    "block": str(block),
                    "step": str(step),
                },
            ),
        )
