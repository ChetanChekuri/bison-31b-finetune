"""One process per GPU. 'check' is disposable, 'train' resumes at optimizer boundaries."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from model import ALPHA, RANK, Reader, packs, rows
from safetensors import safe_open
from safetensors.torch import save_file
from torch import distributed as dist
from torch.nn import functional as F

rank = int(os.getenv("RANK", "0"))
world = int(os.getenv("WORLD_SIZE", "1"))


def log(*args):
    if not rank:
        print(*args, flush=True)


def atomic(path, writer):
    tmp = path.with_suffix(path.suffix + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def write_json(path, value):
    atomic(
        path,
        lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n"),
    )


def distributed_sum(t):
    if world > 1:
        dist.all_reduce(t)
    return t


def barrier():
    if world > 1:
        dist.barrier()


def running(deadline, device):
    flag = torch.tensor(int(time.time() < deadline - 180), device=device)
    if world > 1:
        dist.broadcast(flag, src=0)
    return bool(flag.item())


def save(model, opt, path, step, signature):
    if not rank:
        data = {
            "step": step,
            "signature": signature,
            "adapter": model.params(),
            "optimizer": opt.state_dict(),
        }
        atomic(path, lambda p: torch.save(data, p))
    barrier()


def restore(model, opt, path, signature):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        data["signature"] != signature
        or data["adapter"].keys() != model.params().keys()
    ):
        raise RuntimeError(
            "Resume requires the original data, code, settings and process count"
        )
    with torch.no_grad():
        for k, v in model.params().items():
            v.copy_(data["adapter"][k])
    opt.load_state_dict(data["optimizer"])
    return data["step"]


@torch.no_grad()
def evaluate(m, split, out):
    m.eval()
    data = rows(split)
    kinds = sorted({r["kind"] for r in data})
    result = torch.zeros(len(kinds), 4, device=m.head.device, dtype=torch.float64)
    batches = list(packs(data))
    for j in range(rank,len(batches)+rank,world):
        pack = batches[min(j,len(batches)-1)]
        z, y, _ = m(pack)
        if j >= len(batches):
            continue
        p = z.softmax(-1)
        stats = torch.stack(
            [
                torch.ones_like(y),
                z.argmax(-1) == y,
                F.cross_entropy(z, y, reduction="none"),
                (p - F.one_hot(y, 4)).square().sum(-1),
            ],
            1,
        )
        i = 0
        for r in pack:
            end = i + len(r["y"])
            result[kinds.index(r["kind"])] += stats[i:end].sum(0)
            i = end
    result = distributed_sum(result).cpu()
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite evaluation")

    def metrics(t):
        n, h, ce, b = t.tolist()
        return {"decisions": int(n), "accuracy": h / n, "nll": ce / n, "brier": b / n}

    report = {k: metrics(v) for k, v in zip(kinds, result)}
    report["all"] = metrics(result.sum(0))
    if not rank:
        write_json(out, report)
    log(out, report["all"])
    return report


@torch.no_grad()
def parity(m):
    m.eval()
    doc, extra = rows("sample")[:2]
    joint = m([doc, extra])[0].softmax(-1)
    singles = []
    for r in (doc, extra):
        for i in range(len(r["y"])):
            one = dict(
                r,
                parts=[r["parts"][0], r["parts"][i + 1]],
                y=r["y"][i : i + 1],
                sizes=r["sizes"][i : i + 1],
            )
            singles.append(m([one])[0].softmax(-1))
    separate = torch.cat(singles)
    diff = (joint - separate).abs().max().item()
    if not diff <= (1e-5 if m.tiny else 0.03):
        raise ValueError(f"Packed vs independent probabilities differ by {diff}")
    log("Largest probability difference", diff)
    return diff


def update(m, opt, group):
    m.train()
    opt.zero_grad(set_to_none=True)
    batch = group[rank] if rank < len(group) else group[0]
    denom = sum(r["w"] * len(r["y"]) for pack in group for r in pack)
    logits, y, w = m(batch)
    loss = (F.cross_entropy(logits, y, reduction="none") * w).sum() / denom
    if rank >= len(group):
        loss = loss * 0
    loss.backward()
    params = list(m.params().values())
    if world > 1:
        vec = distributed_sum(torch.cat([p.grad.flatten() for p in params]))
        for p, buf in zip(params, vec.split([p.numel() for p in params])):
            p.grad = buf.view_as(p)
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    return distributed_sum(loss.detach()).item(), norm.item()


def plan(num, tiny):
    for block in range(1, num + 1):
        data = rows("sample" if tiny else f"block-{block}")
        random.Random(4000 + block).shuffle(data)
        batches = list(packs(data))
        for i in range(0, len(batches), world):
            yield block, batches[i : i + world], i + world >= len(batches)


def tokens(group):
    return sum(r["n"] for batch in group for r in batch)


def run(a, device):
    seed = 135
    torch.manual_seed(seed)
    root = Path("cpu-test" if a.tiny else "run")
    root.mkdir(exist_ok=True)
    fp = hashlib.sha256(Path("SHA256SUMS").read_bytes()).hexdigest()
    sig = {
        "kit": fp,
        "rank": RANK,
        "alpha": ALPHA,
        "seed": seed,
        "world": world,
        "lr": 5e-5,
        "tiny": a.tiny,
    }
    if (
        a.action != "check"
        and json.loads((root / "checked.json").read_text())["signature"] != sig
    ):
        raise RuntimeError("Run check before training")
    m = Reader(device, a.tiny)
    opt = torch.optim.AdamW(m.params().values(), lr=sig["lr"], weight_decay=0.01)
    log(
        "Trainable parameters",
        sum(p.numel() for p in m.params().values()),
        "per replica",
    )
    if a.action == "check":
        if not rank:
            (root / "checked.json").unlink(missing_ok=True)
        error = parity(m)
        evaluate(m, "sample", root / "sample.json")
        evaluate(m, "dev", root / "baseline.json")
        # Stress the longest real row and distributed gradient path. Discard changes.
        longest = max(rows("block-4"), key=lambda r: r["n"])
        loss, norm = update(m, opt, [[longest]] * world)
        if not norm > 0:
            raise ValueError("Missing gradients")
        path = root / "probe.pt"
        save(m, opt, path, 1, sig)
        ref = next(iter(m.params().values())).detach().clone()
        with torch.no_grad():
            next(iter(m.params().values())).zero_()
        restored = restore(m, opt, path, sig)
        if restored != 1 or not torch.equal(ref, next(iter(m.params().values()))):
            raise ValueError("Checkpoint round trip failed")
        barrier()
        if not rank:
            path.unlink()
            write_json(
                root / "checked.json",
                {
                    "signature": sig,
                    "loss": loss,
                    "grad_norm": norm,
                    "max_prob_delta": error,
                },
            )
        log("Check passed. Temporary update discarded.")
        return
    if a.action == "eval" and a.adapter:
        file = root / f"adapter-{a.adapter}.safetensors"
        with safe_open(str(file), framework="pt", device="cpu") as f, torch.no_grad():
            if json.loads(f.metadata()["signature"]) != sig or set(f.keys()) != set(
                m.params()
            ):
                raise ValueError("Adapter configuration mismatch")
            for k, v in m.params().items():
                v.copy_(f.get_tensor(k))
        evaluate(m, "dev", root / f"dev-adapter-{a.adapter}.json")
        return
    checkpoint = root / "latest.pt"
    cursor = restore(m, opt, checkpoint, sig) if checkpoint.exists() else 0
    if a.action == "eval":
        if not checkpoint.exists():
            raise ValueError("No latest checkpoint")
        evaluate(m, "dev", root / f"dev-step-{cursor}.json")
        return
    steps = list(plan(a.through, a.tiny))
    if cursor > len(steps):
        raise ValueError("Choose a higher --through block")
    log("Starting after step", cursor, "of", len(steps))
    started = time.monotonic()
    seen = 0
    pending = sum(tokens(g) for _, g, _ in steps[cursor:])
    for i in range(cursor, len(steps)):
        block, group, end = steps[i]
        if not running(a.deadline, device) or (a.steps and i - cursor >= a.steps):
            if i > cursor:
                save(m, opt, checkpoint, i, sig)
            log(
                "Paused after",
                i,
                "steps. Reuse the same command to continue within budget.",
            )
            return
        loss, norm = update(m, opt, group)
        seen += tokens(group)
        if (i + 1) % 10 == 0 or end:
            save(m, opt, checkpoint, i + 1, sig)
        if i == cursor or (i + 1) % 5 == 0 or end:
            rate = seen / (time.monotonic() - started)
            log(
                f"block={block} step={i + 1}/{len(steps)} loss={loss:.4f} grad={norm:.3f} tok/s={rate:.0f} remaining_minutes~{(pending - seen) / rate / 60:.1f}"
            )
        if end:
            if not rank:
                atomic(
                    root / f"adapter-{block}.safetensors",
                    lambda path, block=block: save_file(
                        {k: v.detach().contiguous() for k, v in m.params().items()},
                        str(path),
                        metadata={"signature": json.dumps(sig), "block": str(block)},
                    ),
                )
            barrier()
            if running(a.deadline, device):
                evaluate(m, "dev", root / f"dev-{block}.json")
    log("Requested blocks complete. Retrieve outputs and destroy the rental when done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "train", "eval"])
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--through", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--adapter", type=int, choices=range(1, 5))
    a = parser.parse_args()
    if a.adapter and a.action != "eval":
        parser.error("--adapter requires eval")
    if a.steps < 0:
        parser.error("--steps must be nonnegative")
    a.deadline = float("inf") if a.tiny else int(Path(".deadline").read_text())
    if time.time() >= a.deadline - 180:
        raise SystemExit("Insufficient rental time")
    device = "cpu" if a.tiny else "cuda:" + os.getenv("LOCAL_RANK", "0")
    if not a.tiny:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo" if a.tiny else "nccl")
    try:
        run(a, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
