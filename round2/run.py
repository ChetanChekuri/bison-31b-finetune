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


def objective(z, y, w, reference):
    # Anchor to base probabilities. Do not multiply padded -inf logits by zero.
    lp = z.float().log_softmax(-1)
    p = lp.exp()
    target = F.one_hot(y, 4).float()
    brier = (p - target).square().sum(-1)
    ce = F.cross_entropy(z.float(), y, reduction="none")
    kl = (
        reference
        * ((reference.clamp_min(1e-25)).log() - lp.masked_fill(~torch.isfinite(lp), 0))
    ).sum(-1)
    loss = 0.38 * ce + 0.62 * brier + 0.45 * kl
    return (loss * w).sum()


def run():
    checktime()
    torch.manual_seed(645)
    train = read("train")
    validation = read("dev")
    tests = {
        "confirm": read("confirm"),
        "challenge": read("challenge"),
        "followup": read("followup"),
    }
    if tiny:
        train = train[:64]
        validation = validation[:5]
        tests = {k: v[:2] for k, v in tests.items()}
    batches = list(packs(train))
    groups = [batches[i : i + 2] for i in range(0, len(batches), 2)]
    ends = [round(len(groups) * j / 4) for j in (1, 2, 3, 4)]
    assert len(set(ends)) == 4
    signature = {
        "kit": sha("SUMS"),
        "rank": 16,
        "alpha": 32,
        "lr": 1.6e-5,
        "seed": 645,
        "world": 1,
        "tiny": tiny,
        "experiment": "fresh-r2",
        "steps": len(groups),
    }
    m = Reader(device, tiny)
    opt = torch.optim.AdamW(m.params().values(), lr=signature["lr"], weight_decay=0.01)
    assert not any(
        torch.count_nonzero(v).item() for k, v in m.params().items() if k.endswith(".b")
    )
    log("fresh", signature, "boundaries", ends)
    checkpoint = root / "latest.pt"
    state = None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature or set(state["adapter"]) != set(m.params()):
            raise ValueError(
                "Resume requires matching original configuration and training kit"
            )
        assert 0 < state["step"] <= len(groups)
    cursor = state["step"] if state else 0
    history = [dev(m, validation)]
    # Re-evaluate earlier checkpoints if interrupted after saving but before validation.
    if state:
        saved = (
            json.loads((root / "dev.json").read_text())
            if (root / "dev.json").exists()
            else []
        )
        for n, end in enumerate(ends, 1):
            if end > cursor:
                break
            if end == cursor and not (root / f"adapter-{n}.safetensors").exists():
                atomic(
                    f"adapter-{n}.safetensors",
                    lambda p: save_file(
                        state["adapter"],
                        str(p),
                        metadata={
                            "signature": json.dumps(signature),
                            "block": str(n),
                            "step": str(end),
                        },
                    ),
                )
            if not (root / f"adapter-{n}.safetensors").exists():
                raise ValueError("Restore all past adapters to resume")
            if len(saved) > n:
                history.append(saved[n])
            else:
                history.append(None)
        log("resuming after", cursor)

    write("dev.json", history)
    log("base dev", history[0]["score"])
    if not state or not (root / "base-confirm.jsonl").exists():
        predict(m, tests["confirm"], "base-confirm.jsonl")
    # Same frozen comparison inputs and hardware, independent of checkpoint selection.
    for name in ("challenge", "followup"):
        if not state or not (root / ("base-" + name + ".jsonl")).exists():
            predict(m, tests[name], "base-" + name + ".jsonl")
    refs = []
    m.eval()
    with torch.no_grad():
        for idx, b in enumerate(batches):
            if idx % 30 == 0:
                log("reference", idx, len(batches))
                checktime()
            refs.append(
                None if idx < 2 * cursor else m(b)[0].float().softmax(-1).detach()
            )
    if state:
        with torch.no_grad():
            for n, report in enumerate(history):
                if report is not None:
                    continue
                weights = load_file(str(root / f"adapter-{n}.safetensors"))
                for k, v in m.params().items():
                    v.copy_(weights[k])
                history[n] = dev(m, validation)
            for k, v in m.params().items():
                v.copy_(state["adapter"][k])
        opt.load_state_dict(state["optimizer"])
        write("dev.json", history)
    pos = 0
    started = time.monotonic()
    tokens = 0
    for step, group in enumerate(groups, 1):
        checktime()
        if step <= cursor:
            pos += len(group)
            tokens += sum(row["n"] for b in group for row in b)
            continue
        progress = step / len(groups)
        lr = (
            signature["lr"]
            * min(1, step / 8)
            * (0.3 + 0.7 * (1 + math.cos(math.pi * progress)) / 2)
        )
        opt.param_groups[0]["lr"] = lr
        m.train()
        opt.zero_grad(set_to_none=True)
        # Avoid giving a 15-field document 15 times the weight of an individual item.
        for batch in group:
            for row in batch:
                row["w"] = 1 / math.sqrt(len(row["y"]))
        denom = sum(len(row["y"]) * row["w"] for b in group for row in b)
        value = 0
        for batch in group:
            z, y, w = m(batch)
            loss = objective(z, y, w, refs[pos]) / denom
            loss.backward()
            value += loss.detach().item()
            pos += 1
            tokens += sum(r["n"] for r in batch)
        grad = torch.nn.utils.clip_grad_norm_(
            m.params().values(), 0.5, error_if_nonfinite=True
        )
        assert math.isfinite(value) and (step > 1 or grad > 0)
        opt.step()
        block = ends.index(step) + 1 if step in ends else 0
        if block or step % 10 == 0:
            save(m, opt, step, block, signature)
        if tiny and step == 2 and "--interrupt-test" in sys.argv:
            return
        if block or step % 5 == 0 or step == 1:
            log(
                "step",
                step,
                "/",
                len(groups),
                "loss",
                round(value, 5),
                "grad",
                round(grad.item(), 3),
                "tok/s",
                round(tokens / (time.monotonic() - started)),
            )
        if block:
            score = dev(m, validation)
            history.append(score)
            write("dev.json", history)
            log("dev", block, score["score"])
    assert len(history) == 5 and pos == len(refs)
    best = max(range(1, 5), key=lambda k: history[k]["score"])
    write(
        "selection.json",
        dict(
            block=best,
            dev_delta=history[best]["score"] - history[0]["score"],
            steps=ends,
            tokens=tokens,
        ),
    )
    weights = load_file(str(root / f"adapter-{best}.safetensors"))
    assert weights.keys() == m.params().keys()
    with torch.no_grad():
        for k, v in m.params().items():
            v.copy_(weights[k])
    log("selected", best)
    for name, rows in tests.items():
        predict(m, rows, "candidate-" + name + ".jsonl")
    log("complete")


if __name__ == "__main__":
    run()
