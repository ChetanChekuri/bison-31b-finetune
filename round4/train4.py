"""One pass. Keep whole semantic groups in each pack. No blind keys required."""

import math
import random
import sys
import time
from collections import Counter

from measure import DOCS, group_rows, summary
from run import (
    Reader,
    checktime,
    device,
    load_file,
    log,
    predict,
    read,
    root,
    save,
    sha,
    tiny,
    torch,
    write,
)

PARENT = "5a52e7d51a9846d92118f3c29009073ab660ce1662dcfc67070b725132fc00cd"
control = "--control" in sys.argv


def pack(groups):
    b = []
    n = 0
    for g in groups:
        cost = sum(x["n"] for x in g)
        assert cost <= 2176
        if cost + n > 2176:
            yield b
            b = []
            n = 0
        b.extend(g)
        n += cost
    if b:
        yield b


@torch.no_grad()
def probs(m, rows):
    m.eval()
    out = {}
    for b in pack(group_rows(rows)):
        checktime()
        p = m(b)[0].float().softmax(-1).cpu()
        assert torch.isfinite(p).all()
        j = 0
        for x in b:
            out[x["id"]] = p[j : j + len(x["y"])].clone()
            j += len(x["y"])
        assert j == len(p)
    return out


def assess(m, rows):
    preds = probs(m, rows)
    return summary(
        rows,
        {
            x["id"]: [
                a[:n].tolist() for a, n in zip(preds[x["id"]], x["sizes"], strict=True)
            ]
            for x in rows
        },
    )


def objective(batch, z, y, refs):
    # Aggregate the mean loss per group by its actual input-token share.
    lp = z.float().log_softmax(-1)
    p = lp.exp()
    safe = lp.masked_fill(~torch.isfinite(lp), 0.0)
    target = torch.nn.functional.one_hot(y, z.shape[-1]).float()
    offset = 0
    result = 0.0
    for g in group_rows(batch):
        k = g[0]["kind"]
        r = g[0]
        n = sum(len(x["y"]) for x in g)
        sl = slice(offset, offset + n)
        offset += n
        prob = p[sl]
        truth = target[sl]
        logp = safe[sl]
        if k == "distribution":
            dist = r["dist"]
            truth = torch.zeros_like(truth)
            truth[0, : len(dist)] = prob.new_tensor(dist)
        ce = -(truth * logp).sum(-1).mean()
        brier = (truth - prob).square().sum(-1).mean()
        loss = 0.5 * (ce + brier)
        if k == "replay":
            # Never reinforce a cached teacher's unverified hard labels.
            ref = refs[r["id"]].to(prob.device)
            loss = 1.5 * (ref * (ref.clamp_min(1e-30).log() - logp)).sum()
        elif not control:
            if k in DOCS:
                conf, winner = prob.max(-1)
                hit = (winner == y[sl]).all().float()
                # Pair calibration with per-field supervision, even when product is near zero.
                loss = loss + 0.25 * (conf.prod() - hit).square()
            elif k == "symmetry":
                assert len(g) == 4 and n == 4
                indices = torch.tensor(
                    [x["remap"] for x in g], device=prob.device
                ).argsort(-1)
                aligned = prob.gather(1, indices)
                js = (
                    (
                        aligned
                        * (
                            aligned.clamp_min(1e-30).log()
                            - aligned.mean(0).clamp_min(1e-30).log()
                        )
                    )
                    .sum(-1)
                    .mean()
                )
                loss = loss + 0.65 * js
            elif r["d"][0] >= 0:
                # Rank substantive answers conditionally. Keep decline mass in the scored confidence.
                d = r["d"][0]
                assert d == r["sizes"][0] - 1 and n == 1
                cond = z[sl, :d].float().log_softmax(-1)
                winner = cond.detach().argmax(-1)
                hit = (winner == y[sl]).float()
                top = prob.gather(1, winner[:, None]).flatten()
                loss = (
                    0.45 * (-(truth[:, :d] * cond).sum())
                    + 0.35 * (top - hit).square().mean()
                    + 0.20 * brier
                )
        result = result + loss * sum(x["n"] for x in g)
    assert offset == len(y)
    return result


def subset(rows, count):
    seen = Counter()
    result = []
    for g in group_rows(rows):
        k = g[0]["kind"]
        if seen[k] < count:
            result.extend(g)
        seen[k] += 1
    return result


def restore(m, path):
    weights = load_file(str(path))
    assert weights.keys() == m.params().keys()
    with torch.no_grad():
        for k, v in m.params().items():
            v.copy_(weights[k])


def main():
    torch.manual_seed(71813)
    rng = random.Random(9024)
    train, dev, blind = map(read, ("train", "dev", "blind"))
    assert all(set(x["y"]) == {-1} for x in blind)
    if tiny:
        train, dev, blind = subset(train, 4), subset(dev, 1), subset(blind, 1)
    if not tiny:
        assert sha("parent.safetensors") == PARENT
        if (root / "latest.pt").exists():
            raise RuntimeError("Use a clean output folder for each arm")
    m = Reader(device, tiny)
    if not tiny:
        restore(m, "parent.safetensors")
    history = [assess(m, dev)]
    write("dev.json", history)
    predict(m, blind, "parent.jsonl")
    refs = probs(m, [x for x in train if x["kind"] == "replay"])
    groups = group_rows(train)
    rng.shuffle(groups)
    batches = list(pack(groups))
    steps = [batches[i : i + 2] for i in range(0, len(batches), 2)]
    ends = [round(len(steps) * i / 4) for i in range(1, 5)]
    assert len(set(ends)) == 4
    sig = dict(
        kit=sha("SUMS"),
        parent=PARENT,
        rank=16,
        alpha=32,
        lr=5e-6,
        seed=71813,
        tiny=tiny,
        control=control,
        steps=len(steps),
    )
    opt = torch.optim.AdamW(m.params().values(), lr=sig["lr"], weight_decay=0.0)
    start = time.monotonic()
    seen = 0
    for step, bs in enumerate(steps, 1):
        checktime()
        m.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            sig["lr"]
            * min(1, step / max(1, math.ceil(0.03 * len(steps))))
            * (0.6 + 0.4 * math.cos(math.pi * step / len(steps)))
        )
        total = sum(x["n"] for b in bs for x in b)
        value = 0.0
        for batch in bs:
            z, y, _ = m(batch)
            loss = objective(batch, z, y, refs) / total
            loss.backward()
            value += loss.detach().item()
        grad = torch.nn.utils.clip_grad_norm_(
            m.params().values(), 0.5, error_if_nonfinite=True
        )
        assert math.isfinite(value)
        opt.step()
        seen += total
        block = ends.index(step) + 1 if step in ends else 0
        if block or step % 8 == 0:
            save(m, opt, step, block, sig)
        log(
            step,
            len(steps),
            round(value, 5),
            float(grad),
            int(seen / (time.monotonic() - start)),
        )
        if block:
            history.append(assess(m, dev))
            write("dev.json", history)
    assert seen == sum(x["n"] for x in train)

    # This is a local dev rule. Include unchanged parent as a selectable candidate.
    def utility(report):
        gains = {k: v["score"] - history[0][k]["score"] for k, v in report.items()}
        return sum(
            (0.10 if k in DOCS or k == "replay" else 0.15) * d for k, d in gains.items()
        ) + 0.20 * min(0, min(gains.values()))

    best = max(range(5), key=lambda j: utility(history[j]))
    write(
        "selection.json",
        dict(
            selected=best, utility=list(map(utility, history)), steps=ends, tokens=seen
        ),
    )
    if best:
        restore(m, root / f"adapter-{best}.safetensors")
        predict(m, blind, "candidate.jsonl")
    log("selected", best)


if __name__ == "__main__":
    main()
