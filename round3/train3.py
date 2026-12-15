"""Use the previous adapter as the student and fixed probability reference."""

import math, random, time
from collections import defaultdict, Counter
from run import (
    torch,
    root,
    sha,
    read,
    Reader,
    packs,
    tiny,
    device,
    predict,
    write,
    load_file,
    save,
    checktime,
    log,
    dev,
    F,
)

PARENT = "5a52e7d51a9846d92118f3c29009073ab660ce1662dcfc67070b725132fc00cd"
QUOTAS = {
    "billing": 26000,
    "settlement": 20500,
    "schedule": 19500,
    "fractions": 15500,
    "dispatch": 14000,
    "counting": 17000,
    "uncertainty": 10000,
}


def tokens(rows):
    return sum(x["n"] for x in rows)


@torch.no_grad()
def probe(m, rows):
    m.eval()
    refs = {}
    for i, b in enumerate(packs(rows)):
        if i % 40 == 0:
            log("probe", i)
            checktime()
        z = m(b)[0].float().softmax(-1).cpu()
        assert torch.isfinite(z).all()
        pos = 0
        for row in b:
            n = len(row["y"])
            refs[row["id"]] = z[pos : pos + n].clone()
            pos += n
        assert pos == len(z)
    return refs


def pick(pool, refs):
    rng = random.Random(4597)
    groups = defaultdict(list)
    for x in pool:
        groups[x["group"]].append(x)
    assert all(len(rows) == 2 for rows in groups.values())

    def stats(rows):
        gold = []
        errors = 0
        signal = 0
        for x in rows:
            for p, y in zip(refs[x["id"]], x["y"], strict=True):
                g = float(p[y])
                gold.append(g)
                errors += int(int(p.argmax()) != y)
                signal += min(0.85, 1 - g) + 0.25 * (int(p.argmax()) != y)
        return dict(
            errors=errors, decisions=len(gold), signal=signal, tokens=tokens(rows)
        )

    meta = {k: stats(v) for k, v in groups.items()}
    choice = []
    controls = []
    for family, budget in QUOTAS.items():
        bins = defaultdict(list)
        for k, pair in groups.items():
            if pair[0]["kind"] == family:
                bins[pair[0]["tag"]].append(k)
        if not bins:
            continue
        for keys in bins.values():
            keys.sort(key=lambda k: meta[k]["signal"] / meta[k]["tokens"], reverse=True)
        order = []
        remaining = budget
        while any(bins.values()):
            for tag in rng.sample(sorted(bins), len(bins)):
                if not bins[tag]:
                    continue
                k = bins[tag].pop(0)
                if meta[k]["tokens"] <= remaining:
                    order.append(k)
                    remaining -= meta[k]["tokens"]
        choice += order
        # Matched-size random baseline, identical per-stratum group counts.
        for tag, count in Counter(groups[k][0]["tag"] for k in order).items():
            peers = [
                k
                for k, v in groups.items()
                if v[0]["kind"] == family and v[0]["tag"] == tag
            ]
            controls.append((count, peers))

    def measure(keys):
        tot = sum(meta[k]["tokens"] for k in keys)
        return 1000 * sum(meta[k]["errors"] for k in keys) / tot

    draws = [
        measure([k for count, peers in controls for k in rng.sample(peers, count)])
        for _ in range(250)
    ]
    return [x for k in choice for x in groups[k]], dict(
        selected_pairs=len(choice),
        errors_per_1k=measure(choice),
        random_per_1k=sum(draws) / len(draws),
        random_95=sorted(draws)[237],
        pair_stats=meta,
    )


def select_replay(replay, refs, needed):
    # Retain broad coverage and a mix of high-confidence and borderline prior decisions.
    buckets = defaultdict(list)
    rng = random.Random(976)
    for row in replay:
        level = int(float(refs[row["id"]].max()) > 0.90)
        buckets[(row["tag"], level)].append(row)
    for rows in buckets.values():
        rng.shuffle(rows)
    chosen = []
    while tokens(chosen) < needed:
        active = [key for key in buckets if buckets[key]]
        assert active
        for key in rng.sample(active, len(active)):
            chosen.append(buckets[key].pop())
            if tokens(chosen) >= needed:
                break
    return chosen


def objective(z, y, w, prior):
    lp = z.float().log_softmax(-1)
    p = lp.exp()
    target = F.one_hot(y, 4).float()
    brier = (p - target).square().sum(-1)
    ce = F.cross_entropy(z.float(), y, reduction="none")
    kl = (
        prior * (prior.clamp_min(1e-25).log() - lp.masked_fill(~torch.isfinite(lp), 0))
    ).sum(-1)
    return ((0.25 * ce + 0.75 * brier + 1.25 * kl) * w).sum()


def main():
    torch.manual_seed(719)
    rng = random.Random(435)
    pool = read("pool")
    replay = read("replay")
    validation = read("dev")
    guard = read("guard")
    tests = {
        name: read(name)
        for name in ["hold", "challenge", "followup", "confirm", "transfer"]
    }
    if tiny:
        pool = pool[:40]
        replay = replay[:32]
        validation = validation[:6]
        guard = guard[:4]
        tests = {k: x[:3] for k, x in tests.items()}
    m = Reader(device, tiny)
    if not tiny:
        assert sha("parent.safetensors") == PARENT
        initial = load_file("parent.safetensors")
        assert initial.keys() == m.params().keys()
        with torch.no_grad():
            for k, v in m.params().items():
                v.copy_(initial[k])
    log("Loaded parent", PARENT if not tiny else "tiny")

    def validation_scores():
        a = dev(m, validation)
        b = dev(m, guard)
        return {"target": a, "guard": b}

    history = [validation_scores()]
    write("dev.json", history)
    log("parent dev", history[0]["target"]["score"], history[0]["guard"]["score"])
    predict(m, tests["hold"], "parent-hold.jsonl")
    # Verify a fixed slice of the previous run in the same hardware and software environment.
    for key, rows in tests.items():
        if key != "hold":
            predict(m, rows[:16], "parent-check-" + key + ".jsonl")
    refs = probe(m, pool + replay)
    chosen, stats = pick(pool, refs)
    anchors = select_replay(replay, refs, math.ceil(tokens(chosen) * 0.15 / 0.85))
    train = chosen + anchors
    rng.shuffle(train)
    for row in train:
        row["w"] = (0.55 if row["kind"] == "replay" else 1.0) / math.sqrt(len(row["y"]))
    cnt = Counter()
    for row in train:
        cnt[row["kind"]] += row["n"]
    stats.update(
        ids=[x["id"] for x in train],
        tokens=tokens(train),
        token_mix=cnt,
        decisions=sum(len(x["y"]) for x in train),
    )
    write("sample.json", stats)
    log(
        "selected",
        len(train),
        "rows",
        stats["tokens"],
        "tokens",
        stats["errors_per_1k"],
        "vs",
        stats["random_per_1k"],
    )
    batches = list(packs(train))
    groups = [batches[i : i + 2] for i in range(0, len(batches), 2)]
    ends = [round(len(groups) * k / 4) for k in range(1, 5)]
    assert len(set(ends)) == 4 and min(ends) > 0
    sig = dict(
        kit=sha("SUMS"),
        parent=PARENT,
        rank=16,
        alpha=32,
        lr=8e-6,
        seed=719,
        world=1,
        tiny=tiny,
        experiment="r3",
        steps=len(groups),
        selection=sha(root / "sample.json"),
    )
    opt = torch.optim.AdamW(m.params().values(), lr=sig["lr"], weight_decay=0.01)
    start = time.monotonic()
    seen = 0
    for step, group in enumerate(groups, 1):
        checktime()
        m.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            sig["lr"]
            * min(1.0, step / 4)
            * (0.6 + 0.4 * math.cos(math.pi * step / len(groups)))
        )
        total = sum(len(x["y"]) * x["w"] for b in group for x in b)
        value = 0
        for batch in group:
            z, y, w = m(batch)
            prior = torch.cat([refs[x["id"]] for x in batch]).to(device)
            loss = objective(z, y, w, prior) / total
            loss.backward()
            value += loss.detach().item()
            seen += tokens(batch)
        grad = torch.nn.utils.clip_grad_norm_(
            m.params().values(), 0.5, error_if_nonfinite=True
        )
        assert math.isfinite(value) and (step > 1 or grad.item() > 0)
        opt.step()
        block = ends.index(step) + 1 if step in ends else 0
        if block or step % 8 == 0:
            save(m, opt, step, block, sig)
        log(
            "step",
            step,
            "/",
            len(groups),
            "loss",
            round(value, 4),
            "tok/s",
            int(seen / (time.monotonic() - start)),
        )
        if block:
            a = validation_scores()
            history.append(a)
            write("dev.json", history)
            log("dev", block, a["target"]["score"], a["guard"]["score"])

    # Penalize per-family declines; no blind labels are used to choose checkpoints.
    def utility(report):
        gains = [
            report[split]["sections"][k][0] - v[0]
            for split in ["target", "guard"]
            for k, v in history[0][split]["sections"].items()
        ]
        return sum(gains) / len(gains) + 0.3 * min(0, min(gains))

    best = max(range(1, 5), key=lambda i: utility(history[i]))
    write(
        "selection.json",
        dict(
            block=best, steps=ends, tokens=seen, utility=[utility(d) for d in history]
        ),
    )
    log("candidate", best)
    weights = load_file(str(root / f"adapter-{best}.safetensors"))
    with torch.no_grad():
        for k, v in m.params().items():
            v.copy_(weights[k])
    for name, rows in tests.items():
        predict(m, rows, "candidate-" + name + ".jsonl")
    log("complete")


if __name__ == "__main__":
    main()
