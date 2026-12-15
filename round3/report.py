"""Private evaluation summary. No automatic model promotion."""

from pathlib import Path
import json
from check import R

out = R / "results"


def get(p):
    return json.loads(p.read_text())


run = get(out / "selection.json")
derived = get(R / "selected.json")
stats = get(out / "sample.json")
dev = get(out / "dev.json")
data = get(out / "score3.json")
index = get(out / "index.json")
ratio = stats["errors_per_1k"] / stats["random_per_1k"]
m = data["metrics"]
text = [
    "# Bison round 3",
    "",
    "## Decision",
    "",
    "The candidate passed the measured checks."
    if data["promote"]
    else "**Keep the round 2 adapter.** The candidate did not clear the replacement criteria.",
    "",
    f"The development rule selected checkpoint {run['block']} at step {run['steps'][run['block'] - 1]}. The training process saved all four checkpoints. The round 2 weights remain unchanged. [Experimental release](https://github.com/ChetanChekuri/bison-31b-finetune/releases/tag/{index['release']})",
    "",
    "The replacement rule requires a positive lower bound for the new holdout score change and no observed deterioration in tracked section scores, accuracy, consistency, calibration or confident mistakes. Tiny negative changes can block a replacement even when statistically inconclusive. All results are local diagnostics.",
    "",
    "## Training selection",
    "",
    f"Selected {derived['unique_pairs']} of 532 targeted pairs, plus replay. Each pair changes one input while keeping questions and options fixed. Across these pairs, {derived['paired_changes']} paired decisions changed answer. The training set contains {derived['rows']:,} requests and {derived['decisions']:,} decisions in {derived['tokens']:,} shared-prefix tokens. Shared prefixes saved {derived['prefix_tokens_saved']:,} token positions relative to separate questions.",
    "",
    f"On selected targeted cases, round 2 missed {stats['errors_per_1k']:.2f} answers per 1,000 tokens versus {stats['random_per_1k']:.2f} for the mean of 250 matched random draws ({ratio:.2f}×). This measures error density before training. It excludes replay. A controlled random-training comparison would be needed to measure actual learning efficiency. Scanning the full pool and replay required 357,913 forward-pass tokens.",
    "",
    "| Family | Requests | Decisions | Tokens | Share |",
    "|---|---:|---:|---:|---:|",
]
mix = derived["per_family"]
for name, n in sorted(mix["tokens"].items(), key=lambda kv: -kv[1]):
    text.append(
        f"| {name.title()} | {mix['rows'][name]} | {mix['decisions'][name]} | {n:,} | {n / derived['tokens']:.2%} |"
    )
text += [
    "",
    "## Paired results",
    "",
    "The first section is new. The earlier diagnostics influenced the choice of training topics and are regression checks. Scores include confidence. Changes use unrounded scores. Paired 95% intervals resample cases or whole groups 10,000 times. They reflect sampling variation within these templates. They do not adjust for multiple comparisons. Symmetry scores measure consistency, which can include consistent mistakes. Each 15-field challenge document counts as one decision.",
    "",
]
for key, name in [
    ("hold", "New holdout, 360 requests"),
    ("challenge", "Earlier weighted challenge"),
    ("followup", "Earlier follow-up"),
    ("confirm", "Round 2 confirmation"),
    ("transfer", "Round 2 exploratory set"),
]:
    text += [
        "### " + name,
        "",
        "| Task | Round 2 | Candidate | Change | 95% interval | Old accuracy | New accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in m[key].items():
        a, b, d = v["score"]
        lo, hi = v["delta_95"]
        x, y = (
            [f"{s:.2%}" for s in v["accuracy"][:2]] if "accuracy" in v else ["—", "—"]
        )
        text.append(
            f"| {k.replace('_', ' ').title()} | {a:.2f} | {b:.2f} | {d:+.3f} | {lo:+.3f} to {hi:+.3f} | {x} | {y} |"
        )
    text.append("")
text += [
    "## Checkpoint selection",
    "",
    "The rule averages development gains across seven new and five earlier families, with a penalty for the largest observed family loss. Only development results affect selection.",
    "",
    "| Step | New families | Earlier families | Selection value |",
    "|---|---:|---:|---:|",
]
for i, (step, d) in enumerate(zip([0] + run["steps"], dev, strict=True)):
    text.append(
        f"| {step} | {d['target']['score']:.3f} | {d['guard']['score']:.3f} | {run['utility'][i]:+.3f} |"
    )
text += [
    "",
    "See [all measured changes and guard failures](score3.json), [training set manifest](../selected.json), [private training examples](../selected.jsonl.gz) and [tokenized examples](../selected.tokens.gz).",
]
(out / "report.md").write_text("\n".join(text) + "\n")
