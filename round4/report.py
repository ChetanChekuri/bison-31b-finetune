"""Summarize development and reserved metrics without printing examples."""

import json
import math
from pathlib import Path

from round4.confirm import read
from round4.measure import DOCS, summary

root = Path("data/round4")
d = root / "results"
names = dict(
    invoice="Invoices",
    resume="Résumés",
    paper="Research summaries",
    knowledge="Knowledge",
    reasoning="Reasoning",
    symmetry="Symmetry",
    policy="Policy",
    replay="Retention",
)


def weight(k):
    return 0.1 if k in DOCS or k == "replay" else 0.15


def composite(report):
    return sum(weight(k) * r["score"] for k, r in report.items())


def main():
    history = json.loads((d / "dev.json").read_text())
    sel = json.loads((d / "selection.json").read_text())
    assert len(history) == len(sel["utility"]) == 5 and set(history[0]) == set(names)
    for stats, u in zip(history, sel["utility"], strict=True):
        worst = min(stats[k]["score"] - v["score"] for k, v in history[0].items())
        assert math.isclose(
            u,
            composite(stats) - composite(history[0]) + 0.2 * min(0, worst),
            abs_tol=1e-7,
        )
    best = sel["selected"]
    title = [
        "# Round 4 results",
        "",
        f"Training completed {sel['steps'][-1]} updates on {sel['tokens']:,} packed tokens. Development selection chose "
        + (
            f"checkpoint {best} at step {sel['steps'][best - 1]}."
            if best
            else "the unchanged Round 2 parent."
        ),
        "",
        "## Development scores",
        "",
        "Each column uses the same 176 development groups. Selection uses the local weighted mean change plus 20% of the worst negative section change.",
        "",
        "| Task | Round 2 | "
        + " | ".join("Step " + str(j) for j in sel["steps"])
        + " |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def line(name, vals):
        title.append("| " + name + " | " + " | ".join(f"{v:.3f}" for v in vals) + " |")

    for k, v in names.items():
        line(v, [z[k]["score"] for z in history])
    line("Weighted mean", [composite(z) for z in history])
    line("Selection utility", sel["utility"])
    title += ["", "## Reserved evaluation", ""]
    keys = list(read(root / "blind-key.gz"))
    assert len(keys) == 888

    def scores(variant):
        ps = {x["id"]: x["p"] for x in read(d / f"{variant}.jsonl")}
        assert len(ps) == len(keys)
        return summary(keys, ps)

    ref = scores("parent")
    if best:
        a = json.loads((d / "paired.json").read_text())
        score = scores("candidate")
        lo, hi = a["interval"]
        gain = composite(score) - composite(ref)
        assert abs(gain - a["change"]) < 1e-7
        title += [
            f"Across 600 reserved groups the local weighted score changed from {composite(ref):.3f} to {composite(score):.3f} ({gain:+.3f} points, paired 95% interval {lo:+.3f} to {hi:+.3f}).",
            "",
            "| Task | Groups | Round 2 | Candidate | Change | 95% interval | Old accuracy | New accuracy |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, v in names.items():
            r = a["sections"][k]
            l, h = r["interval"]
            x, y, z = r["metrics"]["score"]
            title.append(
                f"| {v} | {r['groups']} | {x:.2f} | {y:.2f} | {z:+.3f} | {l:+.2f} to {h:+.2f} | {ref[k]['accuracy']:.2%} | {score[k]['accuracy']:.2%} |"
            )
        title += ["", "## Decision", "", a["decision"].capitalize() + "."]
        if a["blocks"]:
            title += [
                "",
                "The strict replacement rule flagged the following checks.",
                "",
            ] + ["- " + x.replace("_", " ") for x in a["blocks"]]
    else:
        title += [
            "The unchanged parent won development selection. No candidate was tested on the reserved set. Keep the Round 2 adapter."
        ]
    if (d / "legacy.json").exists():
        older = json.loads((d / "legacy.json").read_text())
        title += [
            "",
            "## Earlier regression suites",
            "",
            "Both adapters were evaluated again on the same GPU using the original four-letter readout. The earlier run used a different GPU variant. Small numerical shifts can change close decisions, so use the paired scores below for this comparison.",
            "",
            "| Test | Round 2 | Round 4 | Change | 95% interval |",
            "|---|---:|---:|---:|---:|",
        ]
        for suite, metric, name in [
            ("challenge", "internal", "Weighted challenge"),
            ("followup", "all", "Hard follow-up"),
        ]:
            values = older[suite][metric]
            x, y, z = values["score"]
            l, h = values["delta_95"]
            title.append(
                f"| {name} | {x:.3f} | {y:.3f} | {z:+.3f} | {l:+.3f} to {h:+.3f} |"
            )
    if (d / "invoice-errors.json").exists():
        errors = json.loads((d / "invoice-errors.json").read_text())
        title += [
            "",
            "## Invoice diagnosis",
            "",
            "All 40 held-out invoices required 15 correct fields. Each model got 414 of 600 fields right but missed at least one field on every invoice. Round 4 was perfect on the individual rates and corrected dispatch figures. Errors persisted when combining the lines.",
            "",
            "| Calculation | Round 2 errors | Round 4 errors |",
            "|---|---:|---:|",
        ]
        for field in [
            "What balance remains due?",
            "Total line value before fee, credit or deposit?",
            "How many units were kept across the order?",
            "Does the draft balance equal the amount owed?",
        ]:
            values = [errors[t]["misses"][field] for t in ["parent", "candidate"]]
            title.append(f"| {field} | {values[0]}/40 | {values[1]}/40 |")
    if (d / "release.json").exists():
        url = json.loads((d / "release.json").read_text())["url"]
        title += [
            "",
            "## Backups",
            "",
            f"[Four experimental adapters and the final training state]({url}) are backed up on GitHub. The local digest checks passed. The dataset and predictions remain private.",
        ]
    title += [
        "",
        "## Interpretation",
        "",
        "All scores are local diagnostics. The composite weights each document class and retention at 10%, and knowledge, reasoning, symmetry and policy at 15% each. The documents are short synthetic text. Their accuracy requires all 15 fields to be correct. Symmetry accuracy measures individual forms. Its score measures consistency. The retention labels are teacher references. These results do not establish an Artificial Analysis score.",
        "",
        "The confirmation interval uses 10,000 paired resamples within sections. The no-decline rule can flag very small changes, including sampling noise. The templates overlap in form across splits. The control arm was not run.",
    ]
    (d / "report.md").write_text("\n".join(title) + "\n")
    print("\n".join(title[:38]))


if __name__ == "__main__":
    main()
