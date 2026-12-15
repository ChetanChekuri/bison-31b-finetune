# Round 4 decision experiment

The run continued the [Round 2 adapter](https://github.com/ChetanChekuri/bison-31b-finetune/releases/tag/bison-run-1d291c1bafab3971) over the pinned Bison-1 text backbone. It took one pass over 603,414 packed tokens, with 4,988 decisions in 1,769 groups. The optimizer was reset. Query and output projection LoRA uses rank 16 and alpha 32. The peak learning rate was 0.000005, with 3% warmup, cosine decay and no weight decay. The four saved adapters correspond to steps 42, 83, 124 and 166.

## Local result

**Keep Round 2.** The development rule chose step 166. On 600 reserved groups the local score rose by 0.248 points, with a paired 95% interval from −0.036 to +0.578. The improvement is uncertain. Both models answered all 15 fields correctly on zero of 40 synthetic invoices. Neither this evaluation nor the earlier challenge measures an official Artificial Analysis score.

| Section | Round 2 | Round 4 |
|---|---:|---:|
| Invoices | 50.00 | 50.00 |
| Résumés | 63.24 | 65.12 |
| Research summaries | 95.40 | 95.34 |
| Knowledge | 75.70 | 76.15 |
| Reasoning | 54.05 | 53.87 |
| Symmetry | 93.31 | 93.03 |
| Policy | 86.27 | 86.70 |
| Retention | 93.15 | 93.17 |

Each document section and retention receive 10% weight. Other sections receive 15% each. The 176 development groups determine checkpoint selection, including the unchanged parent. The selection utility adds 20% of the worst negative section change to the overall score change. Confirmation requires a positive lower bound from 10,000 paired group resamples and no decrease in any guarded metric. This conservative rule can flag noise. The separate control arm was not run.

## Files

- `train4.py` applies field supervision, joint document confidence loss, aligned distribution consistency across four equivalent forms, conditional ranking on decline questions, and retention against frozen Round 2 predictions. `--control` selects the comparison loss.
- `model.py` supports a variable-size readout. All 26 letters have single-token IDs. Suffixes can see their own shared prefix and remain isolated from each other.
- `go.sh` runs the private kit in /workspace/round4 with the pinned parent. It expects a prepared PyTorch environment in /venv/main and a Unix deadline in the working directory. The deadline checks do not manage a rental or enforce a billing limit.
- `collect.py` copies named files only, verifies transfer checksums, and depends on an existing trusted SSH host key. Its local window uses the saved start timestamp in data/round4/start. `verify_artifacts.py` checks training identity and adapter layouts. `verify_optimizer.py` checks archive data and tensor equality without loading pickle objects.
- `measure.py`, `confirm.py` and `report.py` calculate local metrics. `legacy.py` and `legacy_scores.py` rerun the earlier challenge and follow-up as additional diagnostics.

## Private dependencies

The training kit contains these trainer files, the two pinned JSON assets, an input manifest with letter_ids, train.gz, dev.gz and blind.gz, plus SUMS covering the kit files. Each compressed JSONL record contains id, group, kind, n, parts, sizes, y, d, remap, dist and w. Each group is kept together and limited to 2,176 packed tokens. The private confirmation key stays on the workstation. Reference data, predictions, examples, credentials, private checksums and token IDs are excluded from this repository. A checkout alone cannot reproduce the run without those private inputs.

Run the following local checks from the project root with the private inputs and backups in place.

```bash
python -m round4.verify_artifacts data/round4/results
python -m round4.verify_optimizer data/round4/results
python -m round4.confirm data/round4/results
python -m round4.report
```

## Recovery and replication notes

[All four experimental adapters and the final optimizer state](https://github.com/ChetanChekuri/bison-31b-finetune/releases/tag/bison-r4-aadc46c544143ca6) are backed up as a prerelease. Load exactly one adapter on top of the pinned base. The final optimizer snapshot is for recovery and inspection. This trainer has no automatic resume mode.

On the older weighted challenge, Round 2 scored 69.960 and Round 4 scored 70.325. On the harder follow-up the scores were 62.402 and 62.525. Both paired intervals include zero. The two comparisons use predictions recomputed on the same GPU. The fresh invoice test showed 69% field accuracy for both models, including only 3 of 40 final balances correct. Multi-line calculations remain a weakness.
