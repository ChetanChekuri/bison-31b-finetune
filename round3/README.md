# Third Bison experiment

The previous adapter is the reference. Training uses its existing rank-16 weights, a fresh AdamW optimizer, an 8e-6 peak learning rate and one pass over the selected examples. The local frozen answer keys never enter the evaluation input. The raw training examples and development labels are private.

## Selection

1. Generate 532 pairs across seven families and 240 replay candidates. Within a pair only one input changes and at least one answer must change. Keep the options and ordering identical. Exclude normalized states from earlier training and evaluation cases. Keep 84 more pairs for development. There may still be exposure to similar tasks in pretraining or earlier related templates.
2. Measure round 2 probabilities on candidate requests. For each decision the selection value is one minus the target probability capped at 0.85, with 0.25 added for an incorrect top pick. Rank by summed value per shared-prefix token, interleaving strata within family quotas. Both members of a pair must fit. Keep approximately 15% replay by tokens across general, reasoning, workplace and tool material.
3. Compare selected pre-training mistakes per thousand tokens against 250 random draws with the same counts per family and stratum. This checks error concentration. Learning gains per dollar would require a separate randomly sampled training run.
4. Train with a weighted combination of cross-entropy, multiclass Brier loss and divergence from the parent predictions. Save four adapter checkpoints and a rolling recovery state. Checkpoint choice uses average gains across the new and earlier development sets, penalized by 30% of the largest family loss.
5. The same 360 unseen decisions are presented to both adapters. For older tests, regenerate 16 reference predictions per suite and require an exact match to stored predictions before comparing to the prior run. Main evaluations use one request per forward pass. The training-pool scan uses packing, which can alter small probabilities.
6. Leave round 2 in place if the 95% paired interval for the new holdout gain reaches zero or any tracked evaluation measure deteriorates. This deliberately strict rule can reject models for tiny changes. No finite evaluation guarantees performance beyond the cases tested.

## Private files

The local folder data/round3 contains the exact selected records, tokenized examples, input and output manifests, checkpoints and results. The on-disk results/sample.json records selected row IDs in training order. The model checkpoint toolkit uses run.py and model.py from the second experiment. Keep these records separate from public checkpoint releases. Do not use holdout or evaluation rows to train future adapters.

Local verification from the workspace root uses the following commands after all predictions and the final checkpoint are present.

```bash
.venv/bin/python round3/export.py
.venv/bin/python round3/test_guards.py
.venv/bin/python round3/score3.py
.venv/bin/python round3/report.py
```

The separate checkpoint verifier round3/check.py also accepts the results directory as an argument in a PyTorch environment with safetensors installed.
