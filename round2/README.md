# Second Bison experiment

This run starts with the pinned Bison-1 base and newly initialized rank-16 attention adapters. No earlier adapter or optimizer is loaded. The base remains the preferred model until a fresh comparison shows improvement. The generated cases, replay rows, keys and predictions stay private.

## Design before training

The training set has 385,426 tokens, 1,375 requests and 3,305 decisions. All budgets count a shared document prefix once. The initial learning rate warms up over eight updates to a maximum of 0.000016 and then decays. The loss combines cross-entropy, multiclass Brier loss and a penalty for moving away from frozen Bison probabilities on the same inputs. The weights are 0.38, 0.62 and 0.45. This is an experimental choice. A request with n fields contributes total weight proportional to the square root of n.

| Training family | Tokens |
|---|---:|
| Corrected inventory documents | 121,339 |
| Counting under constraints | 70,962 |
| Revised service costs and policy thresholds | 58,950 |
| General, workplace and tool replay | 57,818 |
| Time conversion and scheduling | 48,385 |
| Complete and incomplete records with a decline option | 27,972 |

The new targeted cases have programmatic labels. The replay rows come from the earlier screened training pool and exclude groups used in the first four blocks. Replay is 15.0% of tokens. Assessment prompts and keys do not participate in gradient updates.

## Selection and confirmation

- Save optimizer state every ten updates and at steps 26, 51, 76 and 102. Save a separate adapter at each of those four boundaries.
- Select the highest-scoring adapter on 120 development requests, breaking ties in favor of the earliest checkpoint. Average development scores equally across the five targeted families. Multi-field requests require every answer correct. Confidence is the product of the individual probabilities.
- Score the selected adapter against the original base on 480 previously reserved requests. They comprise 120 cash-flow decisions, 120 queue assignments, 120 bundle calculations and 120 general retention examples from the previous test pool. The first three families use different generators from the training examples.
- Recheck the original 2,368 challenge decisions and 440 follow-up decisions. These influenced the training design and are diagnostic. Inspect confidence and errors as well as the weighted change. The internal scores are insufficient to establish leaderboard performance.

## Execution

Use the private kit in /workspace/round2 with a single 96 GB GPU. Its SUMS file covers the actual code, model settings, and tokenized inputs. The kit combines run.py, go.sh and fetch.py with the original model.py, requirements, assets and private inputs. Set deadline to the Unix stop time in seconds before invoking bash go.sh. Billing continues until the rental is stopped or removed. The shell script itself does not enforce a dollar limit.

A restart uses the same kit with its existing run folder. Keep the last optimizer checkpoint, earlier adapters, development history and base predictions together. The loader accepts a matching signature only. backup.py in the repository root can copy checkpoints from /workspace/round2/run with the remote directory override. Transfer the prediction files, development history, selection record and logs separately to a trusted computer. Verify the run checksums and use the private local keys for scoring. No local answer key for confirmation or the challenge is required by the GPU.

The tests in the local workspace verify split isolation, probability scoring, interrupted restart and adapter state. Tiny CPU results only test the implementation.
