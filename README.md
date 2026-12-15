# Bison-31B fine-tuning

Four-GPU LoRA training for [Bison-1](https://huggingface.co/baselabs/bison-1/tree/bf8350b2c59eb6c36e95d02a2af870aec18724a7) text decisions. The training set, development set, token IDs and example review stay outside this repository. The base weights are downloaded from the pinned revision. Model attribution is in [assets/NOTICE](assets/NOTICE) and [assets/LICENSE](assets/LICENSE).

## Back up an interruptible run

Run **backup.py on a trusted local Linux or macOS computer** with Python 3.11+, OpenSSH and GitHub CLI. The computer needs to stay awake and connected. Verify the rental's SSH host key through a trusted channel and establish key-based SSH access first. GitHub authentication stays on the local computer. The SSH client disables agent forwarding.

The following command **publishes checkpoint and adapter files to a public GitHub prerelease** in ChetanChekuri/bison-31b-finetune. Anyone can download these files, including temporary checkpoints. Replacing an asset cannot revoke earlier downloads. Omit `--github` for local copies only.

```bash
python3 backup.py --host root@HOST --port PORT --out ~/bison-backups/run-01 --github
```

Replace HOST and PORT with the rental's SSH endpoint. Use a new output directory for each independent training run. Keep the same directory when continuing that run. The default remote directory is /workspace/bison-night/run. Override it with `--remote` when needed.

- The script checks immediately and then every five minutes for up to four hours. Set `--minutes` to adjust the local polling window. Add `--once` for a final sync before destroying the instance.
- The allowlist includes only latest.pt and adapter-1.safetensors through adapter-4.safetensors. The trainer writes adapter weights, optimizer state, step and run settings to latest.pt. No prompt rows or token batches are written to the checkpoint.
- Each file is hashed on the source and checked after transfer. The source stays open during transfer so an atomic checkpoint replacement cannot mix two versions. Unchanged files skip transfer. Partial or corrupted downloads leave the previous valid copy intact.
- The local index.json records the current filename, SHA-256 digest and release tag. Two rotating resume files retain the last two distinct local saves. The public release rotates two recovery files and retains the completed adapters. The uploader checks the asset digest returned by GitHub and retries on later polls. Local and GitHub copies can differ during an outage.
- Local backups depend on SSH access. A browser session alone cannot power this script. A preemption can lose updates since the last successful transfer. The backup process cannot stop a rental or cap its bill.

Run `python3 -m unittest test_backup.py` to exercise transfer checks, partial writes, duplicate suppression, the file allowlist and simulated GitHub rotation without network access.

## Train

The original run uses a separately supplied, checksummed training bundle. Run the commands below **inside that extracted bundle**. A Git clone alone lacks the private inputs and their checksum manifest.

```bash
bash night.sh verify
read -rp 'Minutes already billed, rounded up? ' elapsed
bash night.sh setup "$elapsed"
bash night.sh check
bash night.sh train --through 1
```

Check the output of each command before proceeding. The target is a single Linux host with four BF16 GPUs, at least 100 GB free on each, CUDA PyTorch 2.9+, Python 3.11 or 3.12 with venv, NCCL and sufficient disk for 65.4 GB of model files plus setup and results. The check runs a baseline, compares packed and separate inference, tests a disposable gradient update, then discards it. The trainer uses rank 16, alpha 32, query and output projections, and learning rate 0.00005. It saves every ten optimizer steps and at each block boundary. Use `--through 4` to continue up to the fourth block.

For a separate experiment with compatible pretokenized data, supply inputs/manifest.json and six gzip JSONL files in inputs named sample, dev and block-1 through block-4, each with extension .jsonl.gz. The manifest contains letter_ids for A through D and a splits map with rows and tokens per split. Each row needs id, kind, parts (one shared prefix and one token list per question), y (zero-based answer indices), sizes (option counts), w (question weight) and n (total shared tokens). The first sample row should contain a document with multiple questions. Generate a fresh SHA256SUMS from the exact training code, assets and inputs for that experiment. Changing the manifest invalidates resume compatibility.

## Recovery

Use the original bundle and process count. A new machine needs setup and check. With training stopped, verify the recovery file against the saved SHA-256 digest and place a verified copy at run/latest.pt. If restoring from GitHub, select the newest successfully uploaded resume asset by update time and verify its release digest. Use the older copy if necessary. Rerun the same training command to resume. Only load checkpoints from a trusted run.

A completed adapter can be evaluated with `bash night.sh eval --adapter 1` after placing the corresponding file at run/adapter-1.safetensors. Adapter files use the custom layer names in model.py. The optimizer checkpoint is needed to continue the original training trajectory.

## Four 40 GB A100 GPUs

The a100 directory contains the alternate launcher and training files for the same private kit. Frozen projections are split across four workers and gathered on demand. The adapters, global batch size and optimizer state keep their original shapes. All workers perform the same number of evaluation passes. Padded passes contribute no metrics.

Run the CPU correctness test from a100 with `python -m torch.distributed.run --standalone --nproc-per-node=4 test_partition.py`. To prepare a fresh copy of the private kit, verify its original SHA256SUMS first, then overlay model.py, train.py, fetch.py, night.sh and shard.py from a100. Keep the original SHA256SUMS as the checkpoint compatibility identifier. Generate a separate manifest covering the actual runtime before transferring the kit.

```bash
sha256sum $(awk '{print $2}' SHA256SUMS) SHA256SUMS shard.py > A100SUMS
bash night.sh verify
```

Run setup and check on the new hardware before copying a verified latest.pt into run and resuming training. The optional extra_eval.py needs the private extended evaluation inputs. Training updates attention adapters using scores from four frozen output rows. Development scores do not establish performance on the Artificial Analysis leaderboard.

## Second training experiment

The [single-GPU experiment](round2/README.md) starts from the original Bison weights and uses a separate confirmation set. Private examples and keys are excluded.

## Third training experiment

[Round 3](round3/README.md) tested selection by prior model errors and token count. The experimental checkpoints did not pass the replacement criteria. The round 2 adapter remains the reference. The training data and answer keys are private.
