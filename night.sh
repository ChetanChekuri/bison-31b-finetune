#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmd="${1:-help}"
if [[ "$cmd" == "help" ]]; then
  echo 'Read README.md. Run bash night.sh setup MINUTES_ALREADY_BILLED, then bash night.sh check. Training is a separate action.'
  exit 0
fi
shift
sha256sum --check --quiet SHA256SUMS
if [[ "$cmd" == "verify" ]]; then echo "Kit checksums passed"; exit 0; fi
if [[ "$cmd" == setup && ! -f .deadline ]]; then
  [[ "${1:-}" =~ ^[0-9]{1,3}$ ]] || { echo "Supply minutes already billed, rounded up"; exit 2; }
  (( 10#$1 < 235 )) || { echo 'Outside four-hour window'; exit 2; }
  echo "$(( $(date +%s) + (240-10#$1)*60 ))" > .deadline
fi
[[ -f .deadline ]] || { echo 'First run setup with minutes already billed'; exit 2; }
end=$(cat .deadline)
echo "Local process cutoff $(date -u -d "@$end"). Vast billing continues until you destroy the rental."
limited() {
  local remaining=$(( end - $(date +%s) ))
  (( remaining > 180 )) || { echo 'Time reserve reached'; exit 1; }
  timeout --kill-after=15s "${remaining}s" "$@"
}
export OMP_NUM_THREADS=4 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$PWD/.hf" PYTHONUNBUFFERED=1
case "$cmd" in
  setup)
    nvidia-smi --query-gpu=name,memory.free --format=csv
    limited python3 -c 'import sys,torch; assert sys.version_info >= (3,11) and torch.cuda.device_count() >= 4 and tuple(map(int,torch.__version__.split(".")[:2])) >= (2,9), "Need Python 3.11+, CUDA PyTorch 2.9+ and four visible GPUs"'
    limited python3 -m venv --system-site-packages .venv
    limited .venv/bin/python -m pip install --no-cache-dir -r requirements.txt
    limited .venv/bin/python fetch.py
    ;;
  check|train|eval)
    [[ -f .verified ]] || { echo 'Setup has not verified the model'; exit 1; }
    mkdir -p run
    limited .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 train.py "$cmd" "$@" 2>&1 | tee -a "run/$cmd.log"
    ;;
  *) echo 'Expected verify, setup, check, train or eval'; exit 2 ;;
esac
