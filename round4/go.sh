#!/bin/bash
set -eo pipefail
cd /workspace/round4
umask 077
trap 'echo $? > exitcode' EXIT
sha256sum -c SUMS --quiet
source /venv/main/bin/activate
export OMP_NUM_THREADS=6 HF_HOME="$PWD/.hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -q --no-cache-dir -r requirements.txt
if [ ! -f parent.safetensors ]; then
    curl -fsSL --max-time 100 https://github.com/ChetanChekuri/bison-31b-finetune/releases/download/bison-run-1d291c1bafab3971/adapter-4.safetensors -o parent.safetensors
fi
echo '5a52e7d51a9846d92118f3c29009073ab660ce1662dcfc67070b725132fc00cd  parent.safetensors' | sha256sum -c -
.venv/bin/python fetch.py
.venv/bin/python train4.py
cd run
sha256sum *.pt *.safetensors *.json *.jsonl > final.sha256
cd ..
echo 'Completed training and evaluation'
