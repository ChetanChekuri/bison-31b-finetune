set -eo pipefail
cd /workspace/round2
sha256sum -c SUMS --quiet
source /venv/main/bin/activate
export OMP_NUM_THREADS=6 HF_HOME="$PWD/.hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -q --no-cache-dir -r requirements.txt
.venv/bin/python fetch.py
.venv/bin/python run.py
cd run
sha256sum *.pt *.safetensors *.json *.jsonl > final.sha256
