#!/bin/zsh
set -eu
TASK_DIR="${0:A:h}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$TASK_DIR"
TASK_PYTHON=/Users/soobeenkim/Projects/ICAIF2026/.venv-model-comparison/bin/python
"$TASK_PYTHON" local_agent.py --stage all
"$TASK_PYTHON" verify_local.py
