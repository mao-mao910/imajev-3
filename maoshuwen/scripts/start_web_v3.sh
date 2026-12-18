
#!/usr/bin/env bash

set -euo pipefail

# ==================================================
# Project paths
# ==================================================

WEB_ROOT="/data1/public_zone/project/web"

ORIGINAL_WEB="$WEB_ROOT/EMProposalFilterWeb"

V3_WEB="$WEB_ROOT/EMProposalFilterWeb_v3_test"

EM_ROOT="/data1/public_zone/project/EMproposal"

MSW_ROOT="$EM_ROOT/code/maoshuwen"

IMAJEV_ROOT="$EM_ROOT/code/yuxuan/imajev"

cd "$V3_WEB"

# ==================================================
# Independent Web configuration
# ==================================================

export EMWEB_PORT=8721

export EMWEB_DATA="$V3_WEB/webapp_data"

export EMWEB_COOKIE="emweb_v3_session"

# ==================================================
# Reuse original Python environments
# ==================================================

if [[ -x "$ORIGINAL_WEB/.venv-web/bin/python" ]]; then
    export EMWEB_PYTHON="$ORIGINAL_WEB/.venv-web/bin/python"
else
    echo "Please configure EMWEB_PYTHON manually."
    exit 1
fi

if [[ -x "$ORIGINAL_WEB/.venv-jev-kernels/bin/python" ]]; then
    export EMWEB_JEV_PYTHON="$ORIGINAL_WEB/.venv-jev-kernels/bin/python"
else
    echo "Please configure EMWEB_JEV_PYTHON manually."
    exit 1
fi

# ==================================================
# V3 model configuration
# ==================================================

export EMWEB_EM_ROOT="$EM_ROOT"

export EMWEB_JEV_ROOT="$IMAJEV_ROOT"

export EMWEB_JEV_VARIANT="v3"

export EMWEB_JEV_ADAPTER="$MSW_ROOT/adapters/imajev-4b-em-v3-approx-ratio2/best"

export EMWEB_JEV_BASE_MODEL="$IMAJEV_ROOT/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

export EMWEB_JEV_PIXELS=400000

# Prediction only: no negative filtering.
export EMWEB_JEV_REJECT_NO_SCORE=1.1

# ==================================================
# GPU configuration
# Choose an available GPU before running.
# ==================================================

export EMWEB_DEVICE="${EMWEB_DEVICE:?Set EMWEB_DEVICE to an available GPU first}"

# ==================================================
# Validate configuration
# ==================================================

echo "=========================================="
echo "EM-imajev V3 Experimental Web"
echo "=========================================="
echo "Web root: $V3_WEB"
echo "Port: $EMWEB_PORT"
echo "Data: $EMWEB_DATA"
echo "Variant: $EMWEB_JEV_VARIANT"
echo "Adapter: $EMWEB_JEV_ADAPTER"
echo "Base model: $EMWEB_JEV_BASE_MODEL"
echo "Web Python: $EMWEB_PYTHON"
echo "JEV Python: $EMWEB_JEV_PYTHON"
echo "GPU: $EMWEB_DEVICE"

for file in \
    adapter_config.json \
    adapter_model.safetensors \
    decision_readout.safetensors
do
    if [[ ! -f "$EMWEB_JEV_ADAPTER/$file" ]]; then
        echo "Missing adapter file: $file"
        exit 1
    fi
done

if [[ ! -f "$EMWEB_JEV_BASE_MODEL/config.json" ]]; then
    echo "Base model config.json not found."
    exit 1
fi

if [[ -f "$EMWEB_JEV_ADAPTER/calibration.json" ]]; then
    echo "Unexpected calibration.json; V3 experiment requires no calibration."
    exit 1
fi

mkdir -p "$EMWEB_DATA"

chmod 700 "$EMWEB_DATA"

bash scripts/start.sh
