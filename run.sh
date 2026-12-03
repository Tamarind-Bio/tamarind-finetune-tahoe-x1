#!/bin/bash
# The same script serves training and prediction: the SDK reads TAMARIND_MODE=predict and @tm.training_run then
# serves the model instead of training one. Runs under set -u: this script reads no input variables.
set -euo pipefail
cd /app
export HOME=/tmp/home XDG_CACHE_HOME=/tmp/home/.cache
mkdir -p "$HOME"
python train.py
