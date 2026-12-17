#!/usr/bin/env bash
# From-scratch PyTorch models (CPU is enough): 3 seeds each.
set -euo pipefail
for m in cnn bilstm transformer; do
  python -m src.scratch.train --model "$m" --train dailydialog --epochs 5
  python -m src.scratch.train --model "$m" --train goemotions --epochs 5
done
python -m src.scratch.train --model hier --train dailydialog --context-turns 2 --epochs 4
python -m src.scratch.summary
