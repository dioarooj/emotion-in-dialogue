#!/usr/bin/env bash
# Reproduce every experiment in the README. Fine-tuning needs a GPU to be quick.
set -euo pipefail
python -m src.baseline --train goemotions
python -m src.baseline --train dailydialog
python -m src.finetune --train goemotions
python -m src.finetune --train dailydialog
python -m src.finetune --train dailydialog --context-turns 2
python -m src.llm_zero_shot --dataset dailydialog --n 1000
python -m src.llm_zero_shot --dataset dailydialog --n 1000 --context-turns 2
python -m src.results_table
