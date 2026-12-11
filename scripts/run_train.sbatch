#!/bin/bash
#SBATCH --job-name e245751
#SBATCH --output=outputs/slurm/%x-%A_%a.out
#SBATCH --error=outputs/slurm/%x-%A_%a.err
#SBATCH --nodes 1
#SBATCH --gpus tesla:1
#SBATCH --array=0-2%2
#SBATCH --time 05:00:00

set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: sbatch scripts/run_train.sbatch <output-directory-name> [config.yaml]"
    exit 1
fi

RESULT_DIR_NAME="$1"
CONFIG_PATH="${2:-configs/training.yaml}"
RESULT_ROOT="outputs/logs/${RESULT_DIR_NAME}"
SEED_LIST=$(uv run python -c '
import sys
from pathlib import Path
from image_calculator.training_config import TrainingConfig
print(*TrainingConfig.load(Path(sys.argv[1])).seeds)
' "$CONFIG_PATH")
read -r -a SEEDS <<< "$SEED_LIST"

date
# 0始まりの連続した配列タスクに、設定順でシードを振り分ける。
for ((i=SLURM_ARRAY_TASK_ID; i<${#SEEDS[@]}; i+=SLURM_ARRAY_TASK_COUNT)); do
    SEED="${SEEDS[i]}"
    echo "array task: ${SLURM_ARRAY_TASK_ID} / seed: ${SEED}"
    uv run python scripts/exp_run.py \
        --output-dir-name "$RESULT_DIR_NAME" \
        --config "$CONFIG_PATH" \
        --seed "$SEED"

    uv run python scripts/evaluate_by_class_and_font.py \
        --model "${RESULT_ROOT}/model/ssd_calculator_seed${SEED}_state_dict.pth" \
        --output-dir "${RESULT_ROOT}/csv" \
        --output-suffix "seed${SEED}"
done

date
