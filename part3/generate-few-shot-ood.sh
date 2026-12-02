#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the root of the repo on Snellius:  sbatch part3/generate-few-shot-ood.sh
INSTRUCTION_TYPE="few-shot"
MODEL_NAME="qwen-0.5b-instruct"
INPUT_OOD_PATH="part3/data/ood_set.pkl"
OUTPUT_OOD_PATH="part3/predictions/ood"

echo "Activating environment"
source .venv/bin/activate  # made with uv sync

echo "Executing python script"
# In order to generate the out-of-distribution predictions
python3 part3/utils/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_OOD_PATH}" \
  --output_path "${OUTPUT_OOD_PATH}"

date '+[%H:%M:%S-%d/%m/%y]'
