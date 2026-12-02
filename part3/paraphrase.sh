#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the root of the repo on Snellius:  sbatch part3/paraphrase.sh
FOLD=0  
PARAPHRASE_MODEL="DipperParaphraser"
INPUT_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_PATH="part3/data/paraphrases"
NUM_SAMPLES_PER_CLASS=100

echo "Activating environment"
source .venv/bin/activate  # made with uv sync

# DIPPER is ~45 GB, too big for the home folder: keep its download on scratch (files there are removed after ~14 days)
export HF_HOME=/scratch-shared/${USER}/hf_cache
python3 -c "import nltk; nltk.download('punkt_tab', quiet=True)"

echo "Starting paraphrasing"
python3 part3/utils/paraphrase.py \
  --paraphrase_model "${PARAPHRASE_MODEL}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  --num_samples_per_class "${NUM_SAMPLES_PER_CLASS}"

date '+[%H:%M:%S-%d/%m/%y]'
