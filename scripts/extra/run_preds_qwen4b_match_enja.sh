#!/usr/bin/bash -l
#SBATCH --job-name=preds_qwen4b_match_enja
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/preds_qwen4b_match_enja-%j.out
#SBATCH --error=logs/preds_qwen4b_match_enja-%j.err

module load miniforge3
source activate doc-level-word-alignment

echo "Python path: $(which python)"


export HF_HOME=$TMPDIR/hf
export TRANSFORMERS_CACHE=$TMPDIR/hf
export HF_DATASETS_CACHE=$TMPDIR/hf

mkdir -p $HF_HOME

for gran in documents; do
    python3.11 scripts/get_predictions.py \
        --model_name Qwen3-Embedding-4B \
        --method simalign-match \
        --granularity $gran \
        --split dev \
        --best_layer_only \
        --lang_pair en-ja
done

echo "Finished."

