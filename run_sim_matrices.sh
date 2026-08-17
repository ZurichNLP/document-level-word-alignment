#!/usr/bin/bash -l
#SBATCH --job-name=doc-level-word-alignment
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/simmat-%x-%j.out
#SBATCH --error=logs/simmat-%x-%j.err
#
# Compute token-level similarity matrices for every layer of one model.
# This is the GPU-bound step; everything after it (predictions, evaluation,
# tables) runs on CPU from the committed artifacts.
#
#   sbatch run_sim_matrices.sh Qwen3-Embedding-4B
#   sbatch run_sim_matrices.sh LaBSE
#   sbatch run_sim_matrices.sh Qwen3-Embedding-4B en-ja    # one language pair
#
# Smaller models do not need the full 64G/4h; override per submission:
#   sbatch --mem=16G --time=1:00:00 run_sim_matrices.sh LaBSE
#
# Replaces the former per-model run_preds_*.sh scripts, which were identical
# apart from the values tabulated below (and were misnamed: they compute
# similarity matrices, not predictions).

set -euo pipefail

MODEL_KEY="${1:-}"
LANG_PAIR="${2:-}"      # optional; default is all language pairs

# model key -> HuggingFace id | top layer | granularity | extractor script
#
# Layer ranges are the model's hidden-layer count (index 0 is the embedding
# layer). Granularity is the one used in the paper: LaBSE and the sentence-only
# pilot models are embedded per sentence and concatenated for the document
# level inside get_sim_matrices.py.
#
# Qwen3-Embedding-4B uses the get_sim_matrices_qwen4b.py variant, which loads
# with device_map="auto" so the model can be sharded across GPUs. The plain
# extractor also works for it on a single sufficiently large GPU.
SCRIPT="scripts/get_sim_matrices.py"
case "$MODEL_KEY" in
  # --- models in the main results ---
  LaBSE)                        HF_ID="sentence-transformers/LaBSE";              TOP=12; GRAN="sentences" ;;
  mmBERT-base)                  HF_ID="jhu-clsp/mmBERT-base";                     TOP=22; GRAN="documents" ;;
  Qwen3-Embedding-4B)           HF_ID="Qwen/Qwen3-Embedding-4B";                  TOP=36; GRAN="documents"
                                SCRIPT="scripts/get_sim_matrices_qwen4b.py" ;;
  # --- pilot models (Table: pilot-results-avg) ---
  Qwen3-Embedding-0.6B)         HF_ID="Qwen/Qwen3-Embedding-0.6B";                TOP=28; GRAN="documents" ;;
  EuroBERT-610m)                HF_ID="EuroBERT/EuroBERT-610M";                   TOP=26; GRAN="documents" ;;
  xlm-roberta-large)            HF_ID="FacebookAI/xlm-roberta-large";             TOP=24; GRAN="sentences" ;;
  bert-base-multilingual-cased) HF_ID="google-bert/bert-base-multilingual-cased"; TOP=12; GRAN="sentences" ;;
  *)
    echo "usage: sbatch $0 <model-key> [lang-pair]" >&2
    echo "model keys: LaBSE mmBERT-base Qwen3-Embedding-4B Qwen3-Embedding-0.6B" >&2
    echo "            EuroBERT-610m xlm-roberta-large bert-base-multilingual-cased" >&2
    exit 2 ;;
esac

module load multigpu cuda/13.0.2
module load miniforge3
source activate doc-level-word-alignment

echo "Python path: $(which python)"
nvidia-smi

# Cache models on fast node-local storage rather than the shared filesystem.
export HF_HOME="$TMPDIR/hf"
export HF_DATASETS_CACHE="$TMPDIR/hf"
mkdir -p "$HF_HOME"

LP_ARGS=()
[ -n "$LANG_PAIR" ] && LP_ARGS=(--lang_pair "$LANG_PAIR")

echo "Model $MODEL_KEY ($HF_ID), layers 0..$TOP, granularity $GRAN, via $SCRIPT"
for layer in $(seq 0 "$TOP"); do
  python "$SCRIPT" \
    --model_name "$HF_ID" \
    --layer "$layer" \
    --granularity "$GRAN" \
    "${LP_ARGS[@]}"
done

echo "Finished."
