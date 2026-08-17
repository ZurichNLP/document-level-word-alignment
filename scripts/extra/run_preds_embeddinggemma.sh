#!/usr/bin/bash -l
#SBATCH --job-name=dochplt_doc_pairs
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/embeddinggemma-%j.out
#SBATCH --error=logs/embeddinggemma-%j.err

# Adjust modules for nodes that have CUDA-capable GPUs
module load multigpu cuda/13.0.2

module load miniforge3

# if working with embeddinggemma use separate environment with fitting pytorch and transformers version
source activate doc-level-word-alignment

echo "Python path: $(which python)"
nvidia-smi

export HF_HOME=$TMPDIR/hf
export TRANSFORMERS_CACHE=$TMPDIR/hf
export HF_DATASETS_CACHE=$TMPDIR/hf

mkdir -p $HF_HOME

# doc-level may not work since context window is 2048
for layer in {0..24}; do python3.11 scripts/get_sim_matrices.py --model_name google/embeddinggemma-300m --layer $layer; done

echo "Finished."
