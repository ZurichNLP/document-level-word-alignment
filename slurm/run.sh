#!/usr/bin/bash -l
#
# Generic SLURM wrapper: runs one python script from the repo inside conda.sif.
#
#   sbatch [slurm flags] slurm/run.sh <script.py> [args ...]
#
# Two conveniences:
#   * --nv is added automatically when the job has a GPU allocated.
#   * the literal token LAYER in any argument is replaced by the array task id,
#     so `--layer LAYER --array=19,20,21` runs one layer per array task.
#
# $REPO must point at the repository and $SHARE at the /shares root that
# contains it (see the README); both are bound into the container.

set -euo pipefail

# Fail loudly and early: an unset variable here otherwise turns into an empty
# argv entry and a confusing argparse error inside the container.
for v in SHARE REPO SIM EMB; do
  if [ -z "${!v:-}" ]; then
    echo "run.sh: \$$v is not set; export it before sbatch (sbatch passes your environment through)" >&2
    exit 2
  fi
done
if [ ! -f "$REPO/conda.sif" ]; then
  echo "run.sh: $REPO/conda.sif not found; build the container first" >&2
  exit 2
fi
if [ ! -s "$REPO/.keys/hf.txt" ]; then
  echo "run.sh: $REPO/.keys/hf.txt missing or empty; it is gitignored, so copy it into a fresh checkout" >&2
  exit 2
fi

module load apptainer

# Node-local $TMPDIR is fastest but is wiped per job, so each array task would
# re-download the model. Set $HF_CACHE to a persistent path to download once.
export HF_HOME="${HF_CACHE:-${TMPDIR:-/tmp}/hf}"
export HF_DATASETS_CACHE="$HF_HOME"
mkdir -p "$HF_HOME"

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  set -- "${@//LAYER/$SLURM_ARRAY_TASK_ID}"
fi

NV=()
if [ -n "${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-}${GPU_DEVICE_ORDINAL:-}" ]; then
  NV=(--nv)
  nvidia-smi || true
fi

# /shares is not on the default bindpath, so bind the share root explicitly;
# $SIM / $EMB are bound too in case they live outside it.
BINDS=(--bind "${TMPDIR:-/tmp}" --bind "$SHARE" --bind "$SIM" --bind "$EMB")

# Most scripts resolve paths (data/, .keys/hf.txt) relative to the repo root;
# swissgov_rsd/ resolves relative to itself, so export JOB_WORKDIR for those.
cd "${JOB_WORKDIR:-$REPO}"
echo "run.sh: apptainer exec ${NV[*]-} ${BINDS[*]} $REPO/conda.sif python $*"
exec apptainer exec "${NV[@]}" "${BINDS[@]}" "$REPO/conda.sif" python "$@"
