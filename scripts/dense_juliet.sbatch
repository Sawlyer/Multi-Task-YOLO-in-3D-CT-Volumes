#!/bin/bash
#SBATCH --partition=mesonet
#SBATCH --job-name=prjiav-dense
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=24G
#SBATCH --time=00:40:00

set -euo pipefail
code="$(realpath "${1:?Repository snapshot required}")"
data="$(realpath "${2:?Prepared dense data required}")"
out="${3:-$HOME/prjiav/runs/dense-${SLURM_JOB_ID}}"
image="$HOME/prjiav/containers/pytorch_25.09-py3.sif"
test -f "$data/partitions.json"
test ! -e "$out"
mkdir -p "$out"
out="$(realpath "$out")"
cd "$code"
runner=(apptainer exec --cleanenv --nv "$image" python)
git rev-parse HEAD > "$out/git-head.txt"
git status --short --branch > "$out/git-status.txt"
git ls-files -z --cached --others --exclude-standard | xargs -0 sha256sum -- > "$out/source-sha256.txt"
sha256sum "$data/partitions.json" > "$out/partitions-sha256.txt"
"${runner[@]}" -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi > "$out/nvidia-smi.txt"
"${runner[@]}" -m prjiav.dense_train "$data" "$out/initial" --epochs 35 --batch-size 12 \
    --evaluate-every 5 --seed 2027
"${runner[@]}" -m prjiav.dense_train "$data" "$out/continued" --epochs 65 --batch-size 12 \
    --evaluate-every 5 --seed 2027 --lr 0.00035 --init "$out/initial/model.pt"
