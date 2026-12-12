#!/bin/bash
#SBATCH --partition=mesonet
#SBATCH --job-name=prjiav-pilot
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=16G
#SBATCH --time=00:40:00

set -euo pipefail
root="$HOME/prjiav"
code="${1:?Path to repository snapshot required}"
out="$root/runs/pilot-${SLURM_JOB_ID}"
data="$root/datasets/TotalSegmentator-v3/ready"
image="$root/containers/pytorch_25.09-py3.sif"
test -f "$data/EXTRACTION_COMPLETE"
mkdir -p "$out/deps"
cd "$code"
apptainer exec --cleanenv "$image" python -m pip install --target "$out/deps" --no-deps 'nibabel==5.3.2'
export APPTAINERENV_PYTHONPATH="$out/deps:$code"
dir="$data/Totalsegmentator_dataset_v300"
apptainer exec --cleanenv "$image" python -m prjiav.cohort "$dir" "$out/manifest.json"
apptainer exec --cleanenv "$image" python -m prjiav.prepare "$dir" "$out/manifest.json" "$out/data" --limit 4 --shape 64 64 48 --skip-test
for mode in 2.5d 3d; do
    apptainer exec --cleanenv --nv "$image" python -m prjiav.train "$out/data" "$out/$mode" --mode "$mode" --epochs 3
done
