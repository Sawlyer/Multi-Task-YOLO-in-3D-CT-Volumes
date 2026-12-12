#!/bin/bash
#SBATCH --partition=mesonet
#SBATCH --job-name=prjiav-audit
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:40:00

set -euo pipefail
root="$HOME/prjiav"
code="${1:?Path to repository snapshot required}"
out="$root/results/audit-${SLURM_JOB_ID}"
data="$root/datasets/TotalSegmentator-v3/ready"
test -f "$data/EXTRACTION_COMPLETE"
mkdir -p "$out/deps"
cd "$code"
apptainer exec --cleanenv "$root/containers/pytorch_25.09-py3.sif" \
    python -m pip install --target "$out/deps" --no-deps 'nibabel==5.3.2'
export APPTAINERENV_PYTHONPATH="$out/deps:$code"
dir="$data/Totalsegmentator_dataset_v300"
apptainer exec --cleanenv "$root/containers/pytorch_25.09-py3.sif" \
    python -m prjiav.cohort "$dir" "$out/manifest.json"
apptainer exec --cleanenv "$root/containers/pytorch_25.09-py3.sif" \
    python -m prjiav.audit "$dir/s0000" "$dir/s0010" "$dir/s1366" --output "$out"
