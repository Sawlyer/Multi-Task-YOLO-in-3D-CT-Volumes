# Working workflow: local development and Juliet

The local `prjiav/pipeline` working tree contains the pilot code and Slurm entry points. The Windows workflow and commands for an archive subset are in [PILOTE_LOCAL.md](PILOTE_LOCAL.md). The state of Juliet job 155579 could not be confirmed from the local workstation.

## Initial Juliet setup (2026-12-09)

- This GitHub repository currently contains only its initial `README.md`; no training pipeline is implemented yet.
- The repository has been cloned on Juliet to `$HOME/prjiav/repos/Multi-Task-YOLO-in-3D-CT-Volumes`.
- The PyTorch 25.09 Apptainer image is already at `$HOME/prjiav/containers/pytorch_25.09-py3.sif`; PyTorch 2.9 and CUDA on an A100 were tested successfully in a Slurm allocation.
- TotalSegmentator v3.0.0 is downloaded on Juliet; its MD5 matched Zenodo. Full extraction job `155490` was cancelled after 26 minutes because `unzip` became blocked waiting on NFS I/O. Only about 402 MB were extracted; the folder is incomplete and is not usable. The verified source archive remains intact. The replacement script extracts into a new directory and publishes one complete subject at a time.

  ```bash
  sacct -j 155490 --format=JobID,State,Elapsed,ExitCode
  ls -lh ~/prjiav/datasets/TotalSegmentator-v3/Totalsegmentator_dataset_v300.zip
  cat ~/prjiav/datasets/TotalSegmentator-v3/DOWNLOAD_VERIFIED.txt
  ```

  The archive is `$HOME/prjiav/datasets/TotalSegmentator-v3/Totalsegmentator_dataset_v300.zip`. `DOWNLOAD_VERIFIED.txt` records the size, source URL, and verified MD5. The resumable downloader is at `$HOME/prjiav/datasets/TotalSegmentator-v3/download.sh`.
  The old remote extraction script has been renamed to `~/prjiav/scripts/extract_totalsegmentator_v3.sbatch.DISABLED_pending_storage`; do not submit it. The replacement script is described below.
- The resumable extraction runs on Slurm (job `155492`). Complete subjects appear individually under `~/prjiav/datasets/TotalSegmentator-v3/ready/Totalsegmentator_dataset_v300/`. The `ready/EXTRACTION_COMPLETE` marker indicates all 1,939 subjects were published. The old `extracted/` directory is partial.
- Follow progress with `squeue -j 155492` and `tail ~/prjiav/logs/ts-v3-subjects-155492.log`. If the job ends before completion, resubmit the same script with `sbatch ~/prjiav/scripts/extract_totalsegmentator_subjects.sbatch`. It skips subjects already published and stages the remaining files separately.
- A small extraction workaround has been tested successfully: inside an interactive Slurm allocation, extract one subject into that compute node's `/tmp`. Subject `s1366` yielded the CT plus 117 segmentation files (118 files, 49 MB); the sample was removed after the check. For example:

  ```bash
  srun --partition=mesonet --account="$SLURM_ACCOUNT" --time=00:10:00 \
    --cpus-per-task=1 --mem=4G --pty /bin/bash

  archive="$HOME/prjiav/datasets/TotalSegmentator-v3/Totalsegmentator_dataset_v300.zip"
  stage="/tmp/tsv3-${SLURM_JOB_ID}-s1366"
  mkdir -p "$stage"
  unzip -q "$archive" 'Totalsegmentator_dataset_v300/s1366/*' -d "$stage"
  du -sh "$stage"
  ```

  This supports inspecting a few cases during the same Slurm job. It does not provide persistent full-dataset storage. The full uncompressed dataset is about 48.8 GiB, nearly all the approximately 49 GiB then free on `/tmp`; do not unpack all scans there.
- Juliet's `/project/<assigned-project>` path did not exist when checked. The current storage is `$HOME/prjiav`; verify the site's current storage guidance before placing future datasets there.
- MesoNET's docs mention `/scratch_l/$USER`, but on the allocated `juliet3` node this session found `/var/scratch_l` owned by root and not writable by the allocated user; the available `/tmp` did not have enough free space for the full 52.3 GB extraction. Ask MesoNET support which project or scratch path is provisioned for this account before future staging.
- Juliet should not be the only copy of important final results; MesoNET warns that data integrity there is not guaranteed.

## Directory layout on Juliet

```text
~/prjiav/
├── containers/       # Apptainer images (.sif)
├── datasets/         # Source archives and extracted datasets; never Git
├── logs/             # Slurm and download logs
├── repos/            # Git clones, code only
├── results/          # Final/exported results
└── runs/             # Per-experiment configs and outputs
```

The existing TotalSegmentator archive destination is:
`~/prjiav/datasets/TotalSegmentator-v3/`.

## Day-to-day code flow

1. Edit and commit code in the local repository:

   ```bash
   cd ~/Bureau/Developpement/PROJ_IAV/Multi-Task-YOLO-in-3D-CT-Volumes
   git status
   git add <code-or-doc-files>
   git commit -m "Describe the change"
   git push
   ```

2. On Juliet, pull the committed code:

   ```bash
   ssh "$JULIET_LOGIN"@juliet.mesonet.fr
   cd ~/prjiav/repos/Multi-Task-YOLO-in-3D-CT-Volumes
   git pull --ff-only
   ```

3. Keep data paths, logs, model weights, and experiment outputs under `~/prjiav/`, not inside the repository. Never commit raw CTs or generated results.

## Running work on Juliet

- Use `juliet1` to edit files, inspect small outputs, and submit/monitor Slurm jobs. Do not train or run substantial preprocessing directly on the login node.
- For an interactive GPU test, request the project's account, partition, GPU, CPU/memory, and a short time limit, for example:

  ```bash
  srun --partition=mesonet --account="$SLURM_ACCOUNT" --time=00:05:00 \
    --gres=gpu:1 --cpus-per-task=8 --mem=16G --pty /bin/bash
  ```

- For real experiments, put the same resource requests and container command in a versioned `sbatch` script. Use `apptainer exec --nv` with the image under `~/prjiav/containers/` and save output to a per-run directory under `~/prjiav/runs/`.
- Check a job with `squeue -u "$USER"`; inspect its Slurm output and record the Git commit, dataset version/checksum, seed, command, and resource request.

## Dataset handling

The first dataset is the official TotalSegmentator v3.0.0 archive from [Zenodo](https://zenodo.org/records/22688904). Keep the original ZIP and its checksum record. After download verification, inspect the archive listing and available space before extracting it. Preserve Zenodo attribution/license information. Do not start a full training run until the data layout, label meanings, split, and CT intensity conventions have been checked.

Before submitting, use the account assigned to you with `sbatch --account="$SLURM_ACCOUNT"`. Set `JULIET_LOGIN` for the SSH example.
For the extraction log, pass `--output="$HOME/prjiav/logs/ts-v3-subjects-%j.log"` to `sbatch`.
