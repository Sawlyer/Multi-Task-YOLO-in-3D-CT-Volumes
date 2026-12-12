# Project instructions

## Project context

This repository is the code repository for the PRJIAV project **Multi-Task YOLO for Quality Control and Anatomical Localization in 3D CT Volumes**. It is currently only a GitHub bootstrap repository; do not assume that a model, data pipeline, or training code already exists.

The longer research-chat export in `../projet_recherche_yolo_ct_chat.md` is exploratory and may contain unverified claims. The email copied in `../info.txt` is the current source for the initial software and datasets. The meeting notes dated 2026-12-09 in that file are tentative hypotheses, not approved requirements. Confirm scientific choices with the project supervisor before treating them as fixed.

## Data and provenance

- Start with TotalSegmentator dataset v3.0.0, Zenodo record `10.5281/zenodo.22688904` (1,939 CT images; archive 37.4 GB; CC BY 4.0). Cite the dataset paper and preserve the source/version and checksum in experiment metadata.
- The dataset belongs outside Git. Never add scans, extracted datasets, predictions, checkpoints, or credentials to a commit.
- The dataset archive is on Juliet at `$HOME/prjiav/datasets/TotalSegmentator-v3/Totalsegmentator_dataset_v300.zip`; its MD5 was verified as `0728beea76475e92cdb3160e228265d1` on 2026-12-09. A partial extraction remains under `extracted/` after a stalled job; it has no completion marker and must not be used.
- A one-subject extraction from the ZIP into compute-node `/tmp` was successfully demonstrated for subject `s1366` (118 files, 49 MB), then cleaned up. This is a practical route for sample-level inspection during a Slurm allocation, not persistent dataset storage.
- AbdomenCT-1K is a possible later dataset; access requires a separate application. Do not fetch it or assume access has been granted.
- The 2026-12-09 notes suggest inspecting CT intensity/HU conversion and possibly using femur completeness as an initial task. Treat those as ideas to discuss, not locked project scope.

## Local and Juliet workflow

- Local workspace: `~/Bureau/Developpement/PROJ_IAV`.
- Canonical code remote: `https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes.git`.
- Use your assigned Juliet login and Slurm account. The partition is `mesonet`.
- Juliet project root currently in use: `$HOME/prjiav`. On 2026-12-09, `/project/<assigned-project>` was not present on Juliet, and `quota -s` reported no quota. Recheck storage paths and available space before moving or duplicating large data. The old remote extraction helper is disabled until a suitable destination is identified.
- MesoNET documentation describes `/scratch_l/${USER}`, but on the allocated `juliet3` node this session found only `/var/scratch_l`, which was root-owned and not writable by the user. Recheck with MesoNET support before relying on local scratch. The first monolithic extraction stalled on NFS. The replacement extracts into home by subject and publishes each subject after all its files have been read successfully. See WORKFLOW.md for the active job and dataset paths.
- Treat Juliet as active-compute storage, not the only backup: MesoNET warns that data integrity on Juliet is not guaranteed. Keep reproducible source data and important final results backed up in an approved persistent location.
- Juliet login node `juliet1` is for file management and job submission only. Run training, preprocessing that needs significant resources, and GPU checks inside a Slurm allocation.
- Validated container: `$HOME/prjiav/containers/pytorch_25.09-py3.sif`. Use Apptainer with `--nv` inside a Slurm job to expose the allocated GPU.
- Keep code under version control. Keep datasets, logs, run outputs, and model weights in the Juliet workspace, outside the Git repository. Sync code with Git; do not sync full datasets through Git or add them to GitHub.

## Implementation discipline

- Before choosing a model or annotation format, inspect the dataset archive structure and a few representative CT/label pairs, then record the verified conventions.
- Keep preprocessing, annotations, model code, training scripts, and evaluation scripts separable and documented.
- Make experiments reproducible: record Git commit, dataset version/checksum, split definition, random seed, container version, Slurm resources, and command-line configuration.
- Use short Slurm jobs for smoke tests before long training runs. Never run heavy compute directly on `juliet1`.
- Do not claim a method, metric, or result is validated unless the corresponding experiment has actually run and its outputs have been checked.
