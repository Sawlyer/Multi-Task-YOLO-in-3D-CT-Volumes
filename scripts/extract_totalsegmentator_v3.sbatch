#!/bin/bash
#SBATCH -p mesonet
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 24:00:00
#SBATCH -J ts-v3-subjects
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$HOME/prjiav/datasets/TotalSegmentator-v3"
grep -Fxq 'md5=0728beea76475e92cdb3160e228265d1' DOWNLOAD_VERIFIED.txt
flock -n .extract-subjects.lock python3 - <<'PY'
from collections import defaultdict
from pathlib import Path, PurePosixPath
import os
import shutil
import zipfile

root = Path("ready/Totalsegmentator_dataset_v300")
root.mkdir(parents=True, exist_ok=True)
stage = root.parent / (".stage-" + os.environ["SLURM_JOB_ID"])
stage.mkdir()
subjects = defaultdict(list)
metadata = []

def copy_member(info, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(info) as source, target.open("wb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)

with zipfile.ZipFile("Totalsegmentator_dataset_v300.zip") as archive:
    for info in archive.infolist():
        if info.is_dir():
            continue
        parts = PurePosixPath(info.filename).parts
        if parts[0] != root.name or ".." in parts or len(parts) < 2:
            raise ValueError(info.filename)
        if len(parts) == 2:
            metadata.append((info, parts[1]))
        else:
            subjects[parts[1]].append((info, parts[2:]))
    if len(subjects) != 1939:
        raise ValueError(f"Unexpected subject count: {len(subjects)}")
    for info, name in metadata:
        copy_member(info, stage / name)
        (stage / name).replace(root / name)
    order = sorted(subjects, key=lambda subject: (subject != "s1366", subject))
    for index, subject in enumerate(order, 1):
        if not (root / subject).exists():
            for info, parts in subjects[subject]:
                copy_member(info, (stage / subject).joinpath(*parts))
            (stage / subject).rename(root / subject)
        print(f"{index}/{len(subjects)} {subject}")
    (stage / "EXTRACTION_COMPLETE").write_text(f"{len(subjects)} subjects\n")
    (stage / "EXTRACTION_COMPLETE").replace(root.parent / "EXTRACTION_COMPLETE")
stage.rmdir()
PY
