"""Inventory the official ZIP and extract only the CT and four masks for a pilot."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import tempfile
from zipfile import ZipFile

from prjiav.cohort import ORGANS, inventory_entries


ROOT = "Totalsegmentator_dataset_v300"
FILES = ("ct.nii.gz", *(f"segmentations/{organ}.nii.gz" for organ in ORGANS))


def identical_groups(index):
    return [sorted(subjects) for subjects in index.values() if len(subjects) > 1]


def stage(archive, output, train, val, seed, exclude=()):
    if output.exists():
        raise FileExistsError(output)
    with ZipFile(archive) as source:
        names = source.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Repeated ZIP member names")
        subjects = {name.split("/")[1] for name in names if name.startswith(f"{ROOT}/")
                    and name.count("/") >= 2}
        members = set(names)
        metadata = io.StringIO(source.read(f"{ROOT}/meta.csv").decode("utf-8-sig"))
        full = inventory_entries(metadata, subjects,
                                 lambda s, file: f"{ROOT}/{s}/{file}" in members, seed)
        if not full["split_source"].startswith("official"):
            raise ValueError("Official split required")
        fingerprints = defaultdict(list)
        for subject in full["subjects"]:
            info = source.getinfo(f"{ROOT}/{subject}/ct.nii.gz")
            fingerprints[info.file_size, info.CRC].append(subject)
        candidates = identical_groups(fingerprints)
        excluded = {subject for group in candidates for subject in group} | set(exclude)
        rng = random.Random(seed)
        selected = {}
        for partition, count in (("train", train), ("val", val)):
            eligible = sorted(subject for subject, item in full["subjects"].items()
                              if item["partition"] == partition and subject not in excluded
                              and all(f"{ROOT}/{subject}/{file}" in members for file in FILES))
            for subject in sorted(rng.sample(eligible, count)):
                selected[subject] = full["subjects"][subject]
        required = sum(source.getinfo(f"{ROOT}/{s}/{file}").file_size
                       for s in selected for file in FILES)
        output.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output.parent).free < required:
            raise OSError(f"Pilot requires {required} bytes of free space")
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            work = Path(temp) / "ready"
            work.mkdir()
            payloads = defaultdict(list)
            for subject in selected:
                for file in FILES:
                    path = work / subject / file
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(f"{ROOT}/{subject}/{file}") as src, path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                with gzip.open(work / subject / FILES[0], "rb") as scan:
                    payloads[hashlib.file_digest(scan, "sha256").hexdigest()].append(subject)
            duplicates = identical_groups(payloads)
            if duplicates:
                raise ValueError(f"Identical decompressed NIfTI files in the pilot: {duplicates}")
            with (work / "meta.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("image_id", "split"))
                writer.writerows((subject, item["partition"]) for subject, item in selected.items())
            manifest = {
                "seed": seed, "subjects": selected, "partition_counts": {"train": train, "val": val, "test": 0},
                "split_source": full["split_source"], "archive": archive.name,
                "archive_size_bytes": archive.stat().st_size, "staged_size_bytes": required,
                "archive_ct_size_crc_candidates": candidates,
                "explicitly_excluded_subjects": sorted(exclude),
                "pilot_ct_nifti_sha256": {values[0]: digest for digest, values in payloads.items()},
            }
            for name, value in (("manifest.json", manifest), ("inventory.json", full)):
                (work / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
            work.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--val", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                        help="Do not sample any subjects listed in this earlier manifest")
    args = parser.parse_args()
    if min(args.train, args.val) < 0 or args.train + args.val == 0:
        parser.error("counts must be nonnegative and at least one must be positive")
    excluded = {subject for path in args.exclude_manifest
                for subject in json.loads(path.read_text())["subjects"]}
    stage(args.archive, args.output, args.train, args.val, args.seed, excluded)


if __name__ == "__main__":
    main()
