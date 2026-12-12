"""Inventory an extracted TotalSegmentator dataset and generate a subject split."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import re

from prjiav.manifest import build_manifest

ORGANS = ("liver", "kidney_left", "kidney_right", "spleen")


def inventory_entries(metadata, subject_names, has_file, seed):
    columns = []
    patient_map = {}
    official = {}
    if metadata is not None:
        with metadata as stream:
            delimiter = ";" if ";" in stream.readline() else ","
            stream.seek(0)
            reader = csv.DictReader(stream, delimiter=delimiter)
            columns = reader.fieldnames or []
            for row in reader:
                subject = (row.get("image_id") or "").strip()
                if not subject:
                    continue
                if subject in official:
                    raise ValueError(f"Duplicate metadata row for {subject}")
                split = (row.get("split") or "").strip().lower()
                official[subject] = {"validation": "val", "valid": "val"}.get(split, split)
                patient_map[subject] = row.get("patient_id")
    rows = []
    missing = Counter()
    count = 0
    for subject in sorted(subject_names):
        if not re.fullmatch(r"s\d+", subject):
            continue
        count += 1
        if not has_file(subject, "ct.nii.gz"):
            missing["ct"] += 1
            continue
        rows.append({"subject": subject, "patient": patient_map.get(subject)})
        for organ in ORGANS:
            if not has_file(subject, f"segmentations/{organ}.nii.gz"):
                missing[organ] += 1
    assignments = build_manifest(rows, seed)
    uses_official = "split" in columns
    if uses_official:
        groups = {}
        for subject, item in assignments.items():
            partition = official.get(subject)
            if partition not in {"train", "val", "test"}:
                raise ValueError(f"Invalid official partition for {subject}: {partition!r}")
            item["partition"] = partition
            previous = groups.setdefault(item["group"], partition)
            if previous != partition:
                raise ValueError(f"Official partition crosses group {item['group']}")
    split_source = "official" if uses_official else "seeded_group_hash"
    if uses_official and "val" not in official.values():
        # Keep the published test split intact and reserve validation from train.
        train_rows = [row for row in rows if official[row["subject"]] == "train"]
        for subject, item in build_manifest(train_rows, seed).items():
            if item["partition"] == "val":
                assignments[subject]["partition"] = "val"
        split_source = "official_test_with_seeded_validation_from_train"
    return {
        "seed": seed,
        "split_source": split_source,
        "subjects": assignments,
        "subject_directories": count,
        "metadata_columns": columns,
        "file_counts_missing": dict(missing),
        "partition_counts": dict(Counter(item["partition"] for item in assignments.values())),
        "subjects_without_patient_id": sum(
            item["group"].startswith("subject:") for item in assignments.values()
        ),
    }


def inventory(root, seed):
    metadata = root / "meta.csv"
    subjects = [item.name for item in root.iterdir() if item.is_dir()]
    stream = metadata.open(newline="", encoding="utf-8-sig") if metadata.is_file() else None
    return inventory_entries(stream, subjects, lambda subject, file: (root / subject / file).is_file(), seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    args.output.write_text(json.dumps(inventory(args.root, args.seed), indent=2) + "\n")


if __name__ == "__main__":
    main()
