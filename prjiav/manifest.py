"""Create deterministic grouped partitions from an explicit cohort CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def build_manifest(rows, seed):
    assignments = {}
    seen = set()
    for row in rows:
        subject = row["subject"].strip()
        patient = (row.get("patient") or "").strip()
        if not subject or subject in seen:
            raise ValueError(f"Missing or repeated subject: {subject!r}")
        seen.add(subject)
        group = f"patient:{patient}" if patient else f"subject:{subject}"
        digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") % 100
        partition = "train" if bucket < 80 else "val" if bucket < 90 else "test"
        assignments[subject] = {"partition": partition, "group": group}
    return dict(sorted(assignments.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort_csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    with args.cohort_csv.open(newline="") as cohort:
        subjects = build_manifest(csv.DictReader(cohort), args.seed)
    args.output.write_text(json.dumps({
        "seed": args.seed, "subjects": subjects,
        "subjects_without_patient_id": sum(
            item["group"].startswith("subject:") for item in subjects.values()
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
