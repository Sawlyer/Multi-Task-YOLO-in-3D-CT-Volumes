"""Audit exact and approximate CT duplicates against the official test split."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from prjiav.cohort import inventory_entries
from prjiav.resampling import resize
from prjiav.stage_zip import FILES, ROOT


def inventory(source):
    names = source.namelist()
    members = set(names)
    if len(members) != len(names):
        raise ValueError("Repeated ZIP member names")
    subjects = {name.split("/")[1] for name in members if name.startswith(f"{ROOT}/") and name.count("/") >= 2}
    meta = io.StringIO(source.read(f"{ROOT}/meta.csv").decode("utf-8-sig"))
    result = inventory_entries(meta, subjects, lambda s, f: f"{ROOT}/{s}/{f}" in members, 2027)
    if not result["split_source"].startswith("official"):
        raise ValueError("Official split required")
    return result


def signature(source, subject):
    info = source.getinfo(f"{ROOT}/{subject}/ct.nii.gz")
    payload = gzip.decompress(source.read(info))
    digest = hashlib.sha256(payload).hexdigest()
    image = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(payload))
    values = np.ascontiguousarray(image.get_fdata(dtype=np.float32), dtype="<f4")
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError(f"{subject}: expected finite 3D CT")
    voxel_hash = hashlib.sha256(np.asarray(values.shape, dtype="<i8").tobytes())
    voxel_hash.update(memoryview(values))
    sketch = resize(values, (24, 24, 24), 1).clip(-1000, 1000).ravel()
    return subject, (info.file_size, info.CRC), digest, voxel_hash.hexdigest(), sketch


def groups_with_test(records, key, test):
    groups = defaultdict(list)
    for row in records:
        groups[row[key]].append(row[0])
    return [members for members in groups.values() if len(members) > 1 and test.intersection(members)]


def near_matches(records, test, min_correlation=.97, max_mean_delta=100.):
    data = np.stack([r[-1] for r in records])
    centered = data - data.mean(1, keepdims=True)
    normalized = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    ids = {row[0]: i for i, row in enumerate(records)}
    checked = set()
    high_correlation, candidates = [], []
    for subject in sorted(test):
        i = ids[subject]
        correlations = normalized @ normalized[i]
        for j in np.flatnonzero(correlations >= min_correlation):
            pair = tuple(sorted((i, j)))
            if i == j or pair in checked:
                continue
            checked.add(pair)
            delta = float(np.abs(data[i] - data[j]).mean())
            match = {"subjects": [subject, records[j][0]], "correlation": float(correlations[j]),
                     "mean_absolute_hu": delta}
            high_correlation.append(match)
            if delta <= max_mean_delta:
                candidates.append(match)
    return high_correlation, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with args.archive.open("rb") as stream:
        md5 = hashlib.file_digest(stream, "md5").hexdigest()
    if md5 != "0728beea76475e92cdb3160e228265d1":
        raise ValueError(f"Unexpected archive MD5 {md5}")
    with ZipFile(args.archive) as source:
        master = inventory(source)
        subjects = master["subjects"]
        test = {s for s, row in subjects.items() if row["partition"] == "test"}
        missing = [s for s in sorted(test) if any(f"{ROOT}/{s}/{f}" not in source.NameToInfo for f in FILES)]
    if len(test) != 109 or missing:
        raise ValueError(f"Unexpected official split: {len(test)} test, missing inputs: {missing}")
    print(f"MD5 verified; {len(subjects)} subjects, {len(test)} official test", flush=True)
    with ZipFile(args.archive) as source, ThreadPoolExecutor(args.workers) as pool:
        records = []
        job = partial(signature, source)
        for index, row in enumerate(pool.map(job, sorted(subjects)), 1):
            records.append(row)
            if index % 100 == 0:
                print(f"Fingerprints {index}/{len(subjects)}", flush=True)
    exact_nifti = groups_with_test(records, 2, test)
    exact_voxels = groups_with_test(records, 3, test)
    high_correlation, candidates = near_matches(records, test)
    output = {"archive_md5": md5, "archive_size": args.archive.stat().st_size,
              "partition_counts": master["partition_counts"], "test_subjects": sorted(test),
              "scanned": len(records), "zip_size_crc_groups_touching_test": groups_with_test(records, 1, test),
              "exact_nifti_groups_touching_test": exact_nifti, "exact_voxel_groups_touching_test": exact_voxels,
              "near_criteria": {"grid": [24, 24, 24], "min_correlation": .97, "max_mean_absolute_hu": 100.},
              "near_high_correlation": high_correlation, "near_candidates": candidates,
              "clear_for_evaluation": not (exact_nifti or exact_voxels or candidates)}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2)
    print(f"Exact NIfTI {len(exact_nifti)}, exact voxels {len(exact_voxels)}, near {len(candidates)}", flush=True)


if __name__ == "__main__":
    main()
