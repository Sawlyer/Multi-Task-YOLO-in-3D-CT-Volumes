"""Run the frozen dense localization protocol after a clean split audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from prjiav.dense_eval import evaluate_checkpoint
from prjiav.dense_prepare import prepare_case
from prjiav.split_audit import inventory
from prjiav.stage_zip import FILES, ROOT
from prjiav.train import average_precision


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_checkpoints(protocol, workspace):
    for model in protocol["models"]:
        path = workspace / model["checkpoint"]
        if sha256(path) != model["sha256"]:
            raise ValueError(f"{model['name']}: unexpected checkpoint SHA256")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["shape_xyz"] != model["shape_xyz"]
                or checkpoint.get("resampling", "linear") != model["resampling"]
                or checkpoint["threshold"] != model["component_threshold"]):
            raise ValueError(f"{model['name']}: parameters differ from protocol")


def verify_duplicate_review(audit, protocol, exposure):
    observed = {tuple(sorted(group)) for key in ("exact_nifti_groups_touching_test",
                "exact_voxel_groups_touching_test", "zip_size_crc_groups_touching_test")
                for group in audit[key]}
    near = {tuple(sorted(item["subjects"])) for item in audit["near_candidates"]}
    reviewed = {hashlib.sha256(",".join(group).encode()).hexdigest() for group in observed}
    test = set(audit["test_subjects"])
    if (reviewed != set(protocol["unused_duplicate_group_sha256"]) or not near <= observed
            or any(len(test.intersection(group)) != 1 or exposure.intersection(group) for group in observed)):
        raise ValueError("Unresolved CT duplicate touching the test split")


def paired(primary, baseline, seed):
    with np.load(primary) as a, np.load(baseline) as b:
        np.testing.assert_array_equal(a["subject"], b["subject"])
        np.testing.assert_array_equal(a["present"], b["present"])
        present = a["present"]
        left, right = [(np.where(f["detected"], f["scores"], np.nan), f["iou"]) for f in (a, b)]

    def ap(data, indices):
        score, iou = data
        values = [average_precision(p, s, q, .5)
                  for p, s, q in zip(present[indices].T, score[indices].T, iou[indices].T)]
        return float(np.mean([v for v in values if v is not None]))

    rng = np.random.default_rng(seed)
    samples = rng.integers(len(present), size=(500, len(present)))
    delta = [ap(left, i) - ap(right, i) for i in samples]
    all_subjects = np.arange(len(present))
    return {"delta": ap(left, all_subjects) - ap(right, all_subjects),
            "ci95": np.percentile(delta, [2.5, 97.5]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "audit", "protocol", "workspace", "partitions", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if (audit["archive_md5"] != protocol["archive_md5"] or args.archive.stat().st_size != audit["archive_size"]
            or audit["partition_counts"] != protocol["cohort_sizes"]
            or audit["scanned"] != sum(protocol["cohort_sizes"].values())):
        raise ValueError("Unresolved split audit or unexpected archive")
    if sha256(args.partitions) != protocol["development_partition_sha256"]:
        raise ValueError("Development partition SHA256 differs from protocol")
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != audit["archive_md5"]:
            raise ValueError("Archive content differs from audited archive")
    development = json.loads(args.partitions.read_text())["subjects"]
    exposure = {subject for group in development.values() for subject in group}
    for relative, digest in protocol["development_manifests"].items():
        manifest = args.workspace / relative
        if sha256(manifest) != digest:
            raise ValueError(f"Unexpected development manifest {relative}")
        exposure.update(json.loads(manifest.read_text())["subjects"])
    verify_duplicate_review(audit, protocol, exposure)
    verify_checkpoints(protocol, args.workspace)
    torch.set_num_threads(2)
    with ZipFile(args.archive) as source:
        cohort = inventory(source)
        groups = cohort["subjects"]
        test = sorted(s for s, row in groups.items() if row["partition"] == "test")
        if test != audit["test_subjects"] or exposure.intersection(test):
            raise ValueError("Test cohort mismatch or exposure in development")
        args.output.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(dir=args.output, prefix="scratch-") as workdir:
            work = Path(workdir)
            for subject in test:
                for file in FILES:
                    target = work / "native" / subject / file
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(f"{ROOT}/{subject}/{file}") as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            summary = {}
            for model in protocol["models"]:
                name = model["name"]
                data = work / name
                dest = data / "official_test"
                dest.mkdir(parents=True)
                shape = tuple(model["shape_xyz"])
                method = model["resampling"]
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futures = [pool.submit(prepare_case, work / "native", s, dest, shape, method) for s in test]
                    for future in futures:
                        future.result()
                (data / "partitions.json").write_text(json.dumps({"subjects": {"official_test": test},
                    "resampling": method}), encoding="utf-8")
                summary[name] = evaluate_checkpoint(SimpleNamespace(
                    checkpoint=args.workspace / model["checkpoint"], data=data, output=args.output / name,
                    partition="official_test", device="cuda", batch_size=protocol["batch_size"],
                    seed=protocol["bootstrap_seed"]))
                shutil.rmtree(data)
    primary = protocol["primary_model"]
    result = {"protocol_sha256": sha256(args.protocol), "audit_sha256": sha256(args.audit),
              "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
              "models": summary, "linear128_vs_linear96_ap50": paired(args.output / primary / "predictions.npz",
                  args.output / "linear96" / "predictions.npz", protocol["bootstrap_seed"])}
    with (args.output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, default=str)


if __name__ == "__main__":
    main()
