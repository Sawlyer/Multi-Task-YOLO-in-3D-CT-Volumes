import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import torch
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from prjiav.audit import audit
from prjiav.cohort import ORGANS, inventory
from prjiav.dicom import load_series
from prjiav.model import PilotModel, loss
from prjiav.prepare import model_array, prepare_subject
from prjiav.stage_zip import FILES, ROOT, stage
from prjiav.train import Cases, average_precision, iou3d
from prjiav.yolo_export import export_subject
from prjiav.yolo_volume import reconstruct


class PipelineTest(unittest.TestCase):
    def test_tiny_nifti_cohort(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            subject = root / "s0000"
            labels = subject / "segmentations"
            labels.mkdir(parents=True)
            out = root / "output"
            out.mkdir()
            image = np.full((16, 16, 16), -100, dtype=np.int16)
            mask = np.zeros_like(image, dtype=np.uint8)
            mask[4:12, 4:12, 4:12] = 1
            nib.save(nib.Nifti1Image(image, np.eye(4)), subject / "ct.nii.gz")
            for organ in ORGANS:
                nib.save(nib.Nifti1Image(mask, np.eye(4)), labels / f"{organ}.nii.gz")
            (root / "meta.csv").write_text("image_id;split\ns0000;test\n")
            self.assertEqual(inventory(root, 2026)["subjects"]["s0000"]["partition"], "test")
            report = audit(subject, out, ORGANS)
            json.dumps(report)
            self.assertEqual(report["organs"]["liver"]["box_voxel_half_open"], [[4]*3, [12]*3])
            prepare_subject(subject, out, (16, 16, 16), np.random.default_rng(42))
            with np.load(out / "s0000_crop.npz") as cropped:
                self.assertEqual(cropped["completeness"].tolist(), [1] * 4)
            self.assertEqual(len(Cases(out)), 6)
            export_subject(subject, out, out, stride=8)
            self.assertEqual((out / "s0000_00008.txt").read_text().splitlines()[0],
                             "0 0.50000000 0.50000000 0.50000000 0.50000000")

    def test_dicom_slice_order_and_rescale(self):
        with tempfile.TemporaryDirectory() as work:
            series, frame = generate_uid(), generate_uid()
            files = []
            for index in (1, 0):
                path = Path(work) / f"{index}.dcm"
                meta = FileMetaDataset()
                meta.TransferSyntaxUID = ExplicitVRLittleEndian
                ds = FileDataset(path, {}, file_meta=meta, preamble=bytes(128))
                ds.Modality = "CT"
                ds.SOPClassUID = CTImageStorage
                ds.SOPInstanceUID = generate_uid()
                ds.SeriesInstanceUID = series
                ds.FrameOfReferenceUID = frame
                ds.Rows = ds.Columns = 2
                ds.SamplesPerPixel = 1
                ds.PhotometricInterpretation = "MONOCHROME2"
                ds.BitsAllocated = ds.BitsStored = 16
                ds.HighBit = 15
                ds.PixelRepresentation = 1
                ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
                ds.ImagePositionPatient = [0, 0, 3 * index]
                ds.PixelSpacing = [2, 1]
                ds.RescaleSlope = index + 1
                ds.RescaleIntercept = -100
                ds.PixelData = np.full((2, 2), 25, dtype="<i2").tobytes()
                ds.save_as(path, enforce_file_format=True)
                files.append(path)
            volume, affine = load_series(files)
            np.testing.assert_array_equal(volume[0, 0], [-75, -50])
            np.testing.assert_array_equal(affine[:3, 2], [0, 0, 3])

    def test_backward_with_unknown_labels(self):
        batch = {
            "image": torch.randn(1, 1, 16, 16, 16),
            "present": torch.full((1, 4), -1),
            "boxes": torch.zeros((1, 4, 6)),
            "completeness": torch.full((1, 4), -1),
            "quality": torch.tensor([2]),
        }
        for mode in ("2.5d", "3d"):
            with self.subTest(mode=mode):
                model = PilotModel(mode)
                prediction = model(batch["image"])
                objective = loss(prediction, batch)
                objective.backward()
                self.assertTrue(torch.isfinite(objective).item())
                self.assertEqual(prediction[0].shape, (1, 4, 6))

    def test_fixed_slot_ap(self):
        box = np.array([[0, 0, 0, 1, 1, 1]])
        overlaps = iou3d(box, box)
        np.testing.assert_allclose(overlaps, [1])
        self.assertEqual(average_precision(np.array([1]), np.array([0.8]), overlaps, 0.5), 1)

    def test_suppressed_detections_reduce_recall(self):
        ap = average_precision(np.array([1, 1, -1]), np.array([0.7, np.nan, 0.9]), np.ones(3), 0.5)
        self.assertAlmostEqual(ap, 51 / 101)

    def test_slice_reconstruction_keeps_strongest_run(self):
        box, score = reconstruct([(0, 0.4, [.2, .3, .5, .6]), (0, 0.3, [0, 0, 1, 1]),
                                  (4, 0.6, [.1, .2, .6, .7]), (12, 0.8, [0, 0, 1, 1])], 13, 4)
        np.testing.assert_allclose(box, [.1, .2, 0, .6, .7, 6.5 / 13])
        self.assertEqual(score, 0.6)
        np.testing.assert_allclose(reconstruct([(12, 0.8, [0, 0, 1, 1])], 13, 4)[0],
                                   [0, 0, 10.5 / 13, 1, 1, 1])
        self.assertIsNone(reconstruct([], 13, 4))

    def test_absolute_intensity_survives_resizing(self):
        volume = np.linspace(-500, 300, 11 * 13 * 15, dtype=np.float32).reshape(11, 13, 15)
        original = model_array(volume, (5, 6, 8)).astype(np.float32)
        shifted = model_array(volume + 200, (5, 6, 8)).astype(np.float32)
        np.testing.assert_allclose(shifted - original, 0.1, atol=2e-4)

    def test_crop_distinguishes_outside_from_unknown(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            subject = root / "s0000"
            labels = subject / "segmentations"
            labels.mkdir(parents=True)
            affine = np.eye(4)
            nib.save(nib.Nifti1Image(np.zeros((16, 16, 16), dtype=np.int16), affine),
                     subject / "ct.nii.gz")
            for organ, region in zip(ORGANS, (np.s_[4:12, 4:12, 4:12], np.s_[0:0],
                                              np.s_[0:5, 4:12, 1:4], np.s_[4:12, 4:12, 12:14])):
                mask = np.zeros((16, 16, 16), dtype=np.uint8)
                mask[region] = 1
                nib.save(nib.Nifti1Image(mask, affine), labels / f"{organ}.nii.gz")
            prepare_subject(subject, root, (16, 16, 16), np.random.default_rng(42))
            with np.load(root / "s0000_crop.npz") as case:
                np.testing.assert_array_equal(case["completeness"], [1, -1, -1, 2])
                np.testing.assert_array_equal(case["present"], [1, -1, 1, 0])

    def test_stage_zip_excludes_test_and_detects_duplicate_members(self):
        import gzip

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "data.zip"
            subjects = {"s0000": ("train", b"a"), "s0001": ("val", b"b"),
                        "s0002": ("test", b"c"), "s0003": ("train", b"c")}
            with ZipFile(archive, "w") as source:
                source.writestr(f"{ROOT}/meta.csv", "image_id;split\n" + "".join(
                    f"{subject};{split}\n" for subject, (split, _) in subjects.items()
                ))
                for subject, (_, data) in subjects.items():
                    for file in FILES:
                        source.writestr(f"{ROOT}/{subject}/{file}", gzip.compress(data, mtime=0))
            stage(archive, root / "out", 1, 1, 2026)
            manifest = json.loads((root / "out/manifest.json").read_text())
            self.assertEqual(set(manifest["subjects"]), {"s0000", "s0001"})
            self.assertEqual(manifest["archive_ct_size_crc_candidates"], [["s0002", "s0003"]])
            self.assertFalse((root / "out/s0002").exists())


if __name__ == "__main__":
    unittest.main()
