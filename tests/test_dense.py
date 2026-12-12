import unittest

import numpy as np
import torch

from prjiav.dense_coverage import axial_crops
from prjiav.dense_model import DenseModel, component_boxes, dense_loss, windows
from prjiav.dense_prepare import resize
from prjiav.dense_train import mask_targets
from prjiav.external_benchmark import from_center, xyzwhd


class DensePipelineTest(unittest.TestCase):
    def test_external_box_format_preserves_different_xyz_axes(self):
        bounds = np.array([.15, .20, .30, .65, .60, .90])
        center = xyzwhd(bounds)
        zxy = center[[2, 0, 1, 5, 3, 4]]
        np.testing.assert_allclose(zxy, [.60, .40, .40, .60, .50, .40])
        np.testing.assert_allclose(from_center(zxy[[1, 2, 0, 4, 5, 3]]), bounds)

    def test_components_use_half_open_xyz_grid(self):
        maps = np.zeros((4, 6, 8, 10), dtype=np.float32)
        maps[1, 1:4, 2:6, 3:8] = .8
        maps[1, 5, 0, 0] = .99
        boxes, scores, detected = component_boxes(maps, .5)
        self.assertEqual(detected.tolist(), [False, True, False, False])
        np.testing.assert_allclose(boxes[1], [.3, .25, 1 / 6, .8, .75, 4 / 6])
        self.assertAlmostEqual(float(scores[1]), .8, places=6)

    def test_alignment_and_coverage_crops(self):
        mask = np.zeros((24, 16, 20), dtype=np.uint8)
        mask[8:16, 4:8, 5:9] = 1
        down = resize(mask, (12, 8, 10), 0)
        expected = np.zeros_like(down)
        expected[4:8, 2:4, 2:4] = 1
        np.testing.assert_array_equal(down, expected)
        outcomes = axial_crops(mask, np.random.default_rng(2027))
        self.assertEqual([x[2] for x in outcomes], [0, 1, 2])
        for start, stop, _, fraction in outcomes:
            self.assertAlmostEqual(mask[start:stop].sum() / mask.sum(), fraction)
        mask[0, 4, 5] = 1
        self.assertEqual(axial_crops(mask, np.random.default_rng(2027)), [])

    def test_unknown_organ_has_no_dense_loss_gradient(self):
        image = torch.zeros((1, 16, 16, 16), dtype=torch.int16)
        model = DenseModel()
        model.eval()
        shifted = torch.arange(4, dtype=torch.uint8).view(1, -1, 1, 1, 1)
        labels = torch.zeros_like(image, dtype=torch.uint8)
        labels[:, 4:12, 4:12, 4:12] = 1
        logits = model(windows(image))
        logits.retain_grad()
        loss = dense_loss(logits, mask_targets(labels, shifted), torch.tensor([[True, False, False, False]]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(torch.count_nonzero(logits.grad[:, 0]).item(), 0)
        self.assertEqual(torch.count_nonzero(logits.grad[:, 1:]).item(), 0)


if __name__ == "__main__":
    unittest.main()
