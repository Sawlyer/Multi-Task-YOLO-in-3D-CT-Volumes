import unittest

import numpy as np

from prjiav.coverage_geometry import apply_geometry, geometry_features, predict_proba


class GeometryCoverageTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(count=40, threshold=.1, gap=0, mode="baseline")
        self.row = dict(coverage_logits=[[2., 1., -3.]] * 4,
                        coverage_prediction=[0] * 4, hu_prediction=3, hu_logits=[0.] * 5,
                        detections=[[(0, .8, [.2, .2, .4, .4]), (1, .5, [.2, .2, .4, .4])], [], [], []])

    def test_features_finite_and_invariant_to_common_logit_shift(self):
        features = geometry_features(self.row, self.config)
        shifted = dict(self.row, coverage_logits=[[12., 11., 7.]] * 4)
        np.testing.assert_allclose(features, geometry_features(shifted, self.config))
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(features.shape, (4, 40))

    def test_correction_changes_coverage_fields_only(self):
        bundle = dict(config=self.config, mode="geometry", residual=True, mean=[0.] * 40,
                      scale=[1.] * 40, layers=[dict(weight=[[0.] * 40] * 3, bias=[0., 4., 0.])])
        corrected = apply_geometry(self.row, bundle)
        self.assertEqual(corrected["coverage_prediction"], [1] * 4)
        for field in ("detections", "hu_prediction", "hu_logits"):
            self.assertEqual(corrected[field], self.row[field])
        np.testing.assert_allclose(predict_proba(self.row, bundle).sum(-1), np.ones(4))


if __name__ == "__main__":
    unittest.main()
