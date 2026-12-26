import unittest

import numpy as np

from prjiav.coverage_calibration import predict_coverage


class CoverageCalibrationTest(unittest.TestCase):
    def test_identity_and_global_bias_preserve_organ_axis(self):
        logits = np.array([[1., .9, 0.], [3., 1., 0.], [0., .1, 2.], [0., 2., 1.]])
        np.testing.assert_array_equal(predict_coverage(logits, {'method': 'identity'}), [0, 0, 2, 1])
        config = {'method': 'global_bias', 'bias': [0., .2, 0.]}
        np.testing.assert_array_equal(predict_coverage(logits, config), [1, 0, 2, 1])

    def test_uncertainty_rule_requires_presence(self):
        logits = np.array([[1., .95, 0.], [1., .95, 0.], [5., 0., 0.], [0., 0., 5.]])
        config = {'method': 'uncertain_partial', 'thresholds': [.8, .2]}
        np.testing.assert_array_equal(predict_coverage(logits, config, [True, False, False, True]), [1, 2, 0, 2])
        with self.assertRaises(ValueError):
            predict_coverage(logits, config)


if __name__ == '__main__':
    unittest.main()
