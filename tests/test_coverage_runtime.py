import copy
import unittest

import torch

from prjiav.coverage_runtime import verify_head_only
from scripts.coverage_confirmation import coverage_summary


class CoverageRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.state = {'model': {'detector.weight': torch.ones(1), 'auxiliary.coverage.0.weight': torch.ones(1)},
                      'config': {'count': 24}, 'hu_mean': torch.zeros(1), 'hu_scale': torch.ones(1)}

    def test_only_coverage_parameters_may_change(self):
        candidate = copy.deepcopy(self.state)
        candidate['model']['auxiliary.coverage.0.weight'] *= 2
        verify_head_only(self.state, candidate)
        candidate['model']['detector.weight'] *= 2
        with self.assertRaisesRegex(ValueError, 'Non-coverage weights changed'):
            verify_head_only(self.state, candidate)

    def test_unknown_coverage_excluded_from_confusion(self):
        rows = [{'cover': [0, 1, 2, -1], 'coverage_prediction': [0, 0, 2, 1]}]
        summary = coverage_summary(rows)
        self.assertEqual(summary['confusion'], [[1, 0, 0], [1, 0, 0], [0, 0, 1]])
        self.assertEqual(summary['ignored'], 1)


if __name__ == '__main__':
    unittest.main()
