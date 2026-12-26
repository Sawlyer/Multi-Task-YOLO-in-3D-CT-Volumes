import unittest

import torch

from prjiav.research_architecture import AxialCoverageResidual


class AxialCoverageResidualTest(unittest.TestCase):
    def test_zero_initial_residual_and_variable_slice_count(self):
        torch.manual_seed(2032)
        head = AxialCoverageResidual()
        for count in (8, 12, 16, 20, 24, 26, 32, 40, 48):
            output = head(torch.randn(2, count, 256), torch.rand(2, 4, count))
            self.assertEqual(output.shape, (2, 4, 3))
            self.assertEqual(output.count_nonzero().item(), 0)

    def test_gradients_to_shared_features_after_initial_update(self):
        torch.manual_seed(2032)
        head = AxialCoverageResidual()
        visual = torch.randn(2, 24, 256, requires_grad=True)
        confidence = torch.rand(2, 4, 24, requires_grad=True)
        with torch.no_grad():
            head.readout.weight.normal_(0, .01)
        head(visual, confidence).sum().backward()
        self.assertGreater(visual.grad.abs().sum().item(), 0)
        self.assertGreater(confidence.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
