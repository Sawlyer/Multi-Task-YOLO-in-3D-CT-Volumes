import unittest

import numpy as np
import torch

from prjiav.fast_filter import input_slice, input_triplet, native_box, assemble, SharedHeads, coverage_rule


class FastFilterTest(unittest.TestCase):
    def test_native_coordinate_conversion(self):
        np.testing.assert_allclose(native_box([.2,.3,.4,.7],"yx"), [.3,.2,.7,.4])
        np.testing.assert_allclose(native_box([.2,.3,.4,.7],"flip"), [.3,.6,.7,.8])
        image=np.arange(12,dtype=np.float32).reshape(3,4)
        expected=input_slice(image,"yx")[::-1,::-1]
        np.testing.assert_array_equal(input_slice(image,"flip"),expected)

    def test_triplet_repeats_boundary(self):
        volume=np.arange(36,dtype=np.float32).reshape(3,4,3)
        triplet=input_triplet(volume,0,"flip")
        np.testing.assert_array_equal(triplet[:,:,0],triplet[:,:,1])
        np.testing.assert_array_equal(triplet[:,:,2],input_slice(volume[:,:,1],"flip")[:,:,0])

    def test_gap_and_confidence(self):
        a=[(2,.8,[.2,.2,.5,.5]),(4,.7,[.1,.2,.6,.5]),(5,.01,[0,0,1,1])]
        p=assemble(a,10,.1,1)
        np.testing.assert_allclose(p["box"],[.1,.2,.2,.6,.5,.5])
        self.assertEqual(p["planes"],2)
        self.assertIsNone(assemble(a,10,.9))
        self.assertEqual(coverage_rule(None),"indeterminate")
        self.assertEqual(coverage_rule(p),"covered_proxy")

    def test_shared_auxiliary_gradients(self):
        model=SharedHeads(16,123,10)
        c,q=model(torch.randn(2,16),torch.randn(2,4,10),torch.randn(2,123))
        self.assertEqual(c.shape,(2,4,3))
        self.assertEqual(q.shape,(2,5))
        (c.square().mean()+q.square().mean()).backward()
        self.assertGreater(model.shared[0].weight.grad.abs().sum().item(),0)


if __name__=="__main__":
    unittest.main()
