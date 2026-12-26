import unittest

import numpy as np
import torch

from prjiav.audit import mask_geometry
from scripts.coverage_head_cache import axial_extents, crop_targets, train_cuts
from scripts.train_coverage_head import ARMS, criterion


class CoverageHeadCacheTest(unittest.TestCase):
    def test_axial_extents_match_direct_geometry(self):
        mask=np.zeros((10,12,16),dtype=bool)
        mask[2:6,3:5,3:9]=True
        mask[6:9,7:11,9:13]=True
        absent=np.zeros_like(mask)
        extents=[axial_extents(mask),axial_extents(absent)]
        for start,stop in [(0,16),(2,9),(8,15),(13,16)]:
            crop=mask[:,:,start:stop]
            cover,present,boxes=crop_targets(extents,start,stop,crop.shape)
            if crop.any():
                expected=(np.asarray(mask_geometry(crop)['box_voxel_half_open'])/crop.shape).ravel()
                np.testing.assert_array_equal(boxes[0],expected)
                self.assertEqual(present[0],1)
                self.assertEqual(cover[0],0 if crop.sum()==mask.sum() else 1)
            else:
                self.assertEqual(cover[0],2)
                self.assertEqual(present[0],-1)
                self.assertEqual(boxes[0],[0.]*6)
            self.assertEqual(cover[1],-1)
        cuts=train_cuts(16,extents,np.random.default_rng(42))
        self.assertIn((0,16),cuts)
        self.assertTrue(all(0<=a<b<=16 for a,b in cuts))

    def test_losses_finite_and_trainable(self):
        labels=torch.tensor([0,1,2,1])
        logits=torch.randn(4,3,requires_grad=True)
        for arm in ARMS:
            loss=criterion(logits,labels,torch.zeros_like(logits),torch.ones(3),arm)
            self.assertTrue(torch.isfinite(loss))
            grad=torch.autograd.grad(loss,logits)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue(grad.abs().sum()>0)


if __name__=='__main__':
    unittest.main()
