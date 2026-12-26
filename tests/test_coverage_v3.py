import unittest

import numpy as np
import torch

from prjiav.coverage_v3_adjust import adjust_segment
from prjiav.coverage_v3_cube import CubeCoverage,depth_resize
from prjiav.coverage_v3_dense import cascade_probability
from prjiav.coverage_v3_features import native_indices,profile_indices,interpolate_profile
from prjiav.coverage_v3_model import SideCoverageNet,output_probability
from prjiav.coverage_v3_seg import FaceMaskHead,segmentation_loss,mask_summary
from scripts.coverage_v3_sides import labels


class CoverageV3Tests(unittest.TestCase):
    def test_mask_head_and_unknown_organs(self):
        model=FaceMaskHead(24)
        maps=(torch.randn(2,32,40,40),torch.randn(2,24,20,20),torch.randn(2,16,10,10))
        logits=model(maps);logits.retain_grad();target=torch.zeros_like(logits);known=torch.tensor([[True,False,True,False]]*2)
        loss=segmentation_loss(logits,target,known);loss.backward()
        self.assertEqual(logits.shape,(2,4,40,40))
        self.assertEqual(mask_summary(logits.detach()).shape,(2,4,11))
        self.assertEqual(float(logits.grad[:,1].abs().sum()),0.)

    def test_sparse_profile_preserves_faces_and_sampled_points(self):
        ids=native_indices(10,110);self.assertEqual((ids[0],ids[-1]),(10,109))
        selected=profile_indices(42);values=np.arange(len(selected),dtype=np.float32)[:,None,None]
        result=interpolate_profile(values,42);self.assertTrue(np.allclose(result[selected],values))
        self.assertTrue(np.allclose(interpolate_profile(result[selected],42),result))

    def test_missing_side_labels(self):
        m=np.array([0,2,2,2,0]);empty=np.zeros(5)
        cover,sides=labels([m,empty],2,5)
        self.assertEqual(cover,[1,-1]);self.assertEqual(sides,[[1,0],[-1,-1]])

    def test_side_hierarchy_normalized(self):
        inputs=dict(visual=torch.randn(1,42,256),evidence=torch.rand(1,42,4,6),segment=torch.rand(1,42,4,11),positions=torch.linspace(0,1,42)[None],physical=torch.randn(1,4),head=torch.randn(1,4,42),base_logits=torch.randn(1,4,3))
        out=SideCoverageNet()(inputs);self.assertEqual(out['missing'].shape,(1,4,2))
        self.assertTrue(torch.allclose(output_probability(out,.2,.5).sum(-1),torch.ones(1,4)))

    def test_cube_segmentation_and_resize(self):
        planes=np.arange(4*3*3,dtype=np.float32).reshape(4,3,3);self.assertEqual(depth_resize(planes,0,4,2).shape,(2,3,3))
        model=CubeCoverage();out=model(torch.zeros(1,64,64,64,dtype=torch.int16),torch.zeros(1,4,42),torch.zeros(1,4),torch.zeros(1,4,3))
        self.assertEqual(out['masks'].shape,(1,4,32,32,32));self.assertTrue(torch.allclose(out['hierarchy'].sum(-1),torch.ones(1,4)))

    def test_adjustment_and_cascade(self):
        p=np.array([[[.2,.7,.1]]*4]);q=adjust_segment(p,None,None,np.ones(1),{'origin_alpha':.3})
        self.assertTrue(np.allclose(q.sum(-1),1.));self.assertTrue((q[:,:,1]<p[:,:,1]).all())
        evidence=np.zeros((1,4,5));unchanged,selected=cascade_probability(p,evidence,uncertain=.5,partial=False)
        self.assertFalse(selected[0]);self.assertTrue(np.array_equal(unchanged,p))


if __name__=='__main__':unittest.main()
