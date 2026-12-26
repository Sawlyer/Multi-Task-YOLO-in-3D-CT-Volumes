import unittest

import numpy as np
import torch

from prjiav.coverage_v2 import AxialCoverageV2,combine_fraction,plane_evidence
from prjiav.coverage_v2_adjust import adjust_probabilities
from prjiav.coverage_v2_projection import ProjectionCoverage,orthogonal_context
from scripts.coverage_head_cache import axial_extents
from scripts.coverage_v2_cache import targets
from scripts.train_coverage_v2 import criterion


class CoverageV2Tests(unittest.TestCase):
    def test_initial_logits_and_gradients(self):
        torch.manual_seed(1)
        features=dict(visual=torch.randn(2,42,256),evidence=torch.rand(2,42,4,6),head=torch.randn(2,4,42),
                      base_logits=torch.randn(2,4,3),positions=torch.linspace(0,1,42).repeat(2,1),physical=torch.randn(2,4))
        truth=dict(cover=torch.tensor([[0,1,2,-1],[1,0,2,1]]),fraction=torch.tensor([[1,.5,0,-1],[.3,1,0,.7]]),
                   occupancy=torch.zeros(2,4,42))
        for endpoints in (True,False):
            model=AxialCoverageV2(endpoints=endpoints)
            pred,mass,occ=model(features)
            self.assertTrue(torch.equal(pred,features['base_logits']))
            self.assertEqual(occ.shape[-1],42 if endpoints else 40)
            loss=criterion(pred,mass,occ,truth,torch.ones(3),True,endpoints)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(model.readout[-1].weight.grad.abs().sum().item(),0.)

    def test_fraction_mixture_probabilities(self):
        logits=torch.zeros(2,4,3)
        fraction=torch.tensor([[0., .5, 1., .2]]).repeat(2,1)
        p=combine_fraction(logits,fraction,.5).exp()
        self.assertTrue(torch.allclose(p.sum(-1),torch.ones(2,4)))
        self.assertEqual(p[0,:3].argmax(-1).tolist(),[2,1,0])

    def test_plane_evidence_gathers_organ_specific_box(self):
        decoded=torch.zeros(1,8,4)
        decoded[0,:4,2]=torch.tensor([40.,80.,20.,10.])
        decoded[0,4,2]=.9
        output=plane_evidence((decoded,[]),100)
        self.assertEqual(output.shape,(1,4,6))
        self.assertTrue(torch.allclose(output[0,0,2:],torch.tensor([.4,.8,.2,.1])))

    def test_projection_and_probability_adjustment(self):
        volume=np.linspace(-1000,500,8*9*10,dtype=np.float32).reshape(8,9,10)
        maps=orthogonal_context(volume)
        self.assertEqual(maps.shape,(6,64,64))
        self.assertEqual(maps.dtype,np.uint8)
        model=ProjectionCoverage()
        logits=torch.randn(1,4,3)
        prediction,fraction,status=model(torch.from_numpy(maps)[None],torch.randn(1,4,42),torch.randn(1,4),logits)
        self.assertTrue(torch.equal(prediction,logits))
        p=np.array([[[.2,.7,.1]]*4]);evidence=np.zeros((1,42,4,6))
        corrected=adjust_probabilities(p,p,evidence,origin=np.array([1.]),edge_alpha=.5,origin_alpha=.5)
        self.assertTrue(np.allclose(corrected.sum(-1),1.))
        self.assertTrue(np.all(corrected[:,:,1]<p[:,:,1]))

    def test_fraction_and_occupancy_targets(self):
        mask=np.zeros((4,4,10),dtype=bool);mask[1:3,1:3,2:8]=True
        empty=np.zeros_like(mask);extents=[axial_extents(mask)]+[axial_extents(empty)]*3
        result=targets(extents,5,10,(4,4,5))
        self.assertEqual(result['cover'],[1,-1,-1,-1])
        self.assertEqual(result['source_axial_interior'],[True,False,False,False])
        self.assertAlmostEqual(result['fraction'][0],.5)
        self.assertEqual(result['occupancy'][0,0],1)
        self.assertEqual(result['occupancy'][0,-1],0)
        self.assertTrue(np.all(result['occupancy'][1:]==-1))


if __name__=='__main__':
    unittest.main()
