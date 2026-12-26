import unittest

from prjiav.research_policy import reconstruct, uncertain


class ResearchPolicyTests(unittest.TestCase):
    def test_track_rejects_spatially_inconsistent_outlier(self):
        detections = [(0, .6, [.1, .1, .3, .3]), (1, .6, [.1, .1, .3, .3]),
                      (2, .95, [.8, .8, .9, .9]), (3, .6, [.1, .1, .3, .3])]
        baseline = reconstruct(detections, 4, .5, 1, 'baseline')
        track = reconstruct(detections, 4, .5, 1, 'track')
        self.assertEqual(baseline['box'][3], .9)
        self.assertEqual(track['box'], [.1, .1, 0., .3, .3, 1.])
        self.assertEqual(track['planes'], 3)

    def test_confidence_cascade_matches_presence(self):
        config = dict(count=4, threshold=.5, gap=1, mode='baseline')
        confident = dict(coverage_logits=[[5., 0., 0.]] * 4, hu_logits=[5., 0., 0., 0., 0.],
                         detections=[[(1, .9, [.1, .1, .3, .3])]] * 4)
        self.assertFalse(uncertain(confident, config, .8, .2, .4))
        confident['detections'] = confident['detections'][:3] + [[]]
        self.assertTrue(uncertain(confident, config, .8, .2, .4))


if __name__ == '__main__':
    unittest.main()
