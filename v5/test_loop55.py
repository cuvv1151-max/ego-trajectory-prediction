import unittest
import numpy as np
from v5.retrieve55 import coarse, allocate, rank5, corr
from v5.report55 import choose, analyze


class Retrieval55Tests(unittest.TestCase):
    def test_scale_and_yaw(self):
        x = np.zeros((3,20,120))
        x[0,4,12] = x[1,5,21] = 1
        y = coarse(x)
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(y[2].sum(),0)
        ids = np.array([1,2])
        result = rank5(corr(np.fft.rfft(y),0,ids),ids,0)
        self.assertEqual(result[0]['shift'],9)
        self.assertAlmostEqual(result[0]['score'],1.)

    def test_budget(self):
        rows = [dict(query=i,match=0,score=.7,shift=9) for i in (4,2,3)]
        self.assertEqual([r['query'] for r in allocate(rows,2)],[2,3])

    def test_one_per_query(self):
        group = [dict(rank=1,accepted=False,overlap=.99),
                 dict(rank=2,accepted=True,overlap=.62),
                 dict(rank=3,accepted=True,overlap=.62)]
        self.assertEqual(choose(group)['rank'],2)
        self.assertFalse(choose([dict(rank=1)])['accepted'])

    def test_wrong_match_and_duplicate(self):
        rows = [dict(time=i,location='x',log=l) for i,l in enumerate('aab')]
        world = np.tile(np.eye(4),(3,1,1))
        world[0,0,3] = 12
        recs = [dict(query=2,match=i,rank=i+1,shift=0,score=.8-i*.1,
                     overlap=.9-i*.1,accepted=True,matrix=np.eye(4).tolist()) for i in range(2)]
        info,_ = analyze(recs,rows,world,5)
        self.assertEqual((info['hits'],info['false_pairs'],info['fp'],info['missed']),(1,1,1,1))
        recs[1]['match'] = 0
        with self.assertRaises(ValueError):
            analyze(recs,rows,world,5)
