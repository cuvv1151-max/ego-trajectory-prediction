import unittest
import numpy as np
from experiments.history58 import accept, subset
from experiments.history58_fit import platt
from experiments.history58_report import reliability, matched_reference


class CalibrationTests(unittest.TestCase):
    def test_calibration_preserves_order(self):
        logits = np.linspace(-4,4,12)
        labels = np.array([0,0,1,0,0,0,1,1,0,1,1,1])
        b, a = platt(logits, labels)
        self.assertTrue(np.isfinite(b))
        self.assertTrue(np.all(np.diff(b+a*logits)>0))

    def test_rejections_and_guard(self):
        x = np.zeros((4,14))
        x[:2,2] = 2
        x[1,11] = 1
        active = np.array([True,True,True,False])
        args = active, np.array([False,True,False,True]), x, np.full(4,.25), [0,0]
        np.testing.assert_array_equal(accept("dynamic",*args),[0,1,1,0])
        np.testing.assert_array_equal(accept("confirm",*args),[0,1,0,0])
        np.testing.assert_array_equal(accept("fixed",*args),active)

    def test_slice_offsets(self):
        counts = np.arange(195)%3
        offsets = np.r_[0,counts.cumsum()]
        d = dict(boxes=np.arange(offsets[-1]), offsets=offsets, poses=np.arange(3), times=np.arange(3))
        view = subset(d, np.array([True,False,True]))
        np.testing.assert_array_equal(view["boxes"], np.r_[d["boxes"][:offsets[65]],d["boxes"][offsets[130]:]])
        np.testing.assert_array_equal(np.diff(view["offsets"]), np.r_[counts[:65],counts[130:]])

    def test_reliability_ties(self):
        brier, _, ece, auc = reliability(np.array([.5,.5]),np.array([False,True]))
        np.testing.assert_allclose([brier,ece,auc],[.25,0,.5])

    def test_matching_uses_holds(self):
        g = {k:np.array([False,False,True]) for k in ("start","near","rolling")}
        g["hold"] = ~g["start"]
        runs = {(k,"reaches_2m"):[np.array(v)] for k,v in
                dict(confirm=[0,0,0], weighted=[1,1,1], hard=[1,0,1]).items()}
        result = matched_reference(runs,g)
        np.testing.assert_allclose(result[0][1:],[.5,.5,.5,0])
        np.testing.assert_allclose(result[1][1:],[.5,.5,1,.5])
