import unittest

import torch

from src.models.history5 import ENVELOPES, History5, envelope


class EnvelopeTests(unittest.TestCase):
    def test_speed_blend(self):
        prior = torch.zeros(4, 6, 2)
        prior[:, 0, 1] = torch.tensor([0., .25, .5, -2.])
        t = torch.arange(1, 7).float()/6
        expected = torch.stack([t, (t+t.square())/2, t.square(), t.square()])
        torch.testing.assert_close(envelope(prior, "adaptive").squeeze(-1), expected)
        with self.assertRaises(ValueError):
            envelope(prior, "unknown")

    def test_residual_only(self):
        prior = torch.ones(3, 6, 2)
        seq, ctx = torch.zeros(3, 4, 5), torch.zeros(3, 28)
        for kind in ENVELOPES:
            model = History5("transformer", kind)
            with torch.no_grad():
                model.trajectory.bias.fill_(1.)
                p, _ = model(seq, prior, ctx)
            torch.testing.assert_close(p, prior + envelope(prior, kind))
            torch.testing.assert_close(p[:, -1], prior[:, -1] + 1)

    def test_default_is_original_curve(self):
        t = torch.arange(1, 7).float()/6
        kind = History5("transformer").scale_kind
        self.assertEqual(kind, "quadratic")
        torch.testing.assert_close(envelope(torch.zeros(2, 6, 2), kind).flatten(), t.square())
        torch.testing.assert_close(envelope(torch.zeros(2, 6, 2), "flat").flatten(), torch.ones(6))
