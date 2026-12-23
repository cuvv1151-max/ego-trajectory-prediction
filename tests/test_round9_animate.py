"""The animation must draw the contacts that the score counted. Needs shapely and pyproj; skipped without them."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import pyproj  # noqa: F401
    import shapely
    READY = True
except ImportError:
    READY = False

from round9 import animate


@unittest.skipUnless(READY, "needs shapely and pyproj")
class Animate(unittest.TestCase):
    def folder(self, path, touches):
        """One clip with a car parked 20 m ahead. R0 drives on at 5 m/s, R1 slows down and stops after 10 m."""
        times = np.r_[-2., -1.5, -1., -.5, np.arange(61)*.1]
        boxes = np.tile([0., 20., 0., 0., 4., 2.], (65, 1))
        drive = path/"drives"/animate.DRIVE
        drive.mkdir(parents=True)
        np.savez(drive/"replay.npz", T=np.array([animate.TOKEN]), times=times[None], offsets=np.arange(66), boxes=boxes)
        clock = np.arange(61)*.1
        ahead = {"R0": 5*clock, "R1": np.where(clock < 4, 5*clock - 5*clock**2/8, 10.)}
        speed = {"R0": np.full(61, 5.), "R1": np.maximum(5 - 5*clock/4, 0)}
        for system in ahead:
            run = path/"scores"/f"{system}_{animate.SEED}"
            run.mkdir(parents=True)
            trace = np.column_stack([ahead[system], np.zeros((61, 2)), speed[system], np.zeros((61, 2))])
            np.savez(run/f"000_{animate.DRIVE}.npz", T=np.array([animate.TOKEN]), trace=trace[None],
                     overlap=np.array([touches[system]]))
        return path/"drives", path/"scores"

    def test_contacts_and_frames(self):
        with tempfile.TemporaryDirectory() as path:
            times, cars, egos = animate.load(*self.folder(Path(path), {"R0": True, "R1": False}))
        first = {k: next((t for t, h in enumerate(e["hit"]) if h.any()), None) for k, e in egos.items()}
        self.assertEqual(first, {"R0": 29, "R1": None})  # the front is 3.9 m ahead of the axle: contact after 14.1 m
        pages = animate.draw(times, cars, egos, shapely.STRtree([shapely.box(-50, -4, 90, 4)]))
        start, frame = next(pages), next(p for t, p in enumerate(pages, 1) if t == 40)
        pages.close()
        red = lambda page: int((np.abs(np.asarray(page, int) - (192, 38, 28)).sum(2) < 12).sum())
        self.assertEqual(start.size, (900, 575))
        self.assertEqual(red(start), 0)
        self.assertGreater(red(frame), 100)

    def test_a_score_that_disagrees_is_refused(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(AssertionError, "disagree"):
                animate.load(*self.folder(Path(path), {"R0": True, "R1": True}))


if __name__ == "__main__":
    unittest.main()
