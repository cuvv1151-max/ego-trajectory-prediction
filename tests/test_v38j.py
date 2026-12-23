import unittest
import numpy as np

from v3_reports.v38j_pack import pack_geometry
from v3_reports.v38j_pilot import unpack_geometry, FLAGS, compare


class PilotTests(unittest.TestCase):
    def test_holes_preserved(self):
        points = np.arange(10).reshape(5, 2)
        original = [points, (points+1, points+2), points+3]
        result = unpack_geometry(**pack_geometry(original))
        self.assertIsInstance(result[1], tuple)
        for a, b in zip(result, original, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_reject_lost_polygon(self):
        with self.assertRaises(ValueError):
            unpack_geometry(np.zeros((3,2)), np.array([3]), np.array([2]))

    def test_pairing_counts_opposite_flips(self):
        traces = np.zeros((2, 61, 6))
        moved = traces.copy()
        moved[0, 1, :2] = (3., 4.)
        a = {k:np.array([0,1]) for k in FLAGS}
        b = dict(a, overlap=np.array([1,0]))
        result = compare((traces, np.array([0,1]), a), (moved, np.array([-1,2]), b))
        self.assertEqual(result["max_position_m"], 5)
        self.assertEqual(result["changed_choices"], 2)
        self.assertEqual(result["changed_fallbacks"], 1)
        self.assertEqual(result["overlap_flips"], 2)
        self.assertEqual(result["off_map_flips"], 0)

    def test_drift_keeps_clip_ids_and_separates_reference(self):
        from v3_reports.v38j_drift import diagnose
        traces = np.zeros((3, 61, 6))
        gpu = traces.copy()
        gpu[0, 5, 0] = .002
        gpu[0, 9, 0] = .004
        indices = np.zeros((3, 12), int)
        data = {"ids": np.array([72, 81, 100]), "MAP3final_error": np.array([0., .02, 0.])}
        cpu = (traces, indices, {"final_error": np.zeros(3)})
        rows = list(diagnose(data, "MAP3", cpu, (gpu, indices)))
        self.assertEqual([r["clip"] for r in rows], [72, 81])
        self.assertEqual(rows[0]["first_over_mm_tick"], 5)
        self.assertEqual(rows[0]["peak_tick"], 9)
        self.assertIsNone(rows[1]["first_over_mm_tick"])
