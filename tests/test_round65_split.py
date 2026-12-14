import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import round65_split


class SplitTests(unittest.TestCase):
    def test_ranks_map_to_roles(self):
        reserve = [f"d{i:03d}" for i in range(290)]
        parts = round65_split.split(reserve)
        self.assertEqual({k: len(v) for k, v in parts.items()}, {"development": 100, "holdout": 50, "untouched": 140})
        self.assertEqual(parts["development"][0], "d000")
        self.assertEqual(parts["holdout"][0], "d100")
        self.assertEqual(parts["untouched"][-1], "d289")
        with self.assertRaises(ValueError):
            round65_split.split(reserve[:120])

    def test_written_once_and_refuses_changes(self):
        selection = dict(chosen=["c1"], reserve=[f"d{i}" for i in range(160)], inventory="x", freeze="y")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with patch.object(round65_split, "checked_selection", lambda: ({}, selection, {"parent": ["p"]})), \
                 patch.object(round65_split, "LOCAL", tmp), patch.object(round65_split, "PUBLIC", tmp/"public.json"), \
                 patch("builtins.print"):
                round65_split.main()
                round65_split.main()
                record = json.loads((tmp/"public.json").read_text())
                self.assertEqual(record["counts"], {"development": 100, "holdout": 50, "untouched": 10})
                selection["reserve"] = list(reversed(selection["reserve"]))
                with self.assertRaises(ValueError):
                    round65_split.main()

    def test_overlap_with_round_6b_is_refused(self):
        selection = dict(chosen=["d0"], reserve=[f"d{i}" for i in range(160)], inventory="x", freeze="y")
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(round65_split, "checked_selection", lambda: ({}, selection, {"parent": []})), \
                 patch.object(round65_split, "LOCAL", Path(tmp)), patch.object(round65_split, "PUBLIC", Path(tmp)/"p.json"):
                with self.assertRaises(ValueError):
                    round65_split.main()


if __name__ == "__main__":
    unittest.main()
