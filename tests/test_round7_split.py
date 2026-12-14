import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import round7_split
from experiments.singapore_freeze import encode, sha


def write_round65(tmp, untouched):
    local = dict(development=[f"v{i}" for i in range(100)], holdout=[f"h{i}" for i in range(50)], untouched=untouched)
    (tmp/"round65_split.json").write_text(encode(local))
    (tmp/"r65.json").write_text(json.dumps({"sha256": {k: sha(encode(v).encode()) for k, v in local.items()}}))
    return local


class Round7SplitTests(unittest.TestCase):
    def env(self, tmp):
        return [patch.object(round7_split, "LOCAL", tmp), patch.object(round7_split, "ROUND65", tmp/"r65.json"),
                patch.object(round7_split, "PUBLIC", tmp/"public.json"), patch("builtins.print")]

    def run_main(self, tmp):
        env = self.env(tmp)
        for e in env:
            e.start()
        try:
            round7_split.main()
        finally:
            for e in env:
                e.stop()

    def test_first_seventy_untouched_drives_are_the_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            untouched = [f"u{i:03d}" for i in range(140)]
            write_round65(tmp, untouched)
            self.run_main(tmp)
            self.run_main(tmp)
            parts = json.loads((tmp/"round7_split.json").read_text())
            self.assertEqual(parts["test"], untouched[:70])
            self.assertEqual(parts["remainder"], untouched[70:])
            self.assertEqual(json.loads((tmp/"public.json").read_text())["counts"], {"test": 70, "remainder": 70})

    def test_untouched_list_must_match_its_round65_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            local = write_round65(tmp, [f"u{i:03d}" for i in range(140)])
            local["untouched"] = list(reversed(local["untouched"]))
            (tmp/"round65_split.json").write_text(encode(local))
            with self.assertRaises(ValueError):
                self.run_main(tmp)

    def test_too_small_list_is_refused(self):
        with self.assertRaises(ValueError):
            round7_split.split([f"u{i}" for i in range(70)])


if __name__ == "__main__":
    unittest.main()
