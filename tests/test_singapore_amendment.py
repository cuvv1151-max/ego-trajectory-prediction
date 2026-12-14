import hashlib
import json
import unittest
from pathlib import Path

import yaml

from experiments.round6_report import RULES

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return (ROOT/name).read_text(encoding="utf-8")


class SingaporeAmendmentTests(unittest.TestCase):
    def setUp(self):
        self.amendment = json.loads(load("results/singapore_amendment.json"))

    def test_amendment_pins_the_unchanged_freeze(self):
        frozen = (ROOT/"results"/"singapore_freeze.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(self.amendment["freeze_sha256"], hashlib.sha256(frozen).hexdigest())
        config = yaml.safe_load(load("configs/singapore.yaml"))
        self.assertEqual(config["protocol"], self.amendment["amends"])
        self.assertEqual(json.loads(frozen)["protocol"], config)
        self.assertEqual(self.amendment["contrast"], config["primary_contrast"])

    def test_rules_match_round_6a(self):
        rules = [(r["name"], r["subset"], r["metric"], r["statistic"], r["test"], r["threshold"])
                 for r in self.amendment["rules"]]
        self.assertEqual(rules, list(RULES))
        self.assertEqual(self.amendment["minimum_drives"], 2)
        self.assertEqual(set(self.amendment["verdicts"]),
                         {"inconclusive", "confirmed", "not confirmed", "rejected"})

    def test_protocol_text_shows_the_replaced_rule(self):
        doc = " ".join(load("docs/singapore.md").split())
        self.assertIn("## Amendment 1: decision rule", load("docs/singapore.md"))
        self.assertIn(self.amendment["replaces"], doc)
        self.assertIn("Upper interval bound ≤ +1.5 percentage points", doc)


if __name__ == "__main__":
    unittest.main()
