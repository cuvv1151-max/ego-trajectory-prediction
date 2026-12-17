import json
import unittest

from experiments.v2_freeze import FREEZE, REPO, ROUND8_LOCK, definition, differences, text_hash


class Freeze(unittest.TestCase):
    def test_definition_reads_the_code(self):
        g = definition()
        self.assertEqual((g["name"], g["mode"], g["samples"], g["steps"], g["reach"]), ("D_route HS", "switch", 16, 10, 2.))
        self.assertAlmostEqual(g["slow"], 2/3)

    def test_differences_name_each_changed_file(self):
        a = dict(code={"x.py": "1", "y.py": "2"}, definition=dict(k=1), round8_lock="h")
        b = dict(code={"x.py": "1", "y.py": "3", "z.py": "4"}, definition=dict(k=2), round8_lock="h")
        self.assertEqual(differences(a, b), ["code:y.py", "code:z.py", "definition"])

    @unittest.skipUnless(FREEZE.exists(), "G is not frozen yet")
    def test_frozen_code_and_records_are_unchanged(self):
        """G's sources may not change after the freeze: later work goes into new modules."""
        frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
        changed = [p for p, h in frozen["code"].items() if not (REPO/p).exists() or text_hash(REPO/p) != h]
        self.assertEqual(changed, [], "G's frozen sources changed")
        changed = [p for p, h in frozen["records"].items() if text_hash(REPO/p) != h]
        self.assertEqual(changed, [], "the records that chose G changed")
        self.assertEqual(frozen["round8_lock"], text_hash(ROUND8_LOCK))
        self.assertEqual(frozen["definition"], json.loads(json.dumps(definition())))


if __name__ == "__main__":
    unittest.main()
