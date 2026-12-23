"""Round 9's records keep their registered order, and the code and texts of its lock stay as they were tested."""
import json
import unittest

from round9 import verify


class Verify(unittest.TestCase):
    def test_audit(self):
        ok, lines = verify.audit()
        self.assertTrue(ok, "\n".join(lines))
        self.assertIn("  drift        none", lines)

    def test_every_locked_text_is_compared(self):
        lock = json.loads((verify.locks.REPO/verify.ROUND[1]).read_text(encoding="utf-8"))
        self.assertEqual(len(verify.fingerprints(lock)), len(lock["code"]) + len(lock["records"]))


if __name__ == "__main__":
    unittest.main()
