import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments import verify_locks as v


def commit(root, message):
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com",
                    "commit", "-q", "-m", message], check=True, capture_output=True)


def remove(path):
    """Git marks its objects read-only, which stops rmtree on Windows."""
    def retry(func, name, _):
        os.chmod(name, stat.S_IWRITE)
        func(name)
    shutil.rmtree(path, onexc=retry)


def write(root, path, text):
    (root/path).parent.mkdir(parents=True, exist_ok=True)
    (root/path).write_bytes(text.encode())


class TextHash(unittest.TestCase):
    def test_line_endings_do_not_matter(self):
        self.assertEqual(v.text_hash(b"a\r\nb\r\n"), v.text_hash(b"a\nb\n"))
        self.assertNotEqual(v.text_hash(b"a\nb\n"), v.text_hash(b"a\nc\n"))

    def test_round6a_protocol_key_is_a_fingerprint(self):
        self.assertEqual(v.fingerprints(dict(protocol="x", code={"a.py": "y"})),
                         {"a.py": "y", "docs/round6_protocol.md": "x"})


class CommittedLocks(unittest.TestCase):
    def test_locked_code_is_unchanged(self):
        """The code closure of every confirmed round must stay as it was tested."""
        for name, lock, _ in v.ROUNDS:
            code = json.loads((v.REPO/lock).read_text(encoding="utf-8"))["code"]
            changed = [p for p, h in code.items()
                       if not (v.REPO/p).is_file() or v.text_hash((v.REPO/p).read_bytes()) != h]
            self.assertEqual(changed, [], f"round {name}")

    def test_audit_runs_without_data(self):
        ok, lines = v.audit()
        self.assertTrue(ok, "\n".join(lines))


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class SyntheticHistory(unittest.TestCase):
    ROUND = (("t", "results/lock.json", ("docs/plan.md", "results/lock.json", "results/decision.csv")),)

    def build(self, lock_before_decision=True, edit_code_before_lock=False):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(remove, root)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        write(root, "docs/plan.md", "plan\n")
        write(root, "src/code.py", "x = 1\n")
        commit(root, "plan")
        lock = dict(code={"src/code.py": v.text_hash(b"x = 1\n")}, texts={"docs/plan.md": v.text_hash(b"plan\n")})
        steps = [("lock", "results/lock.json", json.dumps(lock)), ("decision", "results/decision.csv", "ok\n")]
        if not lock_before_decision:
            steps.reverse()
        for message, path, text in steps:
            if message == "lock" and edit_code_before_lock:
                write(root, "src/code.py", "x = 2\n")
            write(root, path, text)
            commit(root, message)
        return root

    def test_registered_order_passes(self):
        ok, lines = v.audit(self.build(), self.ROUND)
        self.assertTrue(ok, "\n".join(lines))

    def test_decision_before_lock_fails(self):
        ok, lines = v.audit(self.build(lock_before_decision=False), self.ROUND)
        self.assertFalse(ok)
        self.assertTrue(any("decision.csv was not committed after" in line for line in lines))

    def test_code_changed_before_lock_commit_fails(self):
        ok, lines = v.audit(self.build(edit_code_before_lock=True), self.ROUND)
        self.assertFalse(ok)
        self.assertTrue(any("src/code.py differs" in line for line in lines))

    def test_later_edit_is_drift_not_failure(self):
        root = self.build()
        write(root, "docs/plan.md", "plan, status updated\n")
        commit(root, "status")
        ok, lines = v.audit(root, self.ROUND)
        self.assertTrue(ok)
        self.assertIn("  drift        1 changed since the lock: docs/plan.md", lines)


if __name__ == "__main__":
    unittest.main()
