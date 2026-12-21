"""Tests for storage/archive_copy.py. Temporary folders only. Run: python -m unittest discover -s storage"""
import hashlib, io, json, tarfile, tempfile, unittest, zipfile
from contextlib import redirect_stdout
from pathlib import Path
from storage import archive_copy as A


def quiet(fn, *args, **kw):
    with redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


class Fixture:
    def __init__(self, td):
        root = Path(td)
        self.src, self.dst = root / 'src', root / 'dst'
        self.src.mkdir()
        (self.src / 'data').mkdir()
        (self.src / 'data' / 'inner.zip').write_bytes(b'not copied')
        (self.src / 'LICENSE').write_text('not an archive')
        with zipfile.ZipFile(self.src / 'b.zip', 'w') as z:
            z.writestr('x/one.db', b'1' * 1000)
            z.writestr('x/two.db', b'2' * 1000)
        with tarfile.open(self.src / 'a.tgz', 'w:gz') as t:
            for name in ('s/1.bin', 's/2.bin'):
                data = bytes(range(256)) * 40
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        self.sources = (('grp', self.src),)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class ArchiveCopyTests(unittest.TestCase):
    def test_plan_lists_top_level_archives_only(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            items = quiet(A.plan, f.sources, f.dst, 0)
            self.assertEqual([i['name'] for i in items], ['a.tgz', 'b.zip'])
            self.assertTrue(all(i['status'] == 'new' for i in items))
            self.assertFalse(f.dst.exists())                       # plan writes nothing

    def test_copy_verify_probe_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            quiet(A.copy, f.sources, f.dst, 0)
            for name in ('a.tgz', 'b.zip'):
                self.assertEqual(sha(f.dst / 'grp' / name), sha(f.src / name))
                self.assertFalse((f.dst / 'grp' / (name + '.part')).exists())
            copied, _, _ = A.state(f.dst)
            self.assertEqual({Path(k).name: v['sha256'] for k, v in copied.items()},
                             {n: sha(f.src / n) for n in ('a.tgz', 'b.zip')})
            self.assertTrue(quiet(A.verify, f.dst))
            quiet(A.probe, f.dst)
            rows = A.summary(f.dst)
            self.assertTrue(all(r['verified'] for r in rows))
            self.assertIn('zip, 2 entries', next(r['probe'] for r in rows if r['target'].endswith('b.zip')))
            self.assertIn('s/1.bin', next(r['probe'] for r in rows if r['target'].endswith('a.tgz')))
            before = (f.dst / 'manifest.jsonl').read_text()
            out = quiet(A.plan, f.sources, f.dst, 0)
            self.assertEqual({i['status'] for i in out}, {'verified'})
            quiet(A.copy, f.sources, f.dst, 0)                    # nothing left to copy
            after = (f.dst / 'manifest.jsonl').read_text()
            self.assertEqual(before.count('"copied"'), after.count('"copied"'))
            self.assertTrue((f.src / 'b.zip').exists() and (f.src / 'a.tgz').exists())   # sources untouched

    def test_refuses_to_overwrite_unrecorded_target(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            (f.dst / 'grp').mkdir(parents=True)
            (f.dst / 'grp' / 'b.zip').write_bytes(b'someone else')
            with self.assertRaises(A.Stop):
                quiet(A.copy, f.sources, f.dst, 0)
            self.assertEqual((f.dst / 'grp' / 'b.zip').read_bytes(), b'someone else')

    def test_leftover_part_is_replaced(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            (f.dst / 'grp').mkdir(parents=True)
            (f.dst / 'grp' / 'b.zip.part').write_bytes(b'x' * 99999)
            quiet(A.copy, f.sources, f.dst, 0)
            self.assertEqual(sha(f.dst / 'grp' / 'b.zip'), sha(f.src / 'b.zip'))
            self.assertFalse((f.dst / 'grp' / 'b.zip.part').exists())

    def test_stops_when_space_runs_short(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            with self.assertRaises(A.Stop):
                quiet(A.copy, f.sources, f.dst, 0, free=lambda p: 10)
            self.assertFalse(list((f.dst / 'grp').glob('*')) if (f.dst / 'grp').exists() else [])

    def test_verify_detects_corruption_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            quiet(A.copy, f.sources, f.dst, 0)
            target = f.dst / 'grp' / 'b.zip'
            data = bytearray(target.read_bytes())
            data[10] ^= 1
            target.write_bytes(bytes(data))
            self.assertFalse(quiet(A.verify, f.dst))
            _, verified, _ = A.state(f.dst)
            self.assertFalse(verified[str(target)]['ok'])
            (f.dst / 'grp' / 'a.tgz').rename(f.dst / 'grp' / 'a.moved')
            self.assertFalse(quiet(A.verify, f.dst))
            _, verified, _ = A.state(f.dst)
            self.assertEqual(verified[str(f.dst / 'grp' / 'a.tgz')]['detail'], 'missing')

    def test_changed_source_is_a_conflict_not_a_silent_skip(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            quiet(A.copy, f.sources, f.dst, 0)
            with zipfile.ZipFile(f.src / 'b.zip', 'a') as z:
                z.writestr('x/three.db', b'3')
            items = {i['name']: i for i in A.candidates(f.sources)}
            copied, verified, _ = A.state(f.dst)
            self.assertEqual(A.status(f.dst, items['b.zip'], copied, verified), 'conflict')
            with self.assertRaises(A.Stop):
                quiet(A.copy, f.sources, f.dst, 0)

    def test_probe_reports_unreadable_archive_without_crashing(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            (f.src / 'c.tgz').write_bytes(b'not a tar file at all' * 50)
            quiet(A.copy, f.sources, f.dst, 0)
            quiet(A.verify, f.dst)
            self.assertFalse(quiet(A.probe, f.dst))
            _, _, probed = A.state(f.dst)
            self.assertTrue(probed[str(f.dst / 'grp' / 'c.tgz')]['detail'].startswith('ERROR'))
            self.assertTrue(probed[str(f.dst / 'grp' / 'b.zip')]['detail'].startswith('zip'))

    def test_manifest_lines_are_json(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            quiet(A.copy, f.sources, f.dst, 0)
            lines = (f.dst / 'manifest.jsonl').read_text(encoding='utf8').splitlines()
            self.assertEqual([json.loads(x)['event'] for x in lines], ['copied', 'copied'])


if __name__ == '__main__':
    unittest.main()
