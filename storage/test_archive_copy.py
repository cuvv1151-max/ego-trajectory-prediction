"""Tests for storage/archive_copy.py. Temporary folders only. Run: python -m unittest discover -s storage"""
import hashlib, io, json, shutil, tarfile, tempfile, unittest, zipfile
from contextlib import redirect_stdout
from pathlib import Path
from storage import archive_copy as A


def quiet(fn, *args, **kw):
    with redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


class Fixture:
    def __init__(self, td):
        root = Path(td)
        self.src, self.dst, self.log = root / 'src', root / 'dst', root / 'local' / 'manifest.jsonl'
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

    def copy(self, **kw):
        return quiet(A.copy, self.sources, self.dst, self.log, 0, **kw)

    def verify(self):
        return quiet(A.verify, self.sources, self.dst, self.log)

    def statuses(self):
        return {i['name']: i['status'] for i in quiet(A.plan, self.sources, self.dst, self.log, 0)[0]}

    def verified(self):
        return A.state(self.log)[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class ArchiveCopyTests(unittest.TestCase):
    def test_plan_lists_top_level_archives_only_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            self.assertEqual(f.statuses(), {'a.tgz': 'new', 'b.zip': 'new'})
            self.assertFalse(f.dst.exists() or f.log.exists())

    def test_copy_verify_probe_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            f.copy()
            for name in ('a.tgz', 'b.zip'):
                self.assertEqual(sha(f.dst / 'grp' / name), sha(f.src / name))
                self.assertFalse((f.dst / 'grp' / (name + '.part')).exists())
            self.assertFalse((f.dst / 'manifest.jsonl').exists())          # the log stays local
            copied = A.state(f.log)[0]
            self.assertEqual({Path(k).name: v['sha256'] for k, v in copied.items()},
                             {n: sha(f.src / n) for n in ('a.tgz', 'b.zip')})
            self.assertTrue(f.verify())
            self.assertTrue(quiet(A.probe, f.dst, f.log))
            rows = A.summary(f.log, f.dst)
            self.assertTrue(all(r['verified'] and r['sha256_source'] == r['sha256_target'] for r in rows))
            self.assertIn('zip, 2 entries', next(r['probe'] for r in rows if r['target'].endswith('b.zip')))
            self.assertIn('s/1.bin', next(r['probe'] for r in rows if r['target'].endswith('a.tgz')))
            self.assertTrue((f.dst / 'manifest.csv').exists() and (f.log.parent / 'manifest.csv').exists())
            self.assertEqual(set(f.statuses().values()), {'verified'})
            before = f.log.read_text().count('"copied"')
            f.copy()                                                        # nothing left to copy
            self.assertEqual(f.log.read_text().count('"copied"'), before)
            self.assertTrue((f.src / 'b.zip').exists() and (f.src / 'a.tgz').exists())

    def test_verify_adopts_an_unrecorded_copy_by_hashing_both_sides(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            (f.dst / 'grp').mkdir(parents=True)
            for n in ('a.tgz', 'b.zip'):
                shutil.copyfile(f.src / n, f.dst / 'grp' / n)
            self.assertEqual(set(f.statuses().values()), {'unrecorded'})
            with self.assertRaises(A.Stop):                                 # copy never touches them
                f.copy()
            self.assertTrue(f.verify())
            self.assertEqual(set(f.statuses().values()), {'verified'})

    def test_refuses_to_overwrite_a_different_target(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            (f.dst / 'grp').mkdir(parents=True)
            (f.dst / 'grp' / 'b.zip').write_bytes(b'someone else')
            self.assertEqual(f.statuses()['b.zip'], 'conflict')
            with self.assertRaises(A.Stop):
                f.copy()
            self.assertEqual((f.dst / 'grp' / 'b.zip').read_bytes(), b'someone else')

    def test_leftover_part_is_replaced(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            (f.dst / 'grp').mkdir(parents=True)
            (f.dst / 'grp' / 'b.zip.part').write_bytes(b'x' * 99999)
            f.copy()
            self.assertEqual(sha(f.dst / 'grp' / 'b.zip'), sha(f.src / 'b.zip'))
            self.assertFalse((f.dst / 'grp' / 'b.zip.part').exists())

    def test_stops_when_space_runs_short(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            with self.assertRaises(A.Stop):
                f.copy(free=lambda p: 10)
            self.assertFalse((f.dst / 'grp').exists() and any((f.dst / 'grp').iterdir()))

    def test_verify_detects_corruption_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            f.copy()
            target = f.dst / 'grp' / 'b.zip'
            data = bytearray(target.read_bytes())
            data[10] ^= 1
            target.write_bytes(bytes(data))
            self.assertFalse(f.verify())
            self.assertEqual(f.verified()[str(target)]['detail'], 'content differs')
            (f.dst / 'grp' / 'a.tgz').rename(f.dst / 'grp' / 'a.moved')
            self.assertFalse(f.verify())
            self.assertEqual(f.verified()[str(f.dst / 'grp' / 'a.tgz')]['detail'], 'missing')

    def test_changed_source_is_a_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            f.copy()
            with zipfile.ZipFile(f.src / 'b.zip', 'a') as z:
                z.writestr('x/three.db', b'3')
            self.assertEqual(f.statuses()['b.zip'], 'conflict')
            with self.assertRaises(A.Stop):
                f.copy()

    def test_read_log_survives_zeroed_and_joined_records(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            recs = [json.dumps(dict(event='copied', target=f't{i}', sha256=str(i) * 64)) for i in range(5)]
            raw = bytearray(('\n'.join(recs) + '\n').encode())
            cut = len(recs[0]) + 1 + len(recs[1])
            raw[:cut] = b'\x00' * cut                                   # first two records zeroed
            start = raw.index(recs[3].encode())
            tail = start + 20
            end = start + len(recs[3]) + 1
            raw[tail:end] = b'\x00' * (end - tail)                      # record 3 loses its tail and newline
            p.write_bytes(bytes(raw))
            found, lost = A.read_log(p)
            self.assertEqual([e['target'] for e in found], ['t2', 't4'])
            self.assertGreater(lost, 0)

    def test_cross_checks_hashes_surviving_in_an_older_target_log(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            (f.dst / 'grp').mkdir(parents=True)
            for n in ('a.tgz', 'b.zip'):
                shutil.copyfile(f.src / n, f.dst / 'grp' / n)
            old = f.dst / 'manifest.jsonl'
            old.write_bytes(b'\x00' * 40 + (json.dumps(dict(event='copied', target=str(f.dst / 'grp' / 'b.zip'),
                                                            sha256='0' * 64)) + '\n').encode())
            self.assertFalse(f.verify())
            self.assertEqual(f.verified()[str(f.dst / 'grp' / 'b.zip')]['detail'], 'differs from an earlier record')
            self.assertTrue(f.verified()[str(f.dst / 'grp' / 'a.tgz')]['ok'])
            old.write_text(json.dumps(dict(event='copied', target=str(f.dst / 'grp' / 'b.zip'),
                                           sha256=sha(f.src / 'b.zip'))) + '\n')
            self.assertTrue(f.verify())
            self.assertEqual(old.read_bytes().count(b'\n'), 1)          # the older log is only read

    def test_probe_reports_unreadable_archive_without_crashing(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            (f.src / 'c.tgz').write_bytes(b'not a tar file at all' * 50)
            f.copy()
            f.verify()
            self.assertFalse(quiet(A.probe, f.dst, f.log))
            probed = A.state(f.log)[2]
            self.assertTrue(probed[str(f.dst / 'grp' / 'c.tgz')]['detail'].startswith('ERROR'))
            self.assertTrue(probed[str(f.dst / 'grp' / 'b.zip')]['detail'].startswith('zip'))

    def test_log_lines_are_json(self):
        with tempfile.TemporaryDirectory() as td:
            f = Fixture(td)
            f.copy()
            lines = f.log.read_text(encoding='utf8').splitlines()
            self.assertEqual([json.loads(x)['event'] for x in lines], ['copied', 'copied'])


if __name__ == '__main__':
    unittest.main()
