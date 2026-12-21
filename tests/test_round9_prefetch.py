import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tools import round9_batch as b
from transport import round9_prefetch as pf


def archive(names, size=b.BLOCK*2 + 4096):
    """A synthetic ZIP part holding one deflated database per name, and its directory rows."""
    raws = {n: os.urandom(size) for n in names}
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", compression=8) as f:
        for n, raw in raws.items():
            f.writestr(n, raw)
        infos = {n: f.getinfo(n) for n in names}
    data = z.getvalue()
    part = dict(part="synthetic.zip", size=len(data)+76, etag='"fixture"', modified="today",
                directory_bytes=len(data)-f.start_dir-22)
    rows = [dict(path=n, header=infos[n].header_offset, method=8, packed=infos[n].compress_size,
                 size=len(raws[n]), crc32=f"{infos[n].CRC:08x}") for n in names]
    return data, part, rows, raws


class CacheTests(unittest.TestCase):
    def test_frozen_download_reads_only_prefetched_ranges(self):
        data, part, rows, raws = archive(["a_1_2.db", "b_3_4.db"])
        calls = []

        def get(url, start, size, identity):
            calls.append((start, size))
            return data[start:start+size], identity

        def offline(*args):
            raise AssertionError("network used")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with patch.object(b.inv, "fetch", get):
                fetched = [pf.prefetch(part, row, lambda: False, base/"chunks") for row in rows]
            self.assertEqual(fetched, [30 + len(r["path"]) + r["packed"] for r in rows])
            self.assertFalse(list((base/"chunks").rglob("*.prefetch")))
            with patch.object(b.inv, "fetch", offline), patch.object(b, "FOLDER", base), \
                    patch.object(b, "CACHE", base/"chunks"):
                for row in rows:
                    b.download(part, row)
                    self.assertEqual((base/row["path"]).read_bytes(), raws[row["path"]])
            # Each database's chunks are gone after the frozen download, as before.
            self.assertFalse([p for p in (base/"chunks").rglob("*") if p.is_file()])
            with patch.object(b.inv, "fetch", get):
                before = len(calls)
                pf.prefetch(part, rows[0], lambda: False, base/"chunks")
                again = len(calls) - before
                self.assertEqual(pf.prefetch(part, rows[0], lambda: False, base/"chunks"), 0)
        self.assertEqual(again, 2 + 3)  # header, name and three 1 MiB-or-less blocks; then all cached

    def test_stops_when_the_ingest_reaches_the_drive(self):
        data, part, rows, _ = archive(["a_1_2.db"])
        seen = []

        def get(url, start, size, identity):
            seen.append(start)
            return data[start:start+size], identity
        with tempfile.TemporaryDirectory() as tmp, patch.object(b.inv, "fetch", get):
            flags = iter([False, True])
            pf.prefetch(part, rows[0], lambda: next(flags, True), Path(tmp))
        self.assertEqual(len(seen), 2)  # the header and the name, then stop

    def test_a_held_file_is_left_to_the_ingest(self):
        data, part, rows, _ = archive(["a_1_2.db"])
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(b.inv, "fetch", lambda u, s, n, i: (data[s:s+n], i)), \
                patch.object(pf.os, "replace", side_effect=PermissionError):
            got, n = pf.fetched(Path(tmp), "u", 0, 30, ("x",))
            self.assertEqual((got, n), (data[:30], 30))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_a_wrong_identity_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(b.inv, "fetch", lambda u, s, n, i: (b"x"*n, ("other",))), \
                self.assertRaises(ValueError):
            pf.fetched(Path(tmp), "u", 0, 4, ("x",))


class ScheduleTests(unittest.TestCase):
    def test_skips_finished_and_current_drives_and_respects_the_budget(self):
        data, part, rows, _ = archive([f"d{i}_1_2.db" for i in range(4)], size=1000)
        drives = [(f"d{i}", [(part, rows[i])]) for i in range(4)]
        fetched = []

        def get(url, start, size, identity):
            return data[start:start+size], identity

        def job(part, row, stop, cache):
            fetched.append(row["path"])
            return row["packed"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(b.inv, "fetch", get), \
                patch.object(pf, "prefetch", job):
            out = Path(tmp)
            (out/"d0").mkdir()  # finished; d1 is the ingest's current drive
            budget = rows[2]["packed"] + rows[3]["packed"]
            pf.run(workers=2, ahead=budget, floor=0, drives=drives, out=out, poll=.01, report=1e9)
            self.assertEqual(fetched, ["d2_1_2.db", "d3_1_2.db"])
            self.assertEqual(pf.current(drives, out), 1)
            fetched.clear()
            pf.run(workers=2, ahead=rows[2]["packed"], floor=0, drives=drives[:3], out=out, poll=.01, report=1e9)
            self.assertEqual(fetched, ["d2_1_2.db"])

    def test_plan_keeps_registered_order_and_sorted_databases(self):
        part = dict(part="p.zip")
        rows = [dict(path="x/b_1_2_9_9.db"), dict(path="x/b_1_2_1_1.db"), dict(path="x/a_5_5.db")]
        split = dict(assignments=dict(test=["b_1_2", "a"]), inventory=dict(test=dict(databases=3)))
        out = pf.plan([dict(part, databases=rows)], split)
        self.assertEqual([d for d, _ in out], ["b_1_2", "a"])
        self.assertEqual([r["path"] for _, r in out[0][1]], ["x/b_1_2_1_1.db", "x/b_1_2_9_9.db"])
        with self.assertRaises(ValueError):
            pf.plan([dict(part, databases=rows[:2])], split)


if __name__ == "__main__":
    unittest.main()
