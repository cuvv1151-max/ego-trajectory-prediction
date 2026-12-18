import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from tools import round9_batch as b


class ResumeTests(unittest.TestCase):
    def test_restart(self):
        raw = os.urandom(b.BLOCK+1024)
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w", compression=8) as f:
            f.writestr("demo.db", raw)
            item = f.getinfo("demo.db")
        data = z.getvalue()
        part = dict(part="synthetic.zip", size=len(data)+76, etag='"fixture"', modified="today",
                    directory_bytes=len(data)-f.start_dir-22)
        row = dict(path="demo.db", header=0, method=8, packed=item.compress_size,
                   size=len(raw), crc32=f"{item.CRC:08x}")
        calls = []

        def get(url, start, size, identity):
            calls.append(start)
            if len(calls) == 4:
                raise ValueError("interrupted")
            return data[start:start+size], identity

        with tempfile.TemporaryDirectory() as tmp, patch.object(b.inv, "fetch", get):
            base = Path(tmp)
            (base/"cache").mkdir()
            with patch.object(b, "FOLDER", base), patch.object(b, "CACHE", base/"cache"):
                with self.assertRaisesRegex(ValueError, "interrupted"):
                    b.download(part, row)
                self.assertFalse((base/"demo.db").exists())
                b.download(part, row)
                self.assertEqual(calls[3], calls[4])
                self.assertEqual(len(calls), 5)
                self.assertEqual((base/"demo.db").read_bytes(), raw)
                self.assertEqual(json.loads((base/"demo.db.json").read_bytes())["sha256"],
                                 hashlib.sha256(raw).hexdigest())
                b.download(part, row)
                self.assertEqual(len(calls), 5)

    def test_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp)/"lock"
            with b.exclusive(key):
                with self.assertRaises(OSError):
                    with b.exclusive(key):
                        self.fail()
            with b.exclusive(key):
                pass

    def test_corrupt_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b.inv,"fetch", return_value=(b"ok", 1)) as get:
            root = Path(tmp)
            args = root, "test", 0, 2, 1
            b.checkpoint(*args)
            next(root.iterdir()).write_bytes(b"x"*34)
            self.assertEqual(b.checkpoint(*args)[0], b"ok")
            self.assertEqual(get.call_count, 2)
