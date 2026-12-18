import io
import unittest
from unittest.mock import patch
import zipfile

from tools import round9_inventory as mod


class InventoryTests(unittest.TestCase):
    def test_zip64_directory_only(self):
        buf = io.BytesIO()
        with patch.object(zipfile, "ZIP64_LIMIT", 1):
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("a.db", b"synthetic data")
        data = buf.getvalue()
        cd = data.index(b"PK\x01\x02")
        identity = (len(data), '"a"', "today")

        def read(url, start, length, ident=None):
            if start is None:
                self.assertEqual(length, 98)
                return data[-length:], identity
            self.assertEqual(start, cd)
            self.assertEqual(ident, identity)
            self.assertEqual(start + length, len(data)-98)
            return data[start:start+length], identity

        with patch.object(mod, "fetch", read):
            row = mod.inventory(mod.PARTS[0])["databases"][0]
            self.assertEqual(row["header"], 0)
            self.assertEqual(row["size"], len(b"synthetic data"))

    def test_reject_bad_response(self):
        for status, tag, rng in [(200, '"a"', "bytes 0-0/2"), (206, '"b"', "bytes 0-0/2"),
                                 (206, '"a"', "bytes 1-1/2")]:
            with patch.object(mod.urllib.request, "urlopen") as op:
                r = op.return_value.__enter__.return_value
                r.status = status
                r.geturl.return_value = mod.BASE
                r.headers = {"ETag": tag, "Content-Range": rng}
                with self.assertRaises(ValueError):
                    mod.fetch(mod.BASE, 0, 1, (2, '"a"', None))
                r.read.assert_not_called()

    def test_parent_and_exclusions(self):
        parts = [dict(part=p, databases=[
            dict(path=f"data/cache/train_vegas_{i}/2021.01.01_veh-{i*20+j}_{k}_9.db",
                 packed=1, size=2) for j in range(20) for k in range(2)])
            for i, p in enumerate(mod.PARTS, 1)]
        record = mod.preview(parts, {"mini": ["2021.01.01_veh-20_8_9.db"]})
        self.assertEqual(record["eligible"], 119)
        self.assertEqual(record["integration"]["databases"], 20)
        self.assertEqual(record["test"]["databases"], 200)
        with self.assertRaises(ValueError):
            mod.preview(parts[:-1], {})
        parts[0]["databases"].append(parts[0]["databases"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            mod.preview(parts, {})


if __name__ == "__main__":
    unittest.main()
