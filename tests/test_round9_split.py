import hashlib
import io
import unittest
from unittest.mock import patch
import zipfile
from tools import round9_integration as module
from tools.round9_split import inv, read, SPLIT, sha


class SplitTests(unittest.TestCase):
    def test_manifest(self):
        s = read(SPLIT)
        self.assertEqual(s["inventory"], read("results/round9_inventory.json"))
        for f, h in s["fingerprints"].items():
            self.assertEqual(sha(f), h)
        g = s["assignments"]
        self.assertEqual([len(g[k]) for k in ("integration","test","reserve","excluded")], [10,100,459,25])
        self.assertEqual(len(set().union(*g.values())), 594)
        for roles in s["evidence"]["mini"].values():
            self.assertEqual(set(g["excluded"]), set(roles))
        order = g["integration"] + g["test"] + g["reserve"]
        self.assertEqual(order, sorted(order, key=lambda n: hashlib.sha256(("ego-r9-vegas-v1:"+n).encode()).digest()))

    def test_stream(self):
        content = b"synthetic fixture" * 200000
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("example.db", content)
            info = z.getinfo("example.db")
        raw = buf.getvalue()
        part = dict(part=inv.PARTS[0], size=len(raw)+76, directory_bytes=len(raw)-z.start_dir-22,
                    etag='"test"', modified="today")
        row = dict(header=0, method=8, path="example.db", crc32=f"{info.CRC:08x}",
                   packed=info.compress_size, size=len(content))

        def fetch(url, start, n, identity):
            self.assertEqual(identity[1], part["etag"])
            return raw[start:start+n], identity

        with patch.object(inv, "fetch", fetch):
            out = io.BytesIO()
            self.assertEqual(module.stream(part, row, out, chunk=512), hashlib.sha256(content).hexdigest())
            self.assertEqual(out.getvalue(), content)
            for fields in [dict(path="example.xx"), dict(crc32="ffffffff"), dict(size=12), dict(method=0)]:
                with self.assertRaises(ValueError):
                    module.stream(part, dict(row, **fields), io.BytesIO())

    def test_refuse_unpublished(self):
        with patch("sys.argv", ["tool", "--fetch", "unused"]), patch.object(module, "published", side_effect=ValueError), patch.object(inv, "scan") as scan:
            with self.assertRaises(ValueError):
                module.main()
            scan.assert_not_called()
