"""Integration only. Default is a local capacity check. --fetch requires a public split."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import struct
import zlib
from tools import round9_inventory as inv
from tools.round9_split import SPLIT, published, rank, read, require, sha


def stream(part, row, output, chunk=8 << 20):
    url = inv.BASE + part["part"]
    identity = (part["size"], part["etag"], part["modified"])

    def get(offset, size):
        return inv.fetch(url, offset, size, identity)[0]

    start = row["header"]
    sig, _, flags, method, _, _, crc, packed, size, n, extra = struct.unpack(
        "<4s5H3I2H", get(start, 30))
    require(sig == b"PK\x03\x04" and not flags & 1 and method == row["method"] == 8, "Header mismatch")
    require(n == len(row["path"].encode()) and get(start+30, n) == row["path"].encode(), "Name mismatch")
    if not flags & 8:
        require(crc == int(row["crc32"], 16) and packed in (row["packed"], 0xffffffff)
                and size in (row["size"], 0xffffffff), "Local size or CRC mismatch")
    offset = start + 30 + n + extra
    require(offset + row["packed"] <= part["size"]-98-part["directory_bytes"], "Out of bounds")
    dec = zlib.decompressobj(-15)
    h = hashlib.sha256()
    count = checksum = 0
    for i in range(0, row["packed"], chunk):
        data = get(offset+i, min(chunk, row["packed"]-i))
        while data:
            b = dec.decompress(data, 1 << 20)
            require(not dec.unused_data, "Extra compressed bytes")
            data = dec.unconsumed_tail
            count += len(b)
            require(count <= row["size"], "Oversize output")
            checksum = zlib.crc32(b, checksum)
            h.update(b)
            output.write(b)
    require(dec.eof and count == row["size"] and f"{checksum:08x}" == row["crc32"], "CRC or length mismatch")
    return h.hexdigest()


def integration(parts, split):
    groups = rank(parts, split["inventory"])
    require(groups == split["assignments"], "Assignment drift")
    rows = [(p, r) for p in parts for r in p["databases"] if inv.parent(r["path"]) in groups["integration"]]
    expected = split["inventory"]["integration"]
    require(len(rows) == expected["databases"] and sum(r["size"] for _, r in rows) == expected["unpacked"]
            and sum(r["packed"] for _, r in rows) == expected["packed"], "Capacity drift")
    return rows


def save(folder, part, row):
    path = folder/PurePosixPath(row["path"]).name
    report = path.with_suffix(".db.json")
    info = dict(archive=part["part"], parent=inv.parent(row["path"]), split=sha(SPLIT), **row)
    old = json.loads(report.read_bytes()) if report.exists() else None
    if path.exists():
        with path.open("rb") as src:
            require(old == dict(info, sha256=hashlib.file_digest(src, "sha256").hexdigest()), "Local drift")
        return
    require(shutil.disk_usage(folder).free > row["size"] + 4_000_000_000, "Insufficient free space")
    temp = path.with_suffix(".db.partial")
    with temp.open("xb") as out:
        try:
            info["sha256"] = stream(part, row, out)
        except BaseException:
            out.close()
            temp.unlink()
            raise
    if old is None:
        with report.open("x", encoding="utf8") as f:
            json.dump(info, f, sort_keys=True, indent=2)
    else:
        require(old == info, "Repeated download differs")
    temp.rename(path)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--fetch", type=Path, help="Dedicated integration output directory")
    args = cli.parse_args()
    split = read(SPLIT)
    for p, fingerprint in split["fingerprints"].items():
        require(sha(p) == fingerprint, "Drift: "+p)
    if args.fetch:
        published([SPLIT, *split["fingerprints"], "tools/round9_integration.py"])
        inv.scan()
    rows = integration(read("artifacts/v2/round9_directory.json"), split)
    print(split["inventory"]["integration"])
    if args.fetch:
        args.fetch.mkdir(parents=True, exist_ok=True)
        for i, (part, row) in enumerate(rows, 1):
            save(args.fetch, part, row)
            print(i, len(rows), row["path"], flush=True)


if __name__ == "__main__":
    main()
