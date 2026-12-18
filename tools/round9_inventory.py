"""Round 9: inventory ZIP64 directories without requesting database payloads."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://motional-nuplan.s3.amazonaws.com/public/nuplan-v1.1/"
PARTS = tuple(f"nuplan-v1.1_train_vegas_{i}.zip" for i in range(1, 7))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, start, length, identity=None):
    spec = f"{start}-{start+length-1}" if start is not None else f"-{length}"
    headers = {"Range": "bytes=" + spec, "Accept-Encoding": "identity"}
    if identity:
        headers["If-Match"] = identity[1]
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as r:
        require(r.status == 206 and r.geturl() == url, "Expected direct HTTP 206")
        m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
        require(m, "Missing range")
        lo, hi, size = map(int, m.groups())
        require(lo == (size-length if start is None else start) and hi == lo+length-1
                and hi < size, "Wrong range")
        tag = r.headers.get("ETag")
        current = (size, tag, r.headers.get("Last-Modified"))
        require(tag and not tag.startswith("W/") and (not identity or identity == current),
                "Missing ETag or changed object")
        data = r.read(length+1)
        require(len(data) == length, "Wrong response size")
        return data, current


def inventory(part):
    url = BASE + part
    tail, ident = fetch(url, None, 98)
    total, tag, modified = ident
    require(tail[:4] == b"PK\x06\x06" and tail[56:60] == b"PK\x06\x07"
            and tail[76:80] == b"PK\x05\x06" and tail[-2:] == bytes(2), "Unexpected ZIP64 footer")
    disk, first, here, count, length, offset = struct.unpack_from("<IIQQQQ", tail, 16)
    require(disk == first == 0 and here == count and 0 < length <= 8_000_000
            and offset + length + 98 == total, "Invalid directory bounds")
    directory, _ = fetch(url, offset, length, ident)
    # zipfile adjusts offsets for the absent prefix. Never open any member here.
    with zipfile.ZipFile(io.BytesIO(directory + tail)) as z:
        entries = z.infolist()
        require(len(entries) == count, "Entry count mismatch")
        rows = []
        for item in entries:
            if not item.filename.endswith(".db"):
                continue
            path = PurePosixPath(item.filename)
            pos = item.header_offset + offset
            require(not path.is_absolute() and ".." not in path.parts and
                    0 <= pos < offset and pos + item.compress_size < offset, "Invalid member")
            rows.append(dict(path=item.filename, header=pos, packed=item.compress_size,
                             size=item.file_size, crc32=f"{item.CRC:08x}", method=item.compress_type))
    require(rows, "Empty database directory")
    return dict(part=part, size=total, etag=tag, modified=modified, directory_sha256=digest(directory),
                footer_sha256=digest(tail), directory_bytes=length, entries=count, databases=rows)


def scan():
    with ThreadPoolExecutor(3) as pool:
        parts = list(pool.map(inventory, PARTS))
    out = ROOT / "artifacts/v2/round9_directory.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(parts, sort_keys=True, indent=2) + "\n"
    if out.exists():
        require(out.read_text(encoding="utf8") == payload, "Inventory drift")
    else:
        with out.open("x", encoding="utf8", newline="\n") as f:
            f.write(payload)
    for p in parts:
        print(p["part"], len(p["databases"]), p["databases"][0]["path"])


def parent(name):
    return re.sub(r"_\d+_\d+$", "", PurePosixPath(name).stem)


def preview(parts, prior):
    """Name-only audit and capacity estimate. Never authorize extraction."""
    require([p["part"] for p in parts] == list(PARTS), "Missing or unordered parts")
    files = {}
    objects = []
    for i, part in enumerate(parts, 1):
        objects.append({k: v for k, v in part.items() if k != "databases"})
        for row in part["databases"]:
            path = row["path"]
            require(re.fullmatch(rf"data/cache/train_vegas_{i}/[0-9.]+_veh-\d+_\d+_\d+\.db", path),
                    "Ambiguous member")
            name = PurePosixPath(path).name
            require(name not in files, "Duplicate basename")
            files[name] = row
    parents = set(map(parent, files))
    excluded = set()
    checks = {}
    for label, names in prior.items():
        require(names, "Missing prior inventory")
        hits = parents.intersection(map(parent, names))
        excluded.update(hits)
        checks[label] = dict(databases=len(names), matches=len(set(files).intersection(names)),
                             parent_matches=len(hits), names_sha256=name_hash(names))
    order = sorted(parents - excluded, key=lambda n: (digest(("ego-r9-vegas-v1:" + n).encode()), n))
    require(len(order) >= 110, "Insufficient eligible parents")

    def space(group):
        chosen = [v for n, v in files.items() if parent(n) in group]
        return dict(parents=len(group), databases=len(chosen), packed=sum(v["packed"] for v in chosen),
                    unpacked=sum(v["size"] for v in chosen), largest=max(v["size"] for v in chosen))

    return dict(status="metadata preview only", test_access=False, objects=objects,
                names_sha256=name_hash(files), databases=len(files), parents=len(parents),
                overlaps=checks, excluded=sorted(excluded), eligible=len(order), reserve=len(order)-110,
                integration=space(set(order[:10])), test=space(set(order[10:110])))


def name_hash(names):
    return digest("".join(n+"\n" for n in sorted(names)).encode())


def audit(base):
    prior = {"mini": [p.name for p in (base/"data/cache/mini").glob("*.db")]}
    require(len(prior["mini"]) == 64, "Expected all 64 Mini names")
    for city in ("boston", "pittsburgh", "singapore"):
        with zipfile.ZipFile(base/f"nuplan-v1.1_train_{city}.zip") as z:
            prior[city] = [PurePosixPath(n).name for n in z.namelist() if n.endswith(".db")]
    parts = json.loads((ROOT/"artifacts/v2/round9_directory.json").read_text(encoding="utf8"))
    record = preview(parts, prior)
    target = ROOT/"results/round9_inventory.json"
    if target.exists():
        require(json.loads(target.read_bytes()) == record, "Audit drift")
    else:
        with target.open("x", encoding="utf8", newline="\n") as f:
            json.dump(record, f, indent=2, sort_keys=True)
            f.write("\n")
    print(record["integration"], record["test"])


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--audit", type=Path, help="Prior nuPlan root (uses cached directories)")
    args = cli.parse_args()
    if args.audit:
        audit(args.audit)
    else:
        scan()
