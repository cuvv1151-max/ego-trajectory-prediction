"""Package only the locked A3 training and validation inputs for V3.9d."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from v3.prepare import CODE, DATA, MANIFEST, ROOT, OUT, verify

EXTRA = ("v39/__init__.py", "v39/attention.py", "v39/geometry.py",
         "v39/package.py", "v39/train.py", "v39/run.sh")
LOCK = "results/v39d_inputs.json"
DEST = OUT/"v39d"


def source(name):
    return (ROOT/name).read_bytes().replace(b"\r\n", b"\n")


def manifest():
    previous = verify()
    hashes = dict(previous["sha256"])
    for path in (MANIFEST, *EXTRA):
        hashes[path] = hashlib.sha256(source(path)).hexdigest()
    if set(hashes) != set(DATA + CODE + [MANIFEST, *EXTRA]):
        raise ValueError("Unexpected inputs")
    return (json.dumps(dict(recipe="A3", seeds=[17,37,73], totals=previous["totals"],
                            sha256=hashes), sort_keys=True, indent=2)+"\n").encode()


def verify_bundle():
    expected = source(LOCK)
    if expected != manifest():
        raise ValueError("V3.9d input drift")
    return hashlib.sha256(expected).hexdigest()


def build():
    lock = manifest()
    key = hashlib.sha256(lock).hexdigest()
    entries = json.loads(lock)["sha256"]
    DEST.mkdir(exist_ok=True, parents=True)
    target = DEST/f"v39d_{key[:12]}.zip"
    with TemporaryDirectory(dir=DEST) as tmp:
        path = target if target.exists() else Path(tmp)/"bundle.zip"
        if not path.exists():
            with ZipFile(path,"x",ZIP_DEFLATED,compresslevel=1) as z:
                for name in sorted(entries):
                    z.writestr(name,(ROOT/name).read_bytes() if name in DATA else source(name))
                z.writestr(LOCK,lock)
        with ZipFile(path) as z:
            if sorted(z.namelist())!=sorted([*entries,LOCK]) or z.read(LOCK)!=lock:
                raise ValueError("Invalid bundle")
            for name,sha in entries.items():
                if hashlib.sha256(z.read(name)).hexdigest()!=sha:
                    raise ValueError(name)
        if path!=target:
            path.rename(target)
    (ROOT/LOCK).write_bytes(lock)
    print(target,target.stat().st_size,key)


if __name__=="__main__":
    build()

