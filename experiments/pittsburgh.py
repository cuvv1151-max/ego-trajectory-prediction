"""Build a frozen Pittsburgh evaluation split without unpacking the whole ZIP."""
from pathlib import Path
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
import hashlib, re, sqlite3, sys, zipfile, json
import numpy as np
from src.datasets.nuplan_log import extract
from experiments.prepare_topk import tracks


def parent(name):
    return re.sub(r"_\d+_\d+$", "", name)


def split(names, mini):
    groups = {parent(n) for n in names}
    fresh = sorted(groups - mini, key=lambda g: hashlib.sha256(
        ("pittsburgh-v1:" + g).encode()).digest())
    held = set(fresh[:max(1, round(len(fresh) * .2))])
    return {g: "excluded" if g in mini else "external" if g in held else "reserve"
            for g in sorted(groups)}


def process(args):
    path, member, dest = args
    name = Path(member).stem
    assert re.fullmatch(r"[0-9.]+_veh-\d+_\d+_\d+", name)
    with zipfile.ZipFile(path) as z, closing(sqlite3.connect(":memory:")) as c:
        c.deserialize(z.read(member))
        c.execute("pragma query_only=ON")
        assert c.execute("select location,logfile from log").fetchall() == [
            ("us-pa-pittsburgh-hazelwood", name)]
        data = extract(c, tracks)
    for key in ("X", "B", "Y", "A"):
        assert np.isfinite(data[key]).all()
    n = len(data["T"])
    np.savez(dest / (name + ".npz"), **{k:data[k] for k in ("X","B","Y","A","dec","T","S")})
    return n


def main(path, mini_path, out):
    out.mkdir(exist_ok=True, parents=True)
    dest = out / "pit_logs"
    dest.mkdir(exist_ok=True)
    with np.load(mini_path) as m:
        mini = set(m["parent"])
        assert len(set(m["log"])) == 64
    with zipfile.ZipFile(path) as z:
        files = {Path(k).stem:k for k in z.namelist() if k.endswith(".db")}
        assert len(files) == sum(k.endswith(".db") for k in z.namelist()) == 1560
    plan = split(files, mini)
    selected = sorted(n for n in files if plan[parent(n)] == "external")
    assert {parent(n) for n in selected}.isdisjoint(mini)
    manifest = json.dumps(dict(groups=plan, selected=selected), indent=2)
    lock = out / "pittsburgh_split.json"
    if lock.exists() and lock.read_text() != manifest:
        raise ValueError("Split mismatch")
    lock.write_text(manifest)
    print(len(selected), "logs", len(set(map(parent, selected))), "parents", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, n in enumerate(pool.map(process, [(path,files[k],dest) for k in selected])):
            if i % 30 == 0:
                print(i+1,n,flush=True)
    chunks = []
    for name in selected:
        with np.load(dest / (name + ".npz")) as d:
            chunks.append(dict(d, parent=np.repeat(parent(name),len(d["T"]))))
    data = {k:np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    assert len(set(data["T"])) == len(data["T"])
    print(len(data["T"]),len(set(data["S"])),data["dec"].sum())
    np.savez(out / "pittsburgh.npz", **data)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
