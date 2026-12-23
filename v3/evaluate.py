"""Check V3.2 archive against A3 and summarize the nine early-stop evaluations."""
import csv
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import torch

from v3.prepare import ROOT, OUT, MANIFEST, verify
from v3.train import JOBS, MODES, factory, p2

FIELDS = ("val_loss", "ade1", "fde1", "ade16", "fde16", "oracle16")


def require(ok, name):
    if not ok:
        raise ValueError(name)


def read_model(z, mode, seed, key):
    name = f"{mode}_{seed}"
    r = json.loads(z.read(name+"/metrics.json"))
    raw = z.read(name+"/model.pt")
    require(hashlib.sha256(raw).hexdigest() == r["weights"], name+" weights")
    s = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    for record in (r, s):
        require((record["mode"],record["seed"],record["inputs"],record["config"]) ==
                (mode, seed, key, p2.DIFFUSION), name+" identity")
    require(not r["smoke"] and r["rows"] == [96383,30135] and
            (s["head"],s["variant"],s["recipe"],s["mirror"]) ==
            ("diffusion","route","A3",True), name+" split")
    hist = r["history"]
    epoch = r["best_epoch"]
    require(epoch == s["epoch"] and [h["epoch"] for h in hist] == list(range(len(hist)))
            and 0 <= epoch < len(hist) <= 60, name+" epoch")
    loss = hist[epoch]["val_loss"]
    require(loss == min(h["val_loss"] for h in hist), name+" selection")
    model = factory(mode)()
    model.load_state_dict(s["state"], strict=True)
    require(all(torch.isfinite(v).all() for v in model.state_dict().values()), name+" nonfinite state")
    p = r["validation_plans"]
    row = dict(mode=mode, seed=seed, epoch=epoch, val_loss=loss,
               ade1=p["D1"]["ade"], fde1=p["D1"]["fde"], ade16=p["D16"]["ade"],
               fde16=p["D16"]["fde"], oracle16=p["best_of_16_ade"],
               peak_bytes=r["peak_allocated_bytes"], weights=r["weights"])
    require(all(np.isfinite(row[k]) and row[k]>=0 for k in FIELDS)
            and row["oracle16"] <= min(row["ade16"],row["ade1"]), name+" metrics")
    return model.eval(), row


def audit():
    verify()
    key = hashlib.sha256((ROOT/MANIFEST).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    rows = []
    with ZipFile(OUT/"v32_results.zip") as z:
        expected = [f"{m}_{s}/{f}" for m,s in JOBS for f in ("metrics.json","model.pt")]
        require(sorted(i.filename for i in z.infolist() if not i.is_dir()) == sorted(expected),
                "Unexpected or duplicate files")
        for mode, seed in JOBS:
            _, row = read_model(z,mode,seed,key)
            rows.append(row)
    return rows, key


def main():
    torch.set_num_threads(2)
    rows, _ = audit()
    with (ROOT/"results/v33_open.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for m in MODES:
        a = np.array([[r[k] for k in FIELDS] for r in rows if r["mode"]==m])
        print(m, a.mean(0).round(6), a.std(0, ddof=1).round(6))
    print("Peak GiB", max(r["peak_bytes"] for r in rows)/2**30)


if __name__ == "__main__":
    main()
