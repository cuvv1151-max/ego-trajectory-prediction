"""Paired development contrasts, conditional on three frozen students."""
import numpy as np
from experiments.score_calibration import MODES, KEYS, DIR, SEEDS, load, read, digest
from experiments.bottleneck import paired, labels, save


def main():
    d,c = load("dev"),read(["dev"])
    g = labels(d,c)
    runs = {}
    for s in SEEDS:
        with np.load(DIR/f"score_{s}.npz") as z:
            assert z["split"].item()==digest()
            np.testing.assert_array_equal(z["T"],d["T"])
            for mode in MODES:
                for k in ("ade","top","temperature",*KEYS):
                    v = z[mode+"/"+k]
                    assert np.isfinite(v).all()
                    runs.setdefault((mode,k),[]).append(v)
    rows,pairs = [],[]
    for name in ("all","start","hold","slowing","stop","turn","multi"):
        m = g[name]
        for k in ("ade","top","temperature",*KEYS):
            if k=="reaches_2m" and name not in ("start","hold"):
                continue
            avg = {}
            for mode in MODES:
                v = np.array(runs[mode,k],dtype=float)[:,m]
                avg[mode] = v.mean(0)
                for seed,val in zip((*SEEDS,"mean"),[*v,avg[mode]]):
                    rows.append([name,k,mode,seed,m.sum(),val.mean()])
                if k=="temperature":
                    continue
                for ref in MODES[:MODES.index(mode)]:
                    diff = avg[mode]-avg[ref]
                    pairs.append([name,k,mode,ref,*paired(diff,d["parent"][m])])
    save("score_calibration_scores","subset metric mode seed n value",rows)
    save("score_calibration_pairs","subset metric mode ref delta lo hi drives_lower",pairs)


if __name__=="__main__":
    main()
