"""Offline, budget-matched cross-log retrieval. No reference data."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v5.retrieve54 import OUT, SECTORS, eligible, descriptor, cloud, refine

DEST = Path('artifacts/v55')
BUDGET = 150


def coarse(x):
    y = x.reshape(len(x), 10, 2, SECTORS).max(axis=2)
    y = y + np.roll(y, 1, axis=2) + np.roll(y, -1, axis=2)
    return y / np.maximum(np.linalg.norm(y, axis=(1,2), keepdims=True), 1e-12)


def corr(f, i, ids):
    return np.fft.irfft((f[ids]*f[i].conj()).sum(axis=1), n=SECTORS, axis=1)


def rank5(scores, ids, i):
    out = []
    for k in np.argsort(-scores.max(axis=1), kind='stable')[:5]:
        shift = int(scores[k].argmax())
        out.append(dict(query=i, match=int(ids[k]), rank=len(out)+1,
                        score=float(scores[k,shift]), shift=shift))
    return out


def key(r):
    return r['query'], r['match'], r['shift']


def allocate(records, budget=BUDGET):
    return sorted(records, key=lambda r: (-r['score'], *key(r)))[:budget]


def fit(job):
    a, b, shift = job
    try:
        T, overlap = refine(cloud(a), cloud(b), shift*2*np.pi/SECTORS)
        return dict(matrix=T.tolist(), overlap=overlap,
                    accepted=bool(overlap >= .55 and np.linalg.norm(T[:2,3]) <= 5))
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(error=str(exc), accepted=False)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    rows = json.loads((OUT/'queries.json').read_text())
    x = np.stack([descriptor(cloud(r)) for r in rows])
    ring = x.mean(axis=2)
    fine, broad = [np.fft.rfft(a, axis=2) for a in (x, coarse(x))]
    arms = dict(fine=[], multi=[])
    for i in range(len(rows)):
        ids = eligible(rows,i)
        if not len(ids):
            continue
        ids = ids[np.argsort(np.linalg.norm(ring[ids]-ring[i],axis=1))[:20]]
        f = corr(fine,i,ids)
        arms['fine'].extend(rank5(f,ids,i))
        arms['multi'].extend(rank5((f+corr(broad,i,ids))/2,ids,i))
    jobs = sorted({key(r) for arm in arms.values() for r in allocate(arm)})
    print('Unique ICP fits',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        fits = dict(zip(jobs, pool.map(fit, [(rows[i],rows[j],s) for i,j,s in jobs])))
    for arm in arms.values():
        for r in allocate(arm):
            r.update(fits[key(r)])
    tmp = DEST/'candidates.tmp'
    tmp.write_text(json.dumps(arms,allow_nan=False))
    tmp.replace(DEST/'candidates.json')


if __name__ == '__main__':
    main()
