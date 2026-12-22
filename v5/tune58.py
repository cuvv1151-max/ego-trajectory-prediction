"""V5.8 development: the tracker candidates of v5/v58.md section 5 on part 08 (85 scenes), lead F1 and MOTA.

    python -m v5.tune58            # writes results/v58_dev_grid.csv and prints the selected parameters

Selection (v5/v58.md 5): highest development lead F1; within 0.002, higher MOTA, then smaller K. The forecaster
is not run here.
"""
import argparse, csv, itertools, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from v5 import eval58 as ev
from v5 import track58 as tk

GRID = dict(sigma=(0.3, 0.6, 1.0), q=(1.0, 4.0, 16.0), gate=(2.5, 3.5, 5.0), coast=(0, 1, 2),
            output_coasted=(False, True), raw_history=(False, True))
_S = {}


def _init():
    split = ev.Split('dev')
    z = dict(np.load(ev.SPLITS['dev']['base'].parent / 'v45/windows.npz'))
    sel, hist = ev.windows_for(split, z)
    _S.update(split=split, z=z, sel=sel, hist=hist, XA=z['X'][sel])


def score(params):
    if not _S:
        _init()
    s = _S
    outs, hists = ev.arm_outputs(s['split'], 'T', params)
    counts, _ = ev.tracking(s['split'], outs, 'T')
    m = ev.summarize(counts.values())
    X = ev.lead_columns(s['split'], s['z'], s['sel'], s['hist'], 'T', outs, hists, params.raw_history)
    q, _ = ev.lead_quality(X, s['XA'])
    return dict(**params.as_dict(), lead_f1=q['f1'], matched=q['matched'], missed=q['missed'], wrong=q['wrong'],
                false_lead=q['false_lead'], with_vrel=q['with_vrel'], vrel_err=q['vrel_error_median_abs'],
                mota=m['mota'], idf1=m['idf1'], recall=m['recall'], precision=m['precision'], ids=m['ids'])


def select(rows):
    top = max(r['lead_f1'] for r in rows)
    near = [r for r in rows if r['lead_f1'] >= top - 0.002]
    return max(near, key=lambda r: (r['mota'], -r['coast']))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    keys = list(GRID)
    configs = [tk.Params(**dict(zip(keys, v))) for v in itertools.product(*GRID.values())]
    with Pool(a.workers, initializer=_init) as pool:
        rows = pool.map(score, configs, chunksize=4)
    out = Path('results/v58_dev_grid.csv')
    with out.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    best = select(rows)
    print(len(rows), 'configurations; selected:', json.dumps(best))


if __name__ == '__main__':
    main()
