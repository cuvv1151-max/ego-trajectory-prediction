"""V5.12 summary figures and table (v5/v512.md), drawn only from the committed files under results/.

    python -m v5.plot512        # figures/v5_decisions.png, v5_failures.png, v5_scenes.png, results/v512_summary.csv

No scans, images, poses or annotations are read.
"""
import csv, json
from pathlib import Path
import numpy as np

R = Path('results')
BLUE, ORANGE, GREY = '#257de0', '#f47230', '#b4b4b4'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
S_STAR = 0.46          # results/v59_freeze.json
STUCK_DEG = 1.0        # a gross failure with a heading error below this is a pure translation failure


def load(name):
    return json.loads((R / name).read_bytes())


def pairs(split='test'):
    out = []
    with (R / f'v59_{split}_pairs.csv').open(encoding='utf8', newline='') as f:
        for r in csv.DictReader(f):
            out.append(dict(scene=r['scene'], **{f'{a}_{k}': (r[f'{a}_{k}'] == 'True') if k in ('fail', 'flagged')
                                                 else float(r[f'{a}_{k}'])
                                                 for a in 'IFAM' for k in ('e_t', 'e_yaw', 'fail', 'support', 'flagged')}))
    return out


def decisions():
    """The six pre-registered V5 decisions: (round, question, estimate, lo, hi, threshold, unit, holds)."""
    a, b = load('v58_test_review.json')['decisions'], load('v59_test_review.json')['decisions']
    d1 = a['D1']
    rows = [('V5.8 D1', 'Tracked lead vs two-frame: plan deviation', d1['deviation'], d1['deviation_lo'],
             d1['deviation_hi'], 0.0, 'mm', 1000, d1['holds'], 'below'),
            ('V5.8 D2', 'LiDAR vs reference ego motion: moving/static accuracy', a['D2']['difference'], a['D2']['lo'],
             a['D2']['hi'], -0.03, 'pp', 100, a['D2']['holds'], 'above'),
            ('V5.8 D3', 'Tracker vs two-frame: moving/static accuracy', a['D3']['difference'], a['D3']['lo'],
             a['D3']['hi'], 0.0, 'pp', 100, a['D3']['holds'], 'above'),
            ('V5.9', 'Failure check: gross failure rate', b['D1']['failure_rate_diff'], b['D1']['lo'], b['D1']['hi'],
             0.0, 'pp', 100, b['D1']['holds'], 'below'),
            ('V5.10', 'Remove all vehicles: clipped pair error', b['D2']['rpe_clipped_diff'], b['D2']['lo'],
             b['D2']['hi'], 0.0, 'mm', 1000, b['D2']['holds'], 'below'),
            ('V5.11', 'Remove moving vehicles: clipped pair error', b['D3']['rpe_clipped_diff'], b['D3']['lo'],
             b['D3']['hi'], 0.0, 'mm', 1000, b['D3']['holds'], 'below')]
    return [dict(round=r[0], question=r[1], estimate=r[2] * r[7], lo=r[3] * r[7], hi=r[4] * r[7],
                 threshold=r[5] * r[7], unit=r[6], better=r[9], holds=r[8]) for r in rows]


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def save(plt, fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def fig_decisions(rows, path):
    plt = style()
    fig, axes = plt.subplots(len(rows), 1, figsize=(8.5, 7.2))
    for ax, r in zip(axes, rows):
        color = BLUE if r['holds'] else MUTED
        ax.axvline(r['threshold'], color=ORANGE, lw=1.2, ls='--')
        ax.plot([r['lo'], r['hi']], [0, 0], color=color, lw=2)
        ax.plot([r['estimate']], [0], 'o', color=color, ms=8)
        ends = [r['lo'], r['hi'], r['threshold']]
        pad = 0.12 * (max(ends) - min(ends))
        ax.set_xlim(min(ends) - pad, max(ends) + pad)
        ax.set_ylim(-1, 1)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_title(f"{r['round']}  {r['question']}", loc='left', fontsize=9, color=INK)
        ax.set_title(f"{'holds' if r['holds'] else 'no evidence'}   {r['estimate']:+.2f} [{r['lo']:+.2f}, "
                     f"{r['hi']:+.2f}] {r['unit']}", loc='right', fontsize=9, color=color)
    fig.suptitle('V5 pre-registered test decisions: 95% scene-bootstrap intervals; dashed line = threshold the whole '
                 'interval must clear', fontsize=9, color=MUTED)
    fig.tight_layout()
    save(plt, fig, path)


def fig_failures(rows, path):
    plt = style()
    ok = [r for r in rows if not r['I_fail']]
    turn = [r for r in rows if r['I_fail'] and r['I_e_yaw'] >= STUCK_DEG]
    stuck = [r for r in rows if r['I_fail'] and r['I_e_yaw'] < STUCK_DEG]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for data, color, size, label in ((ok, GREY, 6, f'within limits ({len(ok)})'),
                                     (turn, BLUE, 42, f'heading failure ({len(turn)})'),
                                     (stuck, ORANGE, 42, f'"not moving" failure ({len(stuck)})')):
        ax.scatter([r['I_support'] for r in data], [max(r['I_e_t'], 1e-3) for r in data], s=size, color=color,
                   edgecolor='white', linewidth=0 if size < 10 else 0.8, label=label, zorder=2 if size < 10 else 3)
    ax.axvline(S_STAR, color=INK, lw=1, ls='--')
    ax.text(S_STAR - 0.006, 1.3e-3, 'flagged by the check', ha='right', fontsize=8, color=INK)
    ax.set_yscale('log')
    ax.set_xlabel('ICP inlier fraction (original odometry, arm I)')
    ax.set_ylabel('pair translation error (m)')
    ax.set_title('Heading failures often have few inliers; "not moving" failures look like good fits', loc='left',
                 fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc='lower left', bbox_to_anchor=(0, 0.12))
    ax.grid(True, axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(plt, fig, path)


def failures_by_scene(rows):
    out = {}
    for r in rows:
        c = out.setdefault(r['scene'], [0, 0])
        c[0] += r['I_fail']
        c[1] += r['F_fail']
    return {s: c for s, c in sorted(out.items()) if any(c)}


def fig_scenes(rows, path):
    plt = style()
    c = failures_by_scene(rows)
    names = sorted(c, key=lambda s: (c[s][1] - c[s][0], s))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y = np.arange(len(names))
    for k, (color, label) in enumerate(((GREY, 'original (I)'), (BLUE, 'with failure check (F)'))):
        v = [c[s][k] for s in names]
        pos = y + (0.2 if k == 0 else -0.2)
        ax.barh(pos, v, height=0.36, color=color, label=f'{label}: {sum(v)}')
        for p, x in zip(pos, v):
            ax.text(x + 0.05, p, str(x), va='center', fontsize=8, color=INK)
    ax.set_yticks(y, names)
    ax.set_xlabel('gross failures among about 40 keyframe pairs')
    ax.set_title(f'Fewer failures in {sum(v[1] < v[0] for v in c.values())} scenes '
                 f'({sum(v[1] == 0 for v in c.values())} cleared); {sum(v[1] > 0 for v in c.values())} keep failures',
                 loc='left', fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    save(plt, fig, path)


def main():
    rows, ds = pairs(), decisions()
    with (R / 'v512_summary.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(ds[0]), lineterminator='\n')
        w.writeheader()
        for d in ds:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()})
    F = Path('figures')
    fig_decisions(ds, F / 'v5_decisions.png')
    fig_failures(rows, F / 'v5_failures.png')
    fig_scenes(rows, F / 'v5_scenes.png')
    for d in ds:
        print(f"{d['round']:8} {d['estimate']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] {d['unit']} "
              f"{'holds' if d['holds'] else 'no evidence'}")
    print(failures_by_scene(rows))


if __name__ == '__main__':
    main()
