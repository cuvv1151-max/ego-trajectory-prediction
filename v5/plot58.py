"""V5.8 figures (written next to the private artifacts, not committed): tracking metrics per arm, lead outcomes,
one bird's-eye example scene and, for the test split, the three decisions."""
from pathlib import Path
import numpy as np

COLORS = dict(D='#9a9a9a', B='#257de0', T='#f47230', O='#00b894', N='#6a4ce2')
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def tracking_bars(review, path):
    plt = _plt()
    rows = [r for r in review['tracking'] if r['stratum'] == 'all']
    metrics = (('recall', 'Recall'), ('precision', 'Precision'), ('mota', 'MOTA'), ('idf1', 'IDF1'))
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
    for ax, (key, label) in zip(axes, metrics):
        arms = [r['arm'] for r in rows if not (r['arm'] == 'D' and key in ('mota', 'idf1'))]
        vals = [r[key] for r in rows if r['arm'] in arms]
        ax.bar(arms, vals, color=[COLORS[a] for a in arms], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', color=INK, fontsize=7)
        ax.set_title(label, color=INK)
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    fig.suptitle(f"{review['split']}: vehicles in front of the ego car, 2 m match "
                 f"(D raw detections, B two-keyframe, T reference, O odometry, N no compensation)", fontsize=8,
                 color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def lead_bars(review, path):
    if 'lead_quality' not in review:
        return
    plt = _plt()
    q = review['lead_quality']
    arms = [a for a in ('B', 'T', 'Th', 'O', 'N') if a in q]
    cats = ('matched', 'missed', 'wrong', 'false_lead')
    fig, ax = plt.subplots(figsize=(7, 2.8))
    w = 0.8 / len(arms)
    for k, a in enumerate(arms):
        vals = [q[a][c] for c in cats]
        x = np.arange(len(cats)) + (k - (len(arms) - 1) / 2) * w
        ax.bar(x, vals, width=w * 0.92, color=COLORS.get(a[0], MUTED), alpha=0.55 if a == 'Th' else 1,
               label=f"{a} (F1 {q[a]['f1']:.3f})")
        for xi, v in zip(x, vals):
            ax.text(xi, v, str(v), ha='center', va='bottom', fontsize=6, color=INK)
    ax.set_xticks(range(len(cats)), ['matched', 'missed', 'wrong car', 'false lead'])
    ax.set_ylabel('windows')
    ax.set_yscale('symlog', linthresh=10)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"{review['split']}: lead vehicle against the annotated lead ({q[arms[0]]['gt_lead']} windows "
                 f"with one)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def bev(outs, sp, path, scene=None):
    """Annotated vehicles (grey), T tracks (one colour per id) and B outputs (blue dots) in one scene, ego frame of
    the first keyframe."""
    plt = _plt()
    from v5 import track58 as tk
    if scene is None:
        scene = max(sp.order, key=lambda s: sum(len(outs['T'][0][t]) for t in sp.order[s]))
    toks = sp.order[scene]
    origin = sp.ego[toks[0]]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ego = np.array([tk.to_vehicle(sp.ego[t][0], origin)[0] for t in toks])
    ax.plot(ego[:, 0], ego[:, 1], color=INK, lw=2, label='ego (reference)')
    for t in toks:
        for g in sp.ann[t]:
            if g['category'].startswith('vehicle.'):
                p = tk.to_vehicle(g['translation'][:2], origin)[0]
                ax.plot(p[0], p[1], 's', ms=2.5, color='#c8c8c8', zorder=1)
    if 'B' in outs:
        for t in toks:
            for r in outs['B'][0][t]:
                p = tk.to_vehicle(r['xy'], origin)[0]
                ax.plot(p[0], p[1], 'o', ms=2, color=COLORS['B'], zorder=2)
    tracks = {}
    for t in toks:
        for r in outs['T'][0][t]:
            tracks.setdefault(r['id'], []).append(tk.to_vehicle(r['xy'], origin)[0])
    cmap = plt.get_cmap('tab20')
    for k, (i, pts) in enumerate(sorted(tracks.items())):
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], '-', lw=1.2, color=cmap(k % 20), zorder=3)
    ax.plot([], [], 's', color='#c8c8c8', label='annotated vehicles')
    ax.plot([], [], 'o', color=COLORS['B'], ms=3, label='B outputs')
    ax.plot([], [], '-', color=COLORS['T'], label=f'T tracks ({len(tracks)})')
    ax.set_aspect('equal')
    ax.set_xlabel('x (m), first keyframe')
    ax.set_ylabel('y (m)')
    ax.legend(frameon=False, fontsize=7, loc='best')
    ax.set_title(f'{scene}: {len(toks)} keyframes', color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def decisions(review, path):
    d = review.get('decisions')
    if not isinstance(d, dict) or not d:
        return
    plt = _plt()
    rows = []
    if 'D1' in d:
        rows.append(('D1 plan deviation T-B (m)', d['D1']['deviation'], d['D1']['deviation_lo'],
                     d['D1']['deviation_hi'], 0.0))
        rows.append(('D1 guardrail ADE T-B (m)', d['D1']['ade'], d['D1']['ade_lo'], d['D1']['ade_hi'], 0.02))
    if 'D2' in d:
        rows.append(('D2 balanced accuracy O-T', d['D2']['difference'], d['D2']['lo'], d['D2']['hi'], -0.03))
    if 'D3' in d:
        rows.append(('D3 balanced accuracy T-B', d['D3']['difference'], d['D3']['lo'], d['D3']['hi'], 0.0))
    fig, axes = plt.subplots(len(rows), 1, figsize=(6, 1.0 * len(rows) + 0.4))
    axes = np.atleast_1d(axes)
    for ax, (label, pt, lo, hi, line) in zip(axes, rows):
        ax.axvline(0, color=GRID, lw=1)
        ax.axvline(line, color=COLORS['T'], lw=1, ls='--')   # decision threshold
        ax.errorbar([pt], [0], xerr=[[pt - lo], [hi - pt]], fmt='o', color=INK, capsize=3)
        ax.set_yticks([])
        ax.set_title(f'{label}: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]', fontsize=8, color=INK, loc='left')
        span = max(abs(lo), abs(hi), abs(line)) * 1.3 + 1e-3
        ax.set_xlim(-span, span)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def figures(review, outs, sp, root, name):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tracking_bars(review, root / f'{name}_tracking.png')
    lead_bars(review, root / f'{name}_leads.png')
    if 'T' in outs:
        bev(outs, sp, root / f'{name}_bev.png')
    decisions(review, root / f'{name}_decisions.png')
