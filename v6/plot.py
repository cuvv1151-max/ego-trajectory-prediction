"""The figure of v6/report.md, drawn from the result tables in results/.

    python -m v6.plot
"""
import csv
import json
from pathlib import Path

import numpy as np

INK, MUTED, GRID = '#191919', '#5e5e5e', '#e6e6e6'
SEEDS = ('B17', 'B37', 'B73')
# arm: label, colour, line, width, marker, size of the marker at the chosen threshold
ARMS = dict(A=('Present model (COCO weights)', '#7a7a7a', '-', 1.5, 'D', 7),
            C=('Present model, 1280-pixel input', '#d9641e', '--', 1.5, 's', 7.5),
            B=('Fine-tuned on nuImages (three seeds)', '#257de0', '-', 2.4, 'o', 9.5))
ROWS = (('N', 'night', 'recall'), ('G1', 'night', 'precision'), ('G2', 'day', 'recall'), ('G3', 'day', 'precision'))


def curves(results):
    """{(light, arm): rows of threshold, recall, precision in per cent}; B is the mean over the seeds."""
    out = {}
    with (results/'v6_curve.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            row = float(r['threshold']), 100*float(r['recall']), 100*float(r['precision'])
            out.setdefault((r['light'], r['arm']), []).append(row)
    out = {k: np.array(sorted(v)) for k, v in out.items()}
    for light in ('night', 'day'):
        out[light, 'B'] = np.mean([out[light, s] for s in SEEDS], 0)
    return out


def draw(results=Path('results'), path=Path('figures/v6_night.png')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'axes.titlelocation': 'left',
                         'axes.titlesize': 11, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.axisbelow': True})
    data, test = curves(results), json.loads((results/'v6_test.json').read_bytes())
    fig, (night, day, change) = plt.subplots(1, 3, figsize=(10.6, 4.1), layout='constrained',
                                             gridspec_kw=dict(width_ratios=(1, 1, 1.12)))
    handles = {}
    for ax, light, title in ((night, 'night', 'Night'), (day, 'day', 'Day')):
        for arm, (label, colour, line, width, marker, size) in ARMS.items():
            if arm == 'B':
                for s in SEEDS:
                    ax.plot(*data[light, s][:, 1:].T, color=colour, lw=.8, alpha=.45)
            ax.plot(*data[light, arm][:, 1:].T, line, color=colour, lw=width)
            chosen = test['thresholds']['B17' if arm == 'B' else arm]
            x, y = data[light, arm][np.isclose(data[light, arm][:, 0], chosen)][0, 1:]
            handles[arm], = ax.plot(x, y, line, marker=marker, ms=size, color=colour, mec='white', mew=1, lw=width,
                                    label=label, zorder=5)
            if light == 'night':
                dx, dy, side = dict(A=(1.5, .5, 'left'), B=(1.7, .6, 'left'), C=(-1.3, -1.2, 'right'))[arm]
                ax.text(x + dx, y + dy, f'{chosen:.2f}', ha=side, va='center', color=INK, fontsize=9)
        ax.set(title=f'{title}, {test["scenes"][light]} scenes', xlim=(20, 68), ylim=(60, 92),
               xticks=range(20, 70, 10), yticks=range(60, 95, 5), xlabel='Vehicles found, recall (%)')
        ax.grid(color=GRID, lw=.8)
    night.set_ylabel('Reported vehicles that are right, precision (%)')
    day.tick_params(labelleft=False)

    for i, (name, light, measure) in enumerate(ROWS):
        d = test['decisions'][name]
        for arm, v, shift in (('B', d, -.13), ('C', test[light][f'C - A {measure}'], .17)):
            _, colour, _, _, marker, size = ARMS[arm]
            change.plot([100*v['low'], 100*v['high']], [i + shift]*2, color=colour, lw=2 if arm == 'B' else 1.4,
                        solid_capstyle='butt')
            change.plot(100*v['value'], i + shift, marker, color=colour, mec='white', mew=1, ms=.8*size, zorder=5)
        limit, = change.plot([100*d['limit']]*2, [i - .36, i + .1], color=INK, lw=1.6, label='Limit set beforehand')
        change.text(14.8, i - .13, 'holds' if d['holds'] else 'missed', ha='right', va='center', color=INK, fontsize=9,
                    fontweight='normal' if d['holds'] else 'bold')
    change.axvline(0, color=MUTED, lw=.8, zorder=0)
    change.set(title='Change from the present model', xlim=(-11.5, 15), ylim=(3.45, -.55), yticks=range(4),
               yticklabels=['Night recall', 'Night precision', 'Day recall', 'Day precision'],
               xticks=range(-10, 11, 5), xlabel='Percentage points, 95% interval')
    change.tick_params(axis='y', length=0, colors=INK)
    change.spines['left'].set_visible(False)
    change.grid(axis='x', color=GRID, lw=.8)
    fig.legend(handles=[handles['A'], handles['B'], handles['C'], limit], loc='outside lower center', ncols=4,
               frameon=False, fontsize=9.5, handlelength=2.4, columnspacing=1.6)
    fig.savefig(path, dpi=160, facecolor='white')
    return fig


if __name__ == '__main__':
    draw()
    print('figures/v6_night.png')
