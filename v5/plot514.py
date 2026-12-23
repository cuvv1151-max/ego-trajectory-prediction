"""V5.13 and V5.14 test results in one figure (v5/v514.md 9), drawn only from the committed files under results/.

    python -m v5.plot514        # figures/v5_odometry.png

No scans, images, poses or annotations are read.
"""
import csv
from pathlib import Path
from v5.plot512 import BLUE, GREY, GRID, INK, MUTED, load, save, style

R = Path('results')
ARMS = {'P': 'motion prior first', 'S': '20 Hz tracking', 'K': 'keyframes, elevated-point check',
        'V': 'K + 20 Hz tracking'}


def failures(name, arm):
    """Net change in gross failures per scene, arm minus F, for the scenes where it is not zero, and both totals."""
    net, totals = {}, [0, 0]
    with (R / f'{name}_test_pairs.csv').open(encoding='utf8', newline='') as f:
        for r in csv.DictReader(f):
            a, b = (r[f'{q}_fail'] in ('True', '1') for q in (arm, 'F'))
            totals[0] += b
            totals[1] += a
            net[r['scene']] = net.get(r['scene'], 0) + a - b
    return {s: v for s, v in net.items() if v}, totals


def comparisons():
    """Each test's arms against F, per 1000 pairs: estimate, interval, failure counts and the registered verdict."""
    out = []
    for name, scenes, arms in (('v513', 159, 'PS'), ('v514', 191, 'SKV')):
        review = load(f'{name}_test_review.json')
        verdict = {d['a']: d['holds'] for d in review['decisions'].values() if d['b'] == 'F'}
        rows = {c['a']: c for c in review['comparisons'] if c['stratum'] == 'all' and c['b'] == 'F'}
        for a in arms:
            c = rows[a]
            out.append(dict(test=name, scenes=scenes, arm=a, estimate=1000 * c['failure_diff'], lo=1000 * c['failure_lo'],
                            hi=1000 * c['failure_hi'], counts=failures(name, a)[1],
                            verdict={True: 'holds', False: 'no evidence', None: 'described only'}[verdict.get(a)]))
    return out


def figure(path=Path('figures/v5_odometry.png')):
    plt = style()
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.size': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=(1.45, 1), layout='constrained')
    rows, y, ticks = comparisons(), 0., []
    look = {'holds': dict(marker='o', mfc=BLUE, color=BLUE), 'no evidence': dict(marker='o', mfc='white', color=MUTED),
            'described only': dict(marker='s', mfc=GREY, color=MUTED)}
    shown = set()
    for test in ('v513', 'v514'):
        some = [r for r in rows if r['test'] == test]
        left.text(-10.3, y, f"V5.{test[2:]} test, {some[0]['scenes']} scenes", fontsize=11, color=INK, va='center')
        y += 0.8
        for r in some:
            style_ = look[r['verdict']]
            left.plot([r['lo'], r['hi']], [y, y], color=style_['color'], lw=2, zorder=2)
            left.plot(r['estimate'], y, ls='', ms=8, mew=1.5, zorder=3, **style_,
                      label=None if r['verdict'] in shown else r['verdict'])
            shown.add(r['verdict'])
            left.text(3.8, y, f"{r['counts'][0]} → {r['counts'][1]}", fontsize=10, color=INK, va='center', ha='left')
            ticks.append((y, f"{r['arm']}: {ARMS[r['arm']]}"))
            y += 1
        y += 0.4
    left.text(3.8, 0, 'failures, F → arm', fontsize=10, color=MUTED, va='center', ha='left')
    left.axvline(0, color=INK, lw=0.8, zorder=1)
    left.set(xlim=(-10.5, 6.8), ylim=(y - 0.6, -0.7), xlabel='change in gross failures per 1000 pairs, arm minus F (95% interval)')
    left.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    left.set_xticks(range(-10, 4, 2))
    left.tick_params(axis='y', length=0)
    left.set_title('V5.14: every interval lies below zero; V5.13: none did', loc='left', fontsize=11, color=INK)
    handles, names = left.get_legend_handles_labels()
    order = [names.index(n) for n in ('holds', 'no evidence', 'described only')]
    left.legend([handles[i] for i in order], [names[i] for i in order], frameon=False, fontsize=10, loc='upper center',
                bbox_to_anchor=(0.4, -0.16), ncols=3, handletextpad=0.2)

    start = 0
    for name, arm, color in (('v513', 'S', GREY), ('v514', 'K', BLUE)):
        net = sorted(failures(name, arm)[0].values())
        x = [start + k for k in range(len(net))]
        right.bar(x, net, width=0.8, color=color, zorder=2)
        for k, v in zip(x, net):
            if abs(v) < 3:          # the rest can be read off the axis
                continue
            right.text(k, v + (0.25 if v > 0 else -0.25), f'{v:+d}'.replace('-', '−'), ha='center', fontsize=9, color=INK,
                       va='bottom' if v > 0 else 'top')
        right.text((x[0] + x[-1]) / 2, 5.2, f"V5.{name[2:]}, {arm}\n{sum(v < 0 for v in net)} scenes better, {sum(v > 0 for v in net)} worse",
                   ha='center', va='bottom', fontsize=10, color=INK)
        start = x[-1] + 3
    right.axhline(0, color=INK, lw=0.8, zorder=3)
    right.set(ylim=(-15.8, 8.2), ylabel='net change in failures against F')
    right.set_xticks([])
    right.set_xlabel('one bar per scene with a change')
    right.spines['bottom'].set_visible(False)
    right.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    right.grid(True, axis='y', color=GRID, lw=0.6)
    right.set_axisbelow(True)
    right.set_title("V5.13's gain came mostly from two scenes", loc='left', fontsize=11, color=INK)
    if path is not None:
        save(plt, fig, path)
    return fig


if __name__ == '__main__':
    figure()
    for r in comparisons():
        print(f"{r['test']} {r['arm']}-F {r['estimate']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] per 1000 pairs, "
              f"failures {r['counts'][0]} -> {r['counts'][1]}, {r['verdict']}")
