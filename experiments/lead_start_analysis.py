from src.settings import OUT
import json, csv
import numpy as np
from collections import Counter
from pathlib import Path

p = OUT
raw = sorted(
    json.loads((p / "trace.json").read_text()), key=lambda x: (x["log"], x["time"])
)


def analyze(r, h=0.5):
    d = float(r["excursion"])
    label = "start" if d >= 2 else "hold" if d <= 0.5 else "creep"
    k = r["candidate"]
    t = np.array(r["times"])
    xy = np.array([a if a else [np.nan, np.nan] for a in r["points"]])
    v = np.diff(xy, axis=0) * 1e6 / np.diff(t[:5])[:, None]
    f = v @ r["axis"]
    speed = np.linalg.norm(v, axis=1)
    ids = r["history_ids"]
    switch = bool(k and any(a and a != k for a in ids))
    stable = bool(k and all(a == k for a in ids))
    signal = bool((f[-2:] >= h).all())
    onset = None
    if not k:
        status = "none"
    elif not np.isfinite(f[-2:]).all():
        status = "missing"
    elif signal:
        j = 2
        while j > 0 and f[j - 1] >= h:
            j -= 1
        if j > 0 and speed[j - 1] < h:
            status = "observed_start"
            onset = j
        elif j == 0:
            status = "already_moving"
        else:
            status = "moving_unclear"
    elif (speed[-2:] < h).all():
        status = "quiet"
    elif f[-1] >= h:
        status = "recent_only"
    else:
        status = "other"
    e = np.array(r["ego_speed"])
    ego = next((a for a in range(4, 9) if min(e[a : a + 2]) >= 0.5), None)
    lag = (t[ego + 1] - t[onset + 1]) / 1e6 if ego != None and onset != None else ""
    row = {
        a: r[a]
        for a in [
            "parent",
            "log",
            "scene",
            "frame",
            "time",
            "candidate",
            "speed",
            "excursion",
            "motion_ADE",
            "chosen_ADE",
            "motion_FDE",
            "chosen_FDE",
        ]
    }
    row.update(
        label=label,
        history="|".join(ids),
        switch=switch,
        stable=stable,
        signal=signal,
        status=status,
        lag_s=lag,
        ego_start_end_s=(t[ego + 1] - t[4]) / 1e6 if ego != None else "",
        quiet_ego_history=bool(max(e[:4]) < 0.5),
    )
    for i, a in enumerate(f):
        row["forward_" + str(i)] = round(a, 4) if np.isfinite(a) else ""
    return row


def collect(h):
    rows = []
    runs = []
    for r in raw:
        a = analyze(r, h)
        if (
            not rows
            or a["log"] != rows[-1]["log"]
            or a["scene"] != rows[-1]["scene"]
            or a["label"] != rows[-1]["label"]
            or a["time"] - rows[-1]["time"] > 650000
        ):
            runs.append([])
        a["run"] = len(runs)
        rows.append(a)
        runs[-1].append(a)
    return rows, runs


def save(n, a):
    with (p / (n + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(a[0]))
        w.writeheader()
        w.writerows(a)


rows, runs = collect(0.5)
save("windows", rows)
events = []
for run in runs:
    a = run[-1].copy()
    a.update(
        windows=len(run),
        first_frame=run[0]["frame"],
        any_signal=any(x["signal"] for x in run),
        any_onset=any(x["status"] == "observed_start" for x in run),
        different_candidates=len({x["candidate"] for x in run if x["candidate"]}),
    )
    events.append(a)
save("events", events)
for sample in [rows, events]:
    for label in ["start", "hold", "creep"]:
        a = [r for r in sample if r["label"] == label]
        print(label, len(a), Counter(r["status"] for r in a))
        for b in [
            a,
            [r for r in a if r["signal"]],
            [r for r in a if r["status"] == "observed_start"],
        ]:
            print(
                "n,signal,stable,switch,egoquiet,any,anyonset",
                len(b),
                *[
                    sum(bool(r.get(k)) for r in b)
                    for k in [
                        "signal",
                        "stable",
                        "switch",
                        "quiet_ego_history",
                        "any_signal",
                        "any_onset",
                    ]
                ]
            )
        if label == "start":
            times = [r["lag_s"] for r in a if r["lag_s"] != ""]
            print(
                "lag",
                len(times),
                np.percentile(times, [0, 25, 50, 75, 100]) if times else None,
                "noego",
                sum(r["ego_start_end_s"] == "" for r in a),
            )
for h in [0.3, 0.5, 1.0]:
    a, b = collect(h)
    for sample in [a, [r[-1] for r in b]]:
        print(h, Counter(r["label"] for r in sample if r["signal"]))
starts = [q for q in runs if q[-1]["label"] == "start"]
obs = [
    next(a for a in q if a["status"] == "observed_start")
    for q in starts
    if any(a["status"] == "observed_start" for a in q)
]
save("onsets", obs)
print(
    "first",
    len(obs),
    np.percentile([r["lag_s"] for r in obs], [0, 25, 50, 75, 100]),
    len(set(a["parent"] for a in obs)),
    sum(a["quiet_ego_history"] for a in obs),
)
for a in obs[:3]:
    print(
        a["log"],
        a["frame"],
        a["candidate"],
        a["lag_s"],
        [a["forward_" + str(i)] for i in range(4)],
    )
for label in ["start", "hold", "creep"]:
    a = [r for r in rows if r["label"] == label]
    print(
        label,
        "stable_signal",
        sum(r["stable"] and r["signal"] for r in a),
        "gate_loss",
        sum(float(r["chosen_ADE"]) - float(r["motion_ADE"]) for r in a),
        "stable_sig_loss",
        sum(
            float(r["chosen_ADE"]) - float(r["motion_ADE"])
            for r in a
            if r["stable"] and r["signal"]
        ),
    )
print(
    "runs gap",
    min(
        (b[0]["time"] - a[-1]["time"]) / 1e6
        for a, b in zip(starts, starts[1:])
        if a[-1]["log"] == b[0]["log"]
    ),
)
summary = []
for label in ["start", "hold", "creep", "low"]:
    a = [r for r in rows if label == "low" or r["label"] == label]
    for rule in ["motion", "chosen", "replay"]:
        vals = np.array(
            [
                [
                    float(
                        r[
                            (
                                "motion"
                                if rule == "motion"
                                or (rule == "replay" and r["stable"] and r["signal"])
                                else "chosen"
                            )
                            + "_"
                            + m
                        ]
                    )
                    for m in ["ADE", "FDE"]
                ]
                for r in a
            ]
        )
        summary.append(
            dict(
                label=label,
                rule=rule,
                n=len(a),
                ADE=vals[:, 0].mean(),
                FDE=vals[:, 1].mean(),
            )
        )
        print(label, rule, vals.mean(0))
save("replay", summary)
