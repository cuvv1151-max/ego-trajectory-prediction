"""Summarize matched V3.4c pilot rows. Counts are repeated clip-seed trials."""
import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1]/"results"


def summarize(rows, cases):
    for city in ("boston", "singapore"):
        group = {int(c["clip_index"]):c["change"] for c in cases if c["city"] == city}
        expected = {(clip, seed) for clip in group for seed in (17, 37, 73)}
        base = {}
        for arm in ("baseline", "M1", "M2", "M3"):
            selected = [d for d in rows if d["city"] == city and d["arm"] == arm]
            pairs = {(int(d["clip"]),int(d["seed"])):d for d in selected}
            if set(pairs) != expected or len(selected) != len(expected):
                raise ValueError("Incomplete or duplicate pairs")
            if arm == "baseline":
                base = pairs
            summary = dict(city=city, arm=arm, trials=len(selected),
                           switches=sum(int(d["switches"]) for d in selected))
            for flag in ("off_map", "overlap"):
                diffs = {k:float(v[flag])-float(base[k][flag]) for k,v in pairs.items()}
                summary[flag] = int(sum(float(v[flag]) for v in selected))
                summary[flag+"_added"] = sum(x>0 for x in diffs.values())
                summary[flag+"_removed"] = sum(x<0 for x in diffs.values())
                summary[flag+"_added_in_previous_wins"] = sum(
                    x>0 and group[k[0]]=="removed" for k,x in diffs.items())
            for key in ("mean_error", "progress", "jerk_rms", "accel_rms", "distance"):
                summary[key] = mean(float(d[key]) for d in selected)
            yield summary


def main():
    with (RESULTS/"v34c_scores.csv").open() as f, (RESULTS/"v34_cases.csv").open() as c:
        rows = list(summarize(list(csv.DictReader(f)), list(csv.DictReader(c))))
    with (RESULTS/"v34c_summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
