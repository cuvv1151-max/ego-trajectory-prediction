"""Full development validation of the V3.8h map costs against D3-CV."""
import argparse
from pathlib import Path

from tools.round9_batch import bind, exclusive
from v3_reports import v38f_full as f, v38f_report as report, v38h_maps as h
from v3_reports.v38f_full import CITIES, cv, full, r

OUT = r.OUT / "v38i"
ARMS = ("MAP3", "MAP4")


def source_key():
    return r.key_for(f.source_key(), r.digest(Path(h.__file__)), r.digest(Path(__file__)))


verify = bind(cv.prev.verify, OUT=OUT, source_key=source_key)


def scorer(maps):
    def score(draws, area, arm, changes, timestamps):
        if arm not in ARMS:
            raise ValueError(arm)

        def cost(plans, pose, area, traffic, mode):
            if mode != "M1":
                raise ValueError(mode)
            return maps.costs(plans, pose, (arm,))[arm]

        return bind(f.score, ARMS=("cv",), penalties=cost)(
            draws, area, "cv", changes, timestamps)
    return score


def export(paths, key):
    rows = []
    for city, path in zip(CITIES, paths, strict=True):
        cv.verify(city, path, key, ("D3",))
        verify(city, path, key, ARMS)
        data = r.load(city)
        baseline = bind(report.read_metrics, OUT=cv.OUT)(city, "D3")
        read = bind(report.read_metrics, OUT=OUT)
        variants = {arm: read(city, arm) for arm in ARMS}
        rows.extend(report.summarize(city, data["parent"], report.cohorts(data),
                                     baseline, variants))
    report.write("v38i_paired.csv", "city arm cohort metric clips drives map0 value delta low high "
                 "seed17 seed37 seed73 removed added removed_repeat added_repeat", rows)
    print("Verified 6 MAP0 and 12 V3.8i runs. Exported", len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with exclusive(OUT / "run.lock"):
        r.require(len(full.status()) == 18, "Incomplete original runs")
        _, key = r.audit()
        if not args.report_only:
            for city, path in zip(CITIES, args.maps, strict=True):
                cv.verify(city, path, key, ("D3",))
            with r.ZipFile(r.OUT / "v32_results.zip") as archive:
                for city, path in zip(CITIES, args.maps, strict=True):
                    layers, _ = r.index_for(path, city)
                    maps = h.Maps(list(layers[1].values()) + layers[2])
                    run = bind(full.run, OUT=OUT, ARMS=ARMS, source_key=source_key,
                               rerank=scorer(maps))
                    run(city, path, archive, key)
                    verify(city, path, key, ARMS)
                    del maps, layers, run, _
        export(args.maps, key)


if __name__ == "__main__":
    main()
