"""V5.8 test frames: the frozen V4.5 perception chain on the part-09 test block (v5/v58.md 3), unchanged.

    python -m v5.frames58 extract                 # E:\\nuscene\\v1.0-trainval09_keyframes.tgz -> artifacts/v58/test
    python -m v5.frames58 project                 # V5.7 projection of each scan into the three front cameras
    python -m v4.yolo44c --root artifacts/v58/test
    python -m v5.frames58 objects                 # -> artifacts/v58/test/objects_vehicles.json

The functions are those of v4/frames45.py and v4/lead45.py; only the keyframes (the test scenes of
artifacts/v58/base/selection.json) and the calibration base (artifacts/v58/base) differ.
"""
import argparse, json
from pathlib import Path
from v4.associate44b import check
from v5.eval58 import manifest_rows, test_scenes

BASE = Path('artifacts/v58/base')
ROOT = Path('artifacts/v58/test')
KEYFRAMES = Path('E:/nuscene/v1.0-trainval09_keyframes.tgz')


def samples():
    rows = manifest_rows(BASE, test_scenes(BASE))
    check(rows, 'No test keyframes: run python -m v5.prepare58 first')
    return rows


def main():
    from v4.frames45 import Calibration, extract, project
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('extract', 'project', 'objects'))
    p.add_argument('--keyframes', type=Path, default=KEYFRAMES)
    a = p.parse_args()
    from v5.eval58 import verify_freeze
    verify_freeze()
    rows = samples()
    if a.step == 'extract':
        extract(rows, ROOT, a.keyframes, Calibration(BASE))
    elif a.step == 'project':
        project(rows, ROOT, Calibration(BASE))
    else:
        from v4.lead45 import OBJECTS, car_objects
        out = ROOT / OBJECTS
        check(not out.exists(), f'{out} exists; not overwritten')
        objs = car_objects(ROOT, BASE)
        check(set(objs) == {r['sample_token'] for r in rows}, 'Perceived objects do not cover the test keyframes')
        out.write_text(json.dumps(objs), encoding='utf8', newline='\n')
        print(len(objs), 'keyframes,', sum(map(len, objs.values())), 'perceived vehicles', flush=True)


if __name__ == '__main__':
    main()
