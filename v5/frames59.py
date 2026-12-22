"""V5.9 test frames: the frozen V4.5 perception chain on the part-05 test block (v5/v59.md 3), unchanged.

    python -m v5.frames59 extract                 # E:\\nuscene\\v1.0-trainval05_keyframes.tgz -> artifacts/v59/test
    python -m v5.frames59 project
    python -m v4.yolo44c --root artifacts/v59/test
    python -m v5.frames59 objects                 # -> artifacts/v59/test/objects_vehicles.json
    python -m v5.points59 --split test            # vehicle point sets
"""
import argparse, json
from pathlib import Path
from v4.associate44b import check
from v5.eval58 import manifest_rows, test_scenes

BASE = Path('artifacts/v59/base')
ROOT = Path('artifacts/v59/test')
KEYFRAMES = Path('E:/nuscene/v1.0-trainval05_keyframes.tgz')


def main():
    from v4.frames45 import Calibration, extract, project
    from v5.eval59 import verify_freeze
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('extract', 'project', 'objects'))
    p.add_argument('--keyframes', type=Path, default=KEYFRAMES)
    a = p.parse_args()
    verify_freeze()
    rows = manifest_rows(BASE, test_scenes(BASE))
    check(rows, 'No test keyframes: run python -m v5.prepare59 first')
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
