"""Unit tests for V4.4b association (v4/associate44b.py) and its review (v4/review44b.py).
Synthetic data only. Run from the repo root: python -m unittest discover -s v4"""
import hashlib, json, tempfile, unittest
from pathlib import Path
import numpy as np
from v4.associate44b import CAMS, WEIGHT, associate, count, dump, score, select, sha
from v4.associate44b import Test as AssociateBuiltinTests   # noqa: F401  (run the original four tests)
from v4 import review44b as R
from v5.fusion57 import reference

try:
    import cv2  # noqa: F401
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False

TOKEN = 'b' * 32


def make_root(td, det_same=True, write_reference=False, cameras=None, size=(10, 6)):
    """One scan, six views. Views 0-1 hold a car box over points 0-2, view 2 a person box over point 2."""
    root = Path(td)
    seg, kit, base = root / 'v44a/segment', root / 'v57/pilot', root / 'v57' / TOKEN
    det = root / 'v44a/detect'
    for p in (seg, det, kit / 'images', base):
        p.mkdir(parents=True, exist_ok=True)
    np.savez(base / 'scan.npz', points=np.zeros((6, 3)), world=np.eye(4))
    tasks, rows, drows = [], [], []
    for i, cam in enumerate(cameras or sorted(CAMS)):
        img = kit / 'images' / f'{i}.jpg'
        img.write_bytes(bytes([i, 7]))
        task = dict(token=TOKEN, camera=cam, image=f'images/{i}.jpg', sha256=sha(img))
        tasks.append(task)
        boxes = []
        if i < 3:
            boxes = [dict(category='car' if i < 2 else 'person', score=.8, xyxy=[0, 0, 10, 6])]
            np.savez(seg / f'{i:03}.npz', masks=np.ones((1, 6, 10), bool))
        rows.append(dict(task=task, boxes=boxes, size=list(size)))
        drows.append(dict(task=task, boxes=boxes if det_same else [], size=list(size)))
        ids = np.array([0, 1, 2] if i < 2 else [2] if i == 2 else [3])
        np.savez(base / (cam + '.npz'), ids=ids, uv=np.ones((len(ids), 2)) * 3, z=np.ones(len(ids)), size=[10, 6])
    dump(kit / 'tasks.json', tasks)
    dump(seg / 'predictions.json', dict(task='segment', sha256=WEIGHT, rows=rows))
    dump(det / 'predictions.json', dict(task='detect', sha256=R.DET_WEIGHT, rows=drows))
    if write_reference:
        dump(root / 'v57/reference.json', {TOKEN: []})
    return root


def digest_tree(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def box(category, centre, size, yaw=0.0):
    return dict(category=category, translation=list(centre), size=list(size),
                rotation=[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class AssociationChecks(unittest.TestCase):
    def test_reference_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_root(td)
            self.assertFalse((root / 'v57/reference.json').exists())
            out = root / 'out'
            out.mkdir()
            tokens, objs = associate(root, out, False)          # no reference file anywhere
            before = digest_tree(out)
            dump(root / 'v57/reference.json', {TOKEN: []})
            score(root, out, tokens, objs, lambda *_: np.array([1, 1, 2, 1, 0, 0]))
            after = digest_tree(out)
            self.assertEqual({k: v for k, v in after.items() if k in before}, before)

    def test_camera_set_mismatch(self):
        cams = sorted(CAMS)
        cams[5] = cams[0]
        with tempfile.TemporaryDirectory() as td:
            root = make_root(td, cameras=cams)
            (root / 'out').mkdir()
            with self.assertRaises(ValueError):
                associate(root, root / 'out', False)

    def test_image_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_root(td)
            (root / 'v57/pilot/images/4.jpg').write_bytes(b'changed')
            (root / 'out').mkdir()
            with self.assertRaises(ValueError):
                associate(root, root / 'out', False)

    def test_size_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_root(td, size=(12, 6))
            (root / 'out').mkdir()
            with self.assertRaises(ValueError):
                associate(root, root / 'out', False)

    def test_pixel_floor_at_edges(self):
        mask = np.zeros((6, 10), bool)
        mask[5, 9] = mask[0, 0] = True
        uv = np.array([[9.999, 5.999], [0.0, 0.0], [8.999, 5.999]])
        inside, member, _, _ = select(uv, np.ones(3), [0, 0, 10, 6], mask, 1)
        self.assertEqual(inside.tolist(), [True, True, True])
        self.assertEqual(member.tolist(), [True, True, False])

    def test_conflict_counts_for_neither_class(self):
        flags = np.array([3, 1, 2, 0], np.uint8)
        truth = np.array([1, 1, 2, 0], np.uint8)
        seen = np.ones(4, bool)
        self.assertEqual(count(flags, truth, seen, 1), dict(selected=1, reference=2, matched=1,
                                                             precision=1.0, recall=.5, f1=2 / 3))
        self.assertEqual(count(flags, truth, seen, 2)['selected'], 1)


class ReviewChecks(unittest.TestCase):
    def test_regions_and_reasons_follow_select(self):
        rng = np.random.default_rng(0)
        for trial in range(200):
            n = int(rng.integers(0, 40))
            uv = rng.uniform(0, [40, 30], size=(n, 2))
            z = rng.uniform(1, 30, n)
            x, y = rng.uniform(0, 20), rng.uniform(0, 15)
            b = [x, y, x + rng.uniform(1, 20), y + rng.uniform(1, 15)]
            mask = rng.random((30, 40)) < .5
            cls = int(rng.integers(1, 3))
            a, m, c, d = select(uv, z, b, mask, cls)
            inside, member, core = R.regions(uv, b, mask)
            self.assertTrue(np.array_equal(a, inside) and np.array_equal(m, member))
            for region, chosen in ((member, c), (inside, d)):
                why = R.reason(region, core, chosen)
                self.assertEqual(why == '', bool(chosen.any()))
                if (region & core).sum() < 3:
                    self.assertEqual(why, 'abstain' if region.any() else 'no_points')

    def test_membership_matches_fusion57_reference(self):
        rng = np.random.default_rng(1)
        pts = rng.uniform(-12, 12, size=(4000, 3))
        pts[:, 2] = rng.uniform(-1, 2, 4000)
        pts[:20] = [-6, -6, 0.8] + rng.uniform(-.3, .3, size=(20, 3))   # inside the pedestrian
        pts[20:40] = [8, 8, 0.5] + rng.uniform(-.25, .25, size=(20, 3))  # inside the bicycle
        ann = [box('vehicle.trailer', (5, 0, 0.5), (2.5, 8, 3)),        # listed first, overlaps the truck
               box('vehicle.truck', (1.5, 0, 0.5), (2.5, 4, 3)),
               box('vehicle.car', (-6, 5, 0.5), (2, 4.5, 1.6), yaw=.7),
               box('human.pedestrian.adult', (-6, -6, 0.8), (.7, .7, 1.8)),
               box('vehicle.bicycle', (8, 8, 0.5), (.6, 1.8, 1.4))]
        T = np.eye(4)
        first, scored, members, flags, multi = R.membership(pts, T, ann)
        self.assertTrue(np.array_equal(flags, reference(pts, T, ann)))
        overlap = members[0] & members[1]
        self.assertGreater(overlap.sum(), 0)
        self.assertEqual(multi, int(overlap.sum()))
        self.assertTrue((first[overlap] == 0).all())                    # pre-registered: first box
        self.assertTrue((scored[overlap] == 1).all())                   # sensitivity: scored class first
        self.assertTrue((flags[members[0] & ~members[1]] == 0).all())   # trailer points are background
        self.assertTrue(members[3][:20].all() and (flags[members[3]] == 2).all())
        self.assertTrue(members[4][20:40].all() and (flags[members[4]] == 0).all())  # bicycles are not scored

    def test_judge_outcomes(self):
        classes = [1, 0, 2, 1]
        flags = np.array([1, 1, 0, 2, 0, 0, 1, 1], np.uint8)
        first = np.array([0, 0, 1, 2, -1, -1, 3, 3])
        j = lambda ids, cls=1: R.judge(np.array(ids, int), first, flags, cls, classes)
        self.assertEqual(j([])['outcome'], 'empty')
        self.assertEqual(j([0, 1, 4])['outcome'], 'correct')
        self.assertEqual(j([2, 2, 0])['outcome'], 'excluded')
        self.assertEqual(j([3, 3, 0])['outcome'], 'wrong_class')
        self.assertEqual(j([0, 4, 5])['outcome'], 'mixed')
        self.assertEqual(j([4, 5])['outcome'], 'mixed')
        tie = j([0, 6])
        self.assertEqual((tie['dominant'], tie['outcome']), (0, 'correct'))   # ties go to the lower box index
        self.assertAlmostEqual(j([0, 1, 4])['purity'], 2 / 3)

    def test_evidence_uses_same_class_boxes_only(self):
        members = [np.array([1, 1, 1, 1, 0], bool), np.array([0, 1, 1, 1, 1], bool)]
        self.assertEqual(R.evidence(np.array([0, 1, 2, 3, 4]), members, [2, 1], 1), (4, 1))
        self.assertEqual(R.evidence(np.array([0, 1, 2, 3, 4]), members, [2, 1], 2), (4, 0))
        self.assertEqual(R.evidence(np.array([], int), members, [2, 1], 1), (0, -1))

    def test_height_bins(self):
        self.assertEqual([R.height_bin(h) for h in (0, 49.9, 50, 99.9, 100, 199.9, 200, 900)],
                         ['0-50', '0-50', '50-100', '50-100', '100-200', '100-200', '200+', '200+'])

    def test_bootstrap_is_paired_and_seeded(self):
        rng = np.random.default_rng(2)
        table = {a: rng.integers(5, 50, size=(12, 3)).astype(float) for a in R.ALL_ARMS}
        for a in R.ALL_ARMS:
            table[a][:, 2] = np.minimum(table[a][:, 2], table[a][:, :2].min(1))
        same = {a: table['A_box'].copy() for a in R.ALL_ARMS}
        rates = {a: np.c_[np.arange(12) % 3, np.full(12, 3.0)] for a in R.ALL_ARMS}
        out = R.bootstrap(same, rates, rates, draws=500)
        self.assertTrue(all(r['estimate'] == 0 and r['lo'] == 0 and r['hi'] == 0 for r in out))
        x, y = R.bootstrap(table, rates, rates, draws=500), R.bootstrap(table, rates, rates, draws=500)
        self.assertEqual(x, y)
        self.assertEqual(len(x), len(R.CONTRASTS) + 2)

    def test_end_to_end_and_run_check(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_root(td)
            out = root / 'out'
            out.mkdir()
            associate(root, out, False)
            # the review fixes selections without any reference file
            self.assertFalse((root / 'v57/reference.json').exists())
            objects, views, tokens = R.selections(root, strict=False)
            script = Path(R.__file__).with_name('associate44b.py')
            self.assertEqual(R.verify_run(root, out, objects, script), 3)
            seg = [o for o in objects if o['source'] == 'segment']
            det = [o for o in objects if o['source'] == 'detect']
            for s, d in zip(seg, det):        # identical boxes: E equals A and F equals D
                self.assertTrue(np.array_equal(s['sets']['A_box'], d['sets']['E_det_box']))
                self.assertTrue(np.array_equal(s['sets']['D_box_depth'], d['sets']['F_det_box_depth']))
            with np.load(out / 'links.npz') as f:
                ids, off = f['ids'].copy(), f['offsets']
            ids[0] = 5
            np.savez_compressed(out / 'links.npz', ids=ids, offsets=off)
            with self.assertRaises(ValueError):
                R.verify_run(root, out, objects, script)
            dump(root / 'v57/reference.json', {TOKEN: [box('vehicle.car', (0, 0, 0), (1, 1, 1))]})
            pts, inst, objs, multi, truth = R.score(root, objects, views, tokens, reference)
            self.assertEqual(len(inst), 3 * 4 + 3 * 2)
            self.assertEqual({r['arm'] for r in pts}, set(R.ALL_ARMS))
            car = [r for r in inst if r['label'] == 'vehicle' and r['arm'] == 'A_box']
            self.assertTrue(all(r['outcome'] == 'correct' for r in car))   # all points sit at the origin


if __name__ == '__main__':
    unittest.main()
