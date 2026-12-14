import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import yaml

from experiments.singapore_freeze import CONFIG, PUBLIC, KEYS, add_partition, choose, locked, parent
from src.features.hdmap import map_zone


class SingaporeFreezeTests(unittest.TestCase):
    def test_protocol_matches_public_lock(self):
        cfg = yaml.safe_load(CONFIG.read_text())
        self.assertEqual(cfg, json.loads(PUBLIC.read_text())["protocol"])

    def test_segmented_drive_and_reserve(self):
        names = [f"cache/2021.10.05.07.10.04_veh-{n}_01442_01802.db" for n in range(4)]
        names.append("cache/2021.10.05.07.10.04_veh-0_01700_02000.db")
        excluded = {"2021.10.05.07.10.04_veh-0"}
        self.assertEqual(parent(names[0]), next(iter(excluded)))
        cfg = dict(test_drives=2, selection_salt="singapore-v1")
        selected, reserve = choose(names, excluded, cfg)
        self.assertEqual((selected, reserve), choose(names[::-1], excluded, cfg))
        self.assertEqual((len(selected), len(reserve)), (2, 1))
        self.assertTrue(set(selected+reserve).isdisjoint(excluded))
        self.assertTrue(set(selected).isdisjoint(reserve))
        with self.assertRaises(ValueError):
            choose(names, excluded, dict(cfg, test_drives=4))
        with self.assertRaises(ValueError):
            choose(names+names, excluded, cfg)

    def test_independent_identifiers_required(self):
        for key in KEYS:
            seen = {k:{"prior"} for k in KEYS}
            data = {k:["fresh"] for k in KEYS}
            data[key] = ["prior"]
            with self.assertRaisesRegex(ValueError, key):
                add_partition(seen, data)
            self.assertTrue(all(v == {"prior"} for v in seen.values()))

    def test_drift_cannot_replace_existing_lock(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"lock.json"
            locked(p, {"seed": 17}, True)
            with self.assertRaises(ValueError):
                locked(p, {"seed": 37}, True)
            locked(p, {"seed": 17}, False)

    def test_singapore_zone(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("create table meta(key, value)")
        db.execute("insert into meta values ('projectedCoordSystem','epsg:32648')")
        self.assertEqual(map_zone(db), 48)

