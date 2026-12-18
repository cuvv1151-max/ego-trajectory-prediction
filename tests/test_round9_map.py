import sqlite3
import unittest
from contextlib import closing

from tools import round9_map as m


class VegasReaderTests(unittest.TestCase):
    def test_projection_is_local(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("create table meta(key, value)")
            db.executemany("insert into meta values (?,?)",
                           [("projectedCoordSystem", "epsg:32611"), ("geographicCoordSystem", "epsg:4326")])
            self.assertEqual(m.vegas_zone(db), 11)
            db.execute("update meta set value='epsg:32619' where key='projectedCoordSystem'")
            self.assertEqual(m.hdmap.map_zone(db), 19)
            with self.assertRaises(ValueError):
                m.vegas_zone(db)

    def test_ambiguous_stops(self):
        for values in ([], [None], ["1", None], ["1", "2"], ["63682,63788"]):
            self.assertIsNone(m.shared_stop(values))
        self.assertEqual(m.shared_stop(["123", "123"]), "123")

    def test_frozen_globals_unchanged(self):
        self.assertIs(m.hdmap.read_map.__globals__["map_zone"], m.hdmap.map_zone)
        self.assertIs(m.read_map.__globals__["map_zone"], m.vegas_zone)
        self.assertIs(m.signals.SignalContext.__init__.__globals__["read_stops"], m.signals.read_stops)
        self.assertIs(m.VegasSignalContext.__init__.__globals__["read_stops"], m.read_stops)
