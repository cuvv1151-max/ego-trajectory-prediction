import unittest
try:
    import yaml
except ImportError:
    raise unittest.SkipTest("Requires PyYAML")
from experiments.pittsburgh import parent, split


class PittsburghTests(unittest.TestCase):
    def test_parent_lock(self):
        names = [f"2021.08.17.15.02.08_veh-{i:02d}_{j:05d}_01000"
                 for i in range(11) for j in range(2)]
        excluded = {parent(names[0])}
        result = split(names,excluded)
        self.assertEqual(result,split(names[::-1],excluded))
        self.assertEqual(result[parent(names[1])],"excluded")
        self.assertEqual(list(result.values()).count("external"),2)
        self.assertEqual(len(result),11)

    def test_reserve_only(self):
        from experiments.prepare_joint import assign
        from collections import Counter
        plan = {str(i): "reserve" for i in range(161)}
        plan.update(old="external", mini="excluded")
        result = assign(plan)
        self.assertEqual(result,assign(dict(reversed(list(plan.items())))))
        self.assertEqual(set(result),set(plan)-{"old","mini"})
        self.assertEqual(Counter(result.values()),dict(train=112,dev=17,test=32))
