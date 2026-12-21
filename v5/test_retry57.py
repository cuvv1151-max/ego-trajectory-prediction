from v5.retry57 import normalize
import unittest


class RetryTests(unittest.TestCase):
    def test_multiple(self):
        raw = '[{"label":"truck","bbox_2d":[1,2,3,4],"bbox_2d":[5,6,7,8],"label":"truck"}]'
        self.assertEqual([b['bbox_2d'] for b in normalize(raw)],[[1,2,3,4],[5,6,7,8]])

    def test_conflict(self):
        for raw in ['[{"label":"vehicle","bbox_2d":[1,2,3,4],"label":"pedestrian"}]',
                    '[{"label":"vehicle"}]','[[0,1,2,3,1001]]','[[0,1,2,3,4,5]]','[']:
            with self.assertRaises(ValueError):
                normalize(raw,True)

    def test_retry(self):
        self.assertEqual(normalize('[[1,20,40,50,60]]',True)[0]['label'],'pedestrian')
        self.assertEqual(normalize('[]'),[])

    def test_native_gate(self):
        from v5.native57 import gate
        self.assertFalse(gate(3,3))
        self.assertFalse(gate(5,0))
        self.assertTrue(gate(4,1))
        with self.assertRaises(ValueError):
            normalize('[{"label":"vehicle","bbox_3d":[1,2,3,4,5,6,7,8,9]}]')

    def test_truncated_diagnostic(self):
        from v5.prefix57 import prefix
        b = '{"label":"vehicle","bbox_2d":[1,2,3,4]}'
        self.assertEqual(prefix('['+(b+',')*4+'{"bbox'),normalize('['+b+']'))
        self.assertEqual(prefix('['+(b+',')*3+'{'),[])
        self.assertEqual(prefix('['+(b+',')*4+b+']'),[])
        self.assertEqual(prefix('['+(b.replace('2d','3d')+',')*4+'{'),[])
