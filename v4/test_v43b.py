import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from v4.v43b import (SCHEMA, FIELDS, YES, NO, UNSURE, digest, manifest, evaluate,
                     metrics, validate, uid, load_predictions)
from v4.vlm import run


class Evaluation(unittest.TestCase):
    def test_metrics(self):
        pairs = [(YES,YES),(YES,NO),(NO,NO),(NO,YES),(YES,UNSURE),
                 (NO,'missing'),(NO,'invalid'),(UNSURE,UNSURE),('',YES)]
        m = metrics([dict(human=h,model=p) for h,p in pairs])
        self.assertEqual(m['known'],7)
        self.assertEqual(m['coverage'],4/7)
        self.assertEqual(m['correct_over_known'],2/7)
        self.assertEqual(m['agreement_3way'],3/6)
        for k in ['f1_decided','precision','recall_decided','accuracy_decided']:
            self.assertEqual(m[k],0.5)
        self.assertEqual(m['unlabeled'],1)
        self.assertEqual(m['abstained'],1)

    def test_no_labels(self):
        m = metrics([dict(human='',model=YES)])
        for k in ['accuracy_decided','coverage','correct_over_known','agreement_3way','f1_decided']:
            self.assertIsNone(m[k])

    def test_invalid_reference(self):
        task = dict(token='1',camera='front')
        labels = dict(schema=SCHEMA,dataset='key',answers={uid(task):{'vehicle':'maybe'}})
        with self.assertRaises(ValueError):
            validate(labels,[task],'key')
        labels['answers'][uid(task)] = {}
        with self.assertRaises(ValueError):
            validate(labels,[task],'wrong')

    def test_inference_contract(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'images').mkdir()
            path = root/'images/demo.jpg'
            Image.new('RGB',(10,10)).save(path)
            tasks = [dict(token=str(i),camera='CAM_FRONT',frame=i,image='images/demo.jpg',
                          sha256=digest(path.read_bytes())) for i in [1,2]]
            (root/'tasks.json').write_text(json.dumps(tasks))
            tasks,key = manifest(root)
            labels = root/'labels.json'
            labels.write_text(json.dumps(dict(schema=SCHEMA,dataset=key,
                answers={uid(t):dict.fromkeys(FIELDS,YES) for t in tasks})))
            raw = json.dumps(dict(dict.fromkeys(FIELDS,YES),evidence='synthetic'))
            def mock(*args):
                return lambda image:raw,'fixture'
            run(root,tasks[:1],'mock','cpu',loader=mock)
            folder = root/'predictions'
            out = root/'scores'
            result = evaluate(root,out,labels,folder)
            self.assertFalse(result['complete'])
            self.assertEqual(result['overall']['correct_over_known'],.5)
            run(root,tasks[1:],'mock','cpu',loader=mock)
            self.assertTrue(evaluate(root,out,labels,folder)['complete'])
            p = next(folder.glob('*.json'))
            data = json.loads(p.read_text())
            data['settings']['device']='other'
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_predictions(folder,tasks)
            data['input']['sha256']='wrong'
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_predictions(folder,tasks)
