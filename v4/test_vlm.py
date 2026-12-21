from pathlib import Path
import json
import tempfile
import unittest

from PIL import Image
from v4.vlm import digest, parse, run, FIELDS


class Contract(unittest.TestCase):
    def setUp(self):
        self.valid = dict.fromkeys(FIELDS,'uncertain')
        self.valid['evidence'] = 'Road partially obscured.'

    def test_output(self):
        raw = json.dumps(self.valid)
        self.assertEqual(parse('```json\n'+raw+'\n```'),self.valid)
        for value in ['{}',raw+'extra',raw[:-1]+',"vehicle":"visible"}',
                      json.dumps(dict(self.valid,vehicle='yes')),json.dumps(dict(self.valid,evidence=''))]:
            with self.assertRaises(ValueError):
                parse(value)

    def test_resume_and_reject(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'images').mkdir()
            path = root/'images/a.jpg'
            Image.new('RGB',(5,5)).save(path)
            tasks = [dict(image='images/a.jpg',sha256=digest(path.read_bytes()),frame=1,camera='CAM_FRONT')]
            calls = []
            def load(*args):
                def predict(im):
                    calls.append(im.size)
                    return json.dumps(self.valid)
                return predict,'stub'
            for _ in range(2):
                run(root,tasks,'test','cpu',loader=load)
            self.assertEqual(calls,[(5,5)])
            with self.assertRaises(ValueError):
                run(root,tasks,'bad','cpu',loader=lambda *_:(lambda im:'bad','stub'))
            self.assertEqual(len(list((root/'predictions').glob('*.invalid'))),1)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                run(root,tasks,'test','cpu',loader=load)
