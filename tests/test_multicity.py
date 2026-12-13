import unittest
from experiments.multicity_split import assign
from experiments.multicity_train import city_weights, METHODS
from experiments.multicity_report import choose


class MultiCityTest(unittest.TestCase):
    def test_partition(self):
        names = [str(i) for i in range(200)]
        plan = assign(names)
        self.assertEqual(plan, assign(reversed(names)))
        self.assertEqual(sorted(sum(plan.values(),[])),sorted(names))
        self.assertEqual(len(plan["dev"]),30)
        self.assertEqual(len(plan["test0"])+len(plan["test1"]),50)
        with self.assertRaises(ValueError):
            assign(names[:-1])

    def test_schedule(self):
        for mode in METHODS:
            self.assertTrue(all(sum(city_weights(mode,i))==1 for i in range(100)))
        self.assertEqual(city_weights("finetune",49),(1.,0.))
        self.assertEqual(city_weights("finetune",50),(0.,1.))
        self.assertEqual(city_weights("joint",99),(.5,.5))

    def test_choice(self):
        scores = {m:dict(all=1.,slowing=2.) for m in ("student",*METHODS)}
        self.assertEqual(choose(scores),"student")
        scores["joint"] = dict(all=1.1,slowing=1.)
        scores["finetune"] = dict(all=1.,slowing=1.5)
        self.assertEqual(choose(scores),"finetune")
        scores["pittsburgh"] = dict(all=.98,slowing=1.4)
        self.assertEqual(choose(scores),"pittsburgh")


    def test_frozen_checkpoints(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from experiments import multicity_eval as evaluation
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = root/"choice.json"
            lock.write_text(json.dumps({"split":"original","weights":{"a":"hash"}}))
            with patch.object(evaluation,"ROOT",root), patch.object(evaluation,"digest",return_value="original"), patch.object(evaluation,"hashes",return_value={"a":"hash"}) as hashes:
                self.assertEqual(evaluation.check_choice()["split"],"original")
                hashes.return_value = {"a":"changed"}
                with self.assertRaises(AssertionError):
                    evaluation.check_choice()

    def test_replay_subset_alignment(self):
        import numpy as np
        from experiments.train_ppo import sample
        counts = np.arange(65*3)%4
        offsets = np.r_[0,counts.cumsum()]
        boxes = np.arange(offsets[-1])[:,None]
        data = dict(poses=np.arange(3),times=np.arange(3),boxes=boxes,offsets=offsets)
        subset = sample(data,np.array([0,2]))
        np.testing.assert_array_equal(subset["poses"],[0,2])
        for i in range(130):
            source = i if i<65 else i+65
            begin,end = subset["offsets"][i:i+2]
            np.testing.assert_array_equal(subset["boxes"][begin:end],boxes[offsets[source]:offsets[source+1]])
