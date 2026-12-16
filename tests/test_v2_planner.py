import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.models.v2_planner import (ROUTE_FLAG, RegressionPlanner, batch, batches, displacement, resident, take,
                                   token_count)


def synthetic(n=32, k=6, m=10, segments=40, seed=0):
    rng = np.random.default_rng(seed)
    table = SimpleNamespace(points=rng.uniform(-50, 50, (segments, 10, 2)), heading=rng.uniform(-3, 3, (segments, 10)))
    used_agents = rng.random((n, k)) < .6
    used_lanes = rng.random((n, m)) < .7
    seg = np.where(used_lanes, rng.integers(0, segments, (n, m)), -1).astype(np.int32)
    speed = rng.uniform(0, 12, n).astype(np.float32)
    samples = dict(
        ego=rng.normal(size=(n, 5, 4)).astype(np.float32), times=np.tile(np.float32([-2, -1.5, -1, -.5, 0]), (n, 1)),
        speed=speed, agents=(rng.normal(size=(n, k, 5, 7))*used_agents[..., None, None]).astype(np.float32),
        agent_mask=used_agents, segments=seg, lane_flags=rng.integers(0, 2, (n, m, 4)).astype(np.uint8),
        pose=rng.uniform(-10, 10, (n, 3)),
        target=np.stack([speed[:, None]*.5*np.arange(1, 7), np.zeros((n, 6))], -1).astype(np.float32))
    return samples, table


class Batches(unittest.TestCase):
    def test_route_free_variant_and_masks(self):
        samples, table = synthetic()
        rows = np.arange(8)
        with_route, without = batch(samples, rows, table, trim=False), batch(samples, rows, table, route=False, trim=False)
        self.assertEqual(tuple(with_route["lanes"].shape), (8, 10, 10, 4))
        self.assertTrue(torch.equal(with_route["lane_mask"], torch.from_numpy(samples["segments"][rows] >= 0)))
        self.assertEqual(float(without["lane_flags"][..., ROUTE_FLAG].abs().sum()), 0.)
        self.assertTrue(torch.equal(with_route["lane_flags"][..., :ROUTE_FLAG], without["lane_flags"][..., :ROUTE_FLAG]))

    def test_resident_tensors_give_the_same_batches(self):
        samples, table = synthetic(n=50, k=9, m=14)
        samples["agent_mask"][:, 6:] = False
        samples["segments"][:, 11:] = -1
        tensors = resident(samples, table, route=False, chunk=16)
        rows = np.array([3, 17, 41, 8])
        b, target = take(tensors, torch.as_tensor(rows))
        expected = batch(samples, rows, table, route=False)
        self.assertEqual(set(b), set(expected))
        for k in b:
            self.assertTrue(torch.equal(b[k], expected[k]), k)
        self.assertTrue(torch.equal(target, torch.from_numpy(samples["target"][rows])))

    def test_batches_cover_every_row_once(self):
        samples, _ = synthetic(n=100)
        rows = np.concatenate(batches(np.random.default_rng(0), token_count(samples), 8, chunk=4))
        self.assertEqual(sorted(rows.tolist()), list(range(100)))


class Planner(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = RegressionPlanner(width=32, layers=2, heads=4).eval()
        self.samples, self.table = synthetic()
        self.b = batch(self.samples, np.arange(16), self.table)

    def test_shape(self):
        self.assertEqual(tuple(self.model(self.b).shape), (16, 6, 2))

    def test_empty_slots_are_ignored(self):
        other = {k: v.clone() for k, v in self.b.items()}
        other["agents"][~other["agent_mask"]] = 99.
        other["lanes"][~other["lane_mask"]] = -99.
        other["lane_flags"][~other["lane_mask"]] = 1.
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.b), self.model(other))

    def test_trimming_keeps_the_output(self):
        samples, table = synthetic(k=12, m=30)
        samples["agent_mask"][:, 7:] = False
        samples["segments"][:, 20:] = -1
        rows = np.arange(16)
        trimmed, full = batch(samples, rows, table), batch(samples, rows, table, trim=False)
        self.assertEqual(trimmed["agents"].shape[1], 7)
        self.assertEqual(trimmed["lanes"].shape[1], 20)
        with torch.no_grad():
            torch.testing.assert_close(self.model(trimmed), self.model(full))

    def test_slot_order_does_not_matter(self):
        order = torch.randperm(self.b["agents"].shape[1])
        lanes = torch.randperm(self.b["lanes"].shape[1])
        other = dict(self.b, agents=self.b["agents"][:, order], agent_mask=self.b["agent_mask"][:, order],
                     lanes=self.b["lanes"][:, lanes], lane_flags=self.b["lane_flags"][:, lanes],
                     lane_mask=self.b["lane_mask"][:, lanes])
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.b), self.model(other), atol=1e-5, rtol=1e-5)

    def test_learns_a_small_set(self):
        torch.manual_seed(1)
        model = RegressionPlanner(width=32, layers=1, heads=4, dropout=0.)
        b = batch(self.samples, np.arange(32), self.table)
        target = torch.from_numpy(self.samples["target"])
        optimiser = torch.optim.Adam(model.parameters(), 3e-3)
        first = None
        for _ in range(300):
            ade, _ = displacement(model(b), target)
            loss = ade.mean()
            first = first if first is not None else loss.item()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        self.assertLess(loss.item(), .2*first)


if __name__ == "__main__":
    unittest.main()
