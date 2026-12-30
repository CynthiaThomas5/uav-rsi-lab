"""Small checks with known answers, no network or dataset required."""

import unittest

import numpy as np

from dataset import split_groups
from tracker import (
    DEPTH,
    advance,
    choose,
    feedback,
    init_model,
    jitter,
    loss_grad,
    play,
    start,
)
from train import digest, update


def toy():
    # Tracking with two branches: moving right or staying near the last observation.
    pos = lambda x: [x, 0.5, 0.05, 0.05]
    init = np.array([[pos(0.1), pos(0.15), pos(0.20)] for _ in range(2)])
    boxes = np.array([[[pos(0.2), pos(0.25 + 0.05 * t)] for t in range(DEPTH)]] * 2)
    gold = np.array([[0] * DEPTH, [1] * DEPTH])
    return {"init": init, "boxes": boxes, "gold": gold}


class TestLoop(unittest.TestCase):
    def test_toy_nearest(self):
        data = toy()
        self.assertEqual(play(data, 0)[0].sum(1).tolist(), [0, 6])
        self.assertEqual(play(data, 3)[0].sum(1).tolist(), [6, 0])

    def test_single_step_identity(self):
        d = toy()
        _, q, _ = feedback(d, 0, 3, 1)
        np.testing.assert_array_equal(q[:2][:, [0, 3]], [[0, 1], [1, 0]])
        np.testing.assert_array_equal(q, feedback(d, 0, 0, 1)[1])

    def test_rollout_greedy_and_recurrence(self):
        # The return for the action actually taken equals truncated future hit rate.
        d = toy()
        d["gold"][:, 2:4] = 1 - d["gold"][:, 2:4]
        hits, _ = play(d, 0)
        _, q, actions = feedback(d, 0, 0)
        got = q[np.arange(len(q)), actions.T.ravel()].reshape(DEPTH, 2)
        for i in range(DEPTH):
            np.testing.assert_allclose(got[i], hits[:, i : i + 3].mean(1))

    def test_gold_does_not_steer_actor(self):
        d = toy()
        p = init_model(43)
        x, q, a = feedback(d, p, p)
        dx, dq, da = feedback(dict(d, gold=1 - d["gold"]), p, p)
        np.testing.assert_array_equal(x, dx)
        np.testing.assert_array_equal(a, da)
        self.assertTrue(np.any(q != dq))

    def test_first_action_causal(self):
        d = toy()
        p = init_model(7)
        p[4][:] = np.random.default_rng(5).normal(size=p[4].shape)
        a = play(d, p)[1]
        d["boxes"][:, :, :, :2] = 0.98
        np.testing.assert_array_equal(a[:, 0], play(d, p)[1][:, 0])

    def test_padding(self):
        d = toy()
        x = start(d["init"])
        b = np.pad(d["boxes"][:, 0], ((0, 0), (0, 1), (0, 0)))
        b[:, 2, :2] = [0.2, 0.5]
        b[:, 0, 0] = 0.19
        self.assertEqual(advance(x, choose(x, 3), b)[1].tolist(), [0, 0])

    def test_gradient(self):
        rng = np.random.default_rng(0)
        p = init_model(4)
        p[-2][:] = 0.1 * rng.normal(size=p[-2].shape)
        x = rng.normal(size=(9, 12))
        y = rng.random((9, 4))
        _, g = loss_grad(p, x, y)
        for a, d in zip(p, g):
            direction = rng.normal(size=a.shape)
            before = a.copy()
            a[:] = before + direction * 1e-6
            plus = loss_grad(p, x, y)[0]
            a[:] = before - direction * 1e-6
            minus = loss_grad(p, x, y)[0]
            a[:] = before
            self.assertAlmostEqual(
                float((plus - minus) / 2e-6), float((direction * d).sum()), places=7
            )

    def test_reject_preserves_parent(self):
        d = toy()
        model = init_model(7)
        old = digest(model)
        kept, proposed, row = update(model, model, d, d, "full", 7, 1)
        # Identical observations with complementary gold mean a tie for any policy.
        self.assertEqual(row["accepted"], 0)
        self.assertEqual(digest(kept), old)
        self.assertIsNot(proposed, model)

    def test_split(self):
        groups = [f"uav{i:07d}" for i in range(1, 80)] + ["M1001"]
        s = split_groups(groups)
        self.assertIn("uav0000073", s["test"])
        self.assertEqual(s["transfer"], ["M1001"])
        self.assertEqual(sorted(g for split in s.values() for g in split), sorted(groups))

    def test_noise_repeatable_and_independent_of_gold(self):
        a = toy()
        b = jitter(a, 0.10, 33)
        np.testing.assert_array_equal(b["boxes"], jitter(a, 0.10, 33)["boxes"])
        np.testing.assert_array_equal(a["gold"], b["gold"])
        self.assertFalse(np.array_equal(a["init"], b["init"]))


if __name__ == "__main__":
    unittest.main()
