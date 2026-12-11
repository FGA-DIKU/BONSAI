import unittest

import torch

from bonsai.functional.pooling import pool_hidden_states


class TestPooling(unittest.TestCase):
    def setUp(self):
        # Two subjects, the second right-padded after two tokens
        self.hidden = torch.tensor([[[1.0], [2.0], [3.0]], [[4.0], [6.0], [100.0]]])
        self.mask = torch.tensor([[True, True, True], [True, True, False]])

    def test_mean_ignores_padding(self):
        pooled = pool_hidden_states(self.hidden, self.mask, "mean")
        self.assertEqual(pooled.flatten().tolist(), [2.0, 5.0])

    def test_last_takes_last_valid_token(self):
        pooled = pool_hidden_states(self.hidden, self.mask, "last")
        self.assertEqual(pooled.flatten().tolist(), [3.0, 6.0])

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            pool_hidden_states(self.hidden, self.mask, "max")

    def test_empty_subject(self):
        self.mask[1] = False
        for mode in ("mean", "last"):
            with self.assertRaises(ValueError):
                pool_hidden_states(self.hidden, self.mask, mode)
