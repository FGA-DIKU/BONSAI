import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import torch

from bonsai.modules.callbacks.PredictionWriter import PredictionWriter


class TestPredictionWriter(unittest.TestCase):
    def test_writes_one_file_per_rank(self):
        batches = [
            {"subject_id": torch.tensor([1, 2]), "embedding": torch.ones(2, 4)},
            {"subject_id": torch.tensor([3]), "embedding": torch.zeros(1, 4)},
        ]
        with tempfile.TemporaryDirectory() as output_dir:
            writer = PredictionWriter(output_dir)
            writer.write_on_epoch_end(
                SimpleNamespace(global_rank=1), None, batches, None
            )

            written = pl.read_parquet(Path(output_dir) / "predictions_rank1.parquet")
            self.assertEqual(written["subject_id"].to_list(), [1, 2, 3])
            self.assertEqual(
                written["embedding"].to_list(), [[1.0] * 4, [1.0] * 4, [0.0] * 4]
            )
