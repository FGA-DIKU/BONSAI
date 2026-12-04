from pathlib import Path

import polars as pl
import torch
from lightning.pytorch.callbacks import BasePredictionWriter


class PredictionWriter(BasePredictionWriter):
    """Writes each device's predictions to its own Parquet file, so multi-GPU runs don't overwrite each other."""

    def __init__(self, output_dir: Path):
        super().__init__(write_interval="epoch")
        self.output_dir = Path(output_dir)

    def write_on_epoch_end(self, trainer, pl_module, predictions, batch_indices):
        if not predictions:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        columns = {
            key: torch.cat([batch[key] for batch in predictions]).cpu().numpy()
            for key in predictions[0]
        }
        pl.DataFrame(columns).write_parquet(
            self.output_dir / f"predictions_rank{trainer.global_rank}.parquet"
        )
