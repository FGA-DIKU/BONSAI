from typing import Dict, Literal, Optional

import lightning as L
import polars as pl
import torch
from lightning.pytorch.overrides.distributed import UnrepeatedDistributedSampler
from torch.utils.data import DataLoader

from bonsai.functional.collate import dynamic_padding
from bonsai.functional.sampling import get_sampler
from bonsai.functional.subject_data import filter_subject_data
from bonsai.modules.datasets.FinetuneDataset import FinetuneDataset


class FinetuneDataModule(L.LightningDataModule):
    def __init__(
        self,
        path_train_data: str,
        path_val_data: str,
        path_population: str,
        batch_size: int,
        num_workers: int,
        predict_token_id: int,
        max_len: int,
        train_outcomes: Dict[int, dict],
        val_outcomes: Dict[int, dict],
        train_sampler_weight_fn: Optional[callable] = None,
        path_test_data: Optional[str] = None,
        test_outcomes: Optional[Dict[int, dict]] = None,
        path_predict_data: Optional[str] = None,
        predict_outcomes: Optional[Dict[int, dict]] = None,
    ):
        super().__init__()
        self.path_train_data = path_train_data
        self.path_val_data = path_val_data
        self.path_test_data = path_test_data
        self.path_predict_data = path_predict_data
        self.population = pl.read_csv(path_population)

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.predict_token_id = predict_token_id
        self.max_len = max_len

        self.train_outcomes = train_outcomes
        self.val_outcomes = val_outcomes
        self.test_outcomes = test_outcomes
        self.predict_outcomes = predict_outcomes
        self.train_sampler_weight_fn = train_sampler_weight_fn

    def setup(self, stage: Literal["fit", "test", "predict"]):
        if stage == "fit":
            self.setup_fit()
        elif stage == "test":
            self.test_dataset = self.eval_dataset(
                self.path_test_data, self.test_outcomes
            )
        elif stage == "predict":
            self.predict_dataset = self.eval_dataset(
                self.path_predict_data, self.predict_outcomes
            )

    def setup_fit(self):
        train_data = torch.load(self.path_train_data)
        val_data = torch.load(self.path_val_data)

        train_data = [
            sub for sub in train_data if sub["subject_id"] in self.train_outcomes
        ]
        val_data = [sub for sub in val_data if sub["subject_id"] in self.val_outcomes]

        population_subject_ids = self.population["subject_id"].to_list()
        train_data = filter_subject_data(train_data, population_subject_ids)
        val_data = filter_subject_data(val_data, population_subject_ids)

        # !!! Assumes background tokens ALWAYS exists AND same for all people !!!
        background_length = (train_data[0]["segment"] == 1).sum()

        self.train_dataset = FinetuneDataset(
            train_data,
            outcomes=self.train_outcomes,
            predict_token_id=self.predict_token_id,
            background_length=background_length,
            max_len=self.max_len,
        )
        self.val_dataset = FinetuneDataset(
            val_data,
            outcomes=self.val_outcomes,
            predict_token_id=self.predict_token_id,
            background_length=background_length,
            max_len=self.max_len,
        )

        self.train_sampler = (
            get_sampler(
                weight_fn=self.train_sampler_weight_fn,
                labels=[
                    self.train_outcomes[s["subject_id"]]["label"] for s in train_data
                ],
            )
            if self.train_sampler_weight_fn is not None
            else None
        )

    def eval_dataset(self, path_data: Optional[str], outcomes: Dict[int, dict]):
        if path_data is None:
            raise ValueError("No data path set for this stage.")
        data = torch.load(path_data)
        data = [sub for sub in data if sub["subject_id"] in outcomes]
        data = filter_subject_data(data, self.population["subject_id"].to_list())
        return FinetuneDataset(
            data,
            outcomes=outcomes,
            predict_token_id=self.predict_token_id,
            background_length=(data[0]["segment"] == 1).sum(),
            max_len=self.max_len,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            shuffle=True if self.train_sampler is None else False,
            drop_last=True,
            collate_fn=dynamic_padding,
            sampler=self.train_sampler,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
            shuffle=False,
            collate_fn=dynamic_padding,
        )

    def test_dataloader(self):
        sampler = None
        if torch.distributed.is_initialized():
            # Lightning's DistributedSampler would repeat subjects to even out the ranks
            sampler = UnrepeatedDistributedSampler(self.test_dataset, shuffle=False)
        return self.eval_dataloader(self.test_dataset, sampler=sampler)

    def predict_dataloader(self):
        return self.eval_dataloader(self.predict_dataset)

    def eval_dataloader(self, dataset, sampler=None):
        return DataLoader(
            dataset,
            sampler=sampler,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
            shuffle=False,
            collate_fn=dynamic_padding,
        )
