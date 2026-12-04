from typing import Optional

import lightning as L
import polars as pl
import torch
from torch.utils.data import DataLoader

from bonsai.functional.collate import dynamic_padding
from bonsai.functional.subject_data import filter_subject_data
from bonsai.modules.datasets.PretrainDataset import (
    ARPretrainDataset,
    MLMPretrainDataset,
    PretrainDataset,
)


class PretrainDataModule(L.LightningDataModule):
    def __init__(
        self,
        path_train_data: str,
        path_val_data: str,
        path_vocab: str,
        path_population: str,
        batch_size: int,
        num_workers: int,
        max_len: int,
        dataset_class: torch.utils.data.Dataset,
        masking_config: Optional[dict] = None,
        cutoff_date: Optional[dict] = None,
        path_predict_data: Optional[str] = None,
    ):
        super().__init__()
        self.path_train_data = path_train_data
        self.path_val_data = path_val_data
        self.path_predict_data = path_predict_data
        self.vocabulary = torch.load(path_vocab)
        self.population = pl.read_csv(path_population)
        self.num_workers = num_workers
        self.batch_size = batch_size

        self.max_len = max_len
        self.cutoff_date = cutoff_date

        self.dataset_class = dataset_class
        self.masking_config = masking_config

    def setup(self, stage: str):
        if stage == "fit":
            self.setup_fit()
        elif stage == "test":
            raise NotImplementedError("Test stage not supported for PretrainModule.")
        elif stage == "predict":
            self.setup_predict()

    def setup_fit(self):
        train_data = self.load_data(self.path_train_data)
        val_data = self.load_data(self.path_val_data)

        # !!! Assumes background tokens ALWAYS exists AND same for all people !!!
        background_length = (train_data[0]["segment"] == 1).sum()
        self.train_dataset = self.make_dataset(train_data, background_length)
        self.val_dataset = self.make_dataset(val_data, background_length)

    def setup_predict(self):
        if self.path_predict_data is None:
            raise ValueError("path_predict_data must be set before running predict.")
        data = self.load_data(self.path_predict_data)
        background_length = (data[0]["segment"] == 1).sum()
        self.predict_dataset = self.make_dataset(data, background_length)

    def load_data(self, path_data: str) -> list:
        data = torch.load(path_data)
        return filter_subject_data(data, self.population["subject_id"].to_list())

    def make_dataset(self, data: list, background_length: int):
        if issubclass(self.dataset_class, MLMPretrainDataset):
            assert self.masking_config is not None
            return self.dataset_class(
                data,
                max_len=self.max_len,
                cutoff_date=self.cutoff_date,
                background_length=background_length,
                vocabulary=self.vocabulary,
                masking_select_ratio=self.masking_config.masking_select_ratio,
                masking_mask_ratio=self.masking_config.masking_mask_ratio,
                masking_random_ratio=self.masking_config.masking_random_ratio,
                masking_ignore_special_tokens=self.masking_config.masking_ignore_special_tokens,
            )
        # AR and the plain PretrainDataset share the same arguments
        if (
            issubclass(self.dataset_class, ARPretrainDataset)
            or self.dataset_class is PretrainDataset
        ):
            return self.dataset_class(
                data,
                self.max_len,
                background_length=background_length,
                cutoff_date=self.cutoff_date,
            )
        raise ValueError(f"Unexpected dataset class. Got: {self.dataset_class}")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            shuffle=True,
            drop_last=True,
            collate_fn=dynamic_padding,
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

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
            shuffle=False,
            collate_fn=dynamic_padding,
        )
