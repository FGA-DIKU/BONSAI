import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import polars as pl
import torch
from omegaconf import OmegaConf

from bonsai.functional.checks import (
    check_cutoff_date,
    check_labels,
    check_monitor_mode,
    check_pretrain_cutoff_date,
)
from bonsai.functional.features import compute_abspos


def make_subject(*dates):
    return {"abspos": torch.tensor([compute_abspos(date) for date in dates])}


def make_outcomes(*index_dates):
    return pl.DataFrame(
        {"subject_id": list(range(len(index_dates))), "index_date": index_dates}
    )


def write_pretrain_config(run_dir, cutoff_date):
    config = OmegaConf.create({"training": {"cutoff_date": cutoff_date}})
    OmegaConf.save(config, Path(run_dir, "hydra", "config.yaml"))


class TestCutoffDate(unittest.TestCase):
    def setUp(self):
        self.subjects = [
            make_subject(datetime(2010, 1, 1), datetime(2016, 1, 1)),
            make_subject(datetime(2012, 1, 1), datetime(2013, 1, 1)),
        ]

    def test_cutoff_inside_data(self):
        with self.assertNoLogs(level="WARNING"):
            check_cutoff_date(self.subjects, {"year": 2015, "month": 1, "day": 1})

    def test_cutoff_after_data(self):
        with self.assertLogs(level="WARNING") as logs:
            check_cutoff_date(self.subjects, {"year": 2020, "month": 1, "day": 1})
        self.assertIn("removes nothing", logs.output[0])

    def test_cutoff_before_data(self):
        with self.assertLogs(level="WARNING") as logs:
            check_cutoff_date(self.subjects, {"year": 15, "month": 1, "day": 1})
        self.assertIn("removes everything", logs.output[0])


class TestPretrainCutoffDate(unittest.TestCase):
    def setUp(self):
        self.run_dir = tempfile.TemporaryDirectory()
        Path(self.run_dir.name, "hydra").mkdir()
        self.checkpoint = f"{self.run_dir.name}/best.ckpt"

    def tearDown(self):
        self.run_dir.cleanup()

    def test_no_config(self):
        with self.assertLogs(level="WARNING") as logs:
            check_pretrain_cutoff_date(
                "/nonexistent/best.ckpt", make_outcomes(datetime(2020, 1, 1))
            )
        self.assertIn("not checked", logs.output[0])

    def test_no_cutoff_shared_index_date(self):
        write_pretrain_config(self.run_dir.name, None)
        outcomes = make_outcomes(datetime(2020, 1, 1), datetime(2020, 1, 1))
        with self.assertLogs(level="WARNING"):
            check_pretrain_cutoff_date(self.checkpoint, outcomes)

    def test_no_cutoff_varying_index_dates(self):
        write_pretrain_config(self.run_dir.name, None)
        outcomes = make_outcomes(datetime(2020, 1, 1), datetime(2021, 1, 1))
        with self.assertNoLogs(level="WARNING"):
            check_pretrain_cutoff_date(self.checkpoint, outcomes)

    def test_cutoff_on_index_date(self):
        write_pretrain_config(self.run_dir.name, {"year": 2020, "month": 1, "day": 1})
        outcomes = make_outcomes(datetime(2020, 1, 1), datetime(2021, 1, 1))
        with self.assertNoLogs(level="WARNING"):
            check_pretrain_cutoff_date(self.checkpoint, outcomes)

    def test_cutoff_after_index_date(self):
        write_pretrain_config(self.run_dir.name, {"year": 2020, "month": 6, "day": 1})
        outcomes = make_outcomes(datetime(2020, 1, 1), datetime(2021, 1, 1))
        with self.assertLogs(level="WARNING") as logs:
            check_pretrain_cutoff_date(self.checkpoint, outcomes)
        self.assertIn("1 of 2 subjects", logs.output[0])


class TestLabels(unittest.TestCase):
    def test_both_classes(self):
        with self.assertNoLogs(level="WARNING"):
            check_labels("train", {1: {"label": 0}, 2: {"label": 1}})

    def test_no_positives(self):
        with self.assertLogs(level="WARNING"):
            check_labels("train", {1: {"label": 0}, 2: {"label": 0}})

    def test_no_negatives(self):
        with self.assertLogs(level="WARNING"):
            check_labels("tuning", {1: {"label": 1}, 2: {"label": 1}})


class TestMonitorMode(unittest.TestCase):
    def test_correct_modes(self):
        check_monitor_mode("val/loss", "min")
        check_monitor_mode("val/AUROC", "max")
        check_monitor_mode("val/MyMetric", "min")  # Unknown metrics are not checked

    def test_wrong_modes(self):
        with self.assertRaises(ValueError):
            check_monitor_mode("val/loss", "max")
        with self.assertRaises(ValueError):
            check_monitor_mode("val/AUROC", "min")
