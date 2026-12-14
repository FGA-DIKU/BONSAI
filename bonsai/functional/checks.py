import logging
from datetime import datetime
from pathlib import Path

import polars as pl

from bonsai.functional.checkpoint import get_run_config
from bonsai.functional.features import compute_abspos


def check_cutoff_date(subjects: list[dict], cutoff_date: dict) -> None:
    """Log how many training events the pretraining cutoff_date keeps."""
    cutoff = datetime(**cutoff_date)
    cutoff_abspos = compute_abspos(cutoff)

    n_events = 0
    n_kept = 0
    n_empty = 0
    for subject in subjects:
        n_subject_kept = int((subject["abspos"] < cutoff_abspos).sum())
        n_events += len(subject["abspos"])
        n_kept += n_subject_kept
        if n_subject_kept == 0:
            n_empty += 1

    logging.info(
        f"cutoff_date {cutoff:%Y-%m-%d} keeps {n_kept:,} of {n_events:,} training events "
        f"and leaves {n_empty:,} of {len(subjects):,} subjects with none"
    )
    if n_kept == n_events:
        logging.warning(
            f"cutoff_date {cutoff:%Y-%m-%d} is after every training event, so it removes nothing."
        )
    if n_kept == 0:
        logging.warning(
            f"cutoff_date {cutoff:%Y-%m-%d} is before every training event, so it removes everything."
        )


def check_pretrain_cutoff_date(pretrain_path: str, outcomes: pl.DataFrame) -> None:
    """Warn if pretraining learned from events after the finetuning index dates."""
    try:
        pretrain_cfg = get_run_config(Path(pretrain_path))
    except FileNotFoundError:
        logging.warning(
            "No hydra/config.yaml next to the pretrain checkpoint, so its cutoff_date is not checked."
        )
        return
    cutoff_date = pretrain_cfg.training.get("cutoff_date")

    if cutoff_date is None:
        if outcomes["index_date"].n_unique() == 1:
            logging.warning(
                f"Every index_date is {outcomes['index_date'][0]:%Y-%m-%d}, but pretraining had no "
                "training.cutoff_date, so it learned from events after that date."
            )
        return

    cutoff = datetime(**cutoff_date)
    n_subjects = outcomes["subject_id"].n_unique()
    n_before = outcomes.filter(pl.col("index_date") < cutoff)["subject_id"].n_unique()
    if n_before > 0:
        logging.warning(
            f"{n_before:,} of {n_subjects:,} subjects have an index_date before the pretraining "
            f"cutoff_date {cutoff:%Y-%m-%d}, so pretraining learned from events after their index_date."
        )


def check_labels(split: str, outcomes: dict[int, dict]) -> None:
    """Log the label counts of one split and warn if it lacks a class."""
    n_positive = sum(outcome["label"] for outcome in outcomes.values())
    n_negative = len(outcomes) - n_positive

    logging.info(
        f"{split}: {n_positive:,} positive and {n_negative:,} negative subjects"
    )
    if n_positive == 0 or n_negative == 0:
        logging.warning(
            f"The {split} split has {n_positive:,} positive and {n_negative:,} negative subjects. "
            "Check the outcome definition and labels.start_include/end_include."
        )


def check_monitor_mode(metric: str, mode: str) -> None:
    """Refuse a monitor mode that would keep the worst checkpoint."""
    name = metric.split("/")[-1]
    if name == "loss" and mode == "max":
        raise ValueError(
            f"{metric} should be minimized, set training.eval_monitor_mode=min"
        )
    if name in ["AUROC", "AveragePrecision", "Accuracy"] and mode == "min":
        raise ValueError(
            f"{metric} should be maximized, set training.eval_monitor_mode=max"
        )
