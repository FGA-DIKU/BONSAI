"""Per-subject predictions from a pretrained or finetuned checkpoint, reusing the run's own setup.

Finetuned checkpoints write subject_id, logit, prob, label and the predict token's hidden state.
Pretrained checkpoints write subject_id and the pooled hidden state.
"""

from pathlib import Path

import hydra
import lightning as L
import polars as pl
import torch
from dotenv import load_dotenv
from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf

from bonsai.functional.checkpoint import get_run_config, load_model
from bonsai.functional.outcomes import binarize_split, finalize_outcomes
from bonsai.functional.pathing import get_experiment_output_path
from bonsai.modules.datamodules.FinetuneDataModule import FinetuneDataModule
from bonsai.modules.datamodules.PretrainDataModule import PretrainDataModule
from bonsai.modules.lightningmodules.FinetuneModule import FinetuneModule
from bonsai.modules.lightningmodules.PretrainModule import PretrainModule
from bonsai.paths import get_config_path, get_models_path

load_dotenv()


def checkpoint_run_dir(checkpoint: str) -> str:
    """The checkpoint's run folder relative to BONSAI_MODELS, e.g. <dataset>/<config>/run_id_<id>."""
    run_dir = Path(checkpoint).resolve().parent
    return str(run_dir.relative_to(Path(get_models_path()).resolve()))


OmegaConf.register_new_resolver("checkpoint_run_dir", checkpoint_run_dir)


def finetune_setup(cfg, run_cfg, model, hp, path_data):
    outcomes = pl.read_parquet(cfg.paths.outcome or run_cfg.paths.outcome)
    if "outcome_date" in outcomes.columns:
        outcomes = binarize_split(
            outcomes,
            cfg.split,
            run_cfg.labels.start_include,
            run_cfg.labels.end_include,
        )
    else:  # Label-free inference, e.g. new patients whose outcome is unknown
        outcomes = finalize_outcomes(
            outcomes.filter(pl.col("split") == cfg.split).with_columns(
                label=pl.lit(-100)  # Dropped in main
            )
        )
    if any(outcome["censor_abspos"] is None for outcome in outcomes.values()):
        raise ValueError(
            "Every subject needs a censor_date to place the predict token."
        )
    data_module = FinetuneDataModule(
        path_train_data=None,
        path_val_data=None,
        path_population=run_cfg.paths.population,
        batch_size=cfg.batch_size,
        num_workers=cfg.hardware.num_workers,
        predict_token_id=hp["predict_token_id"],
        max_len=run_cfg.training.max_len,
        train_outcomes=None,
        val_outcomes=None,
        path_predict_data=path_data,
        predict_outcomes=outcomes,
    )
    return data_module, FinetuneModule(model)


def pretrain_setup(cfg, run_cfg, model, hp, path_data):
    pooling = cfg.pooling
    data_module = PretrainDataModule(
        path_train_data=None,
        path_val_data=None,
        path_vocab=run_cfg.paths.vocab,
        path_population=run_cfg.paths.population,
        batch_size=cfg.batch_size,
        num_workers=cfg.hardware.num_workers,
        max_len=run_cfg.training.max_len,
        dataset_class=get_class(cfg.dataset_class),
        masking_config=run_cfg.training.get("masking"),
        cutoff_date=run_cfg.training.cutoff_date,
        path_predict_data=path_data,
    )
    return data_module, PretrainModule(model, pooling=pooling)


@hydra.main(config_path=get_config_path(), config_name="predict", version_base="1.2")
def main(cfg: DictConfig) -> None:
    checkpoint = Path(cfg.paths.checkpoint)
    run_cfg = get_run_config(checkpoint)
    model, hp, stage, _ = load_model(checkpoint, run_cfg, attn_type=cfg.attn_type)
    path_data = Path(run_cfg.paths.dir) / f"subject_data_{cfg.split}.pt"

    setup = finetune_setup if stage == "finetuned" else pretrain_setup
    data_module, lightning_module = setup(cfg, run_cfg, model, hp, path_data)

    if cfg.hardware.num_devices * cfg.hardware.num_nodes > 1:
        raise ValueError("predict runs on a single device, so it writes one file")
    trainer = L.Trainer(
        accelerator=cfg.hardware.accelerator,
        devices=1,
        precision=cfg.hardware.precision,
        logger=False,
    )
    batches = trainer.predict(lightning_module, datamodule=data_module)
    columns = {
        key: torch.cat([batch[key] for batch in batches]).cpu().numpy()
        for key in batches[0]
    }
    # -100 (ignore target) marks label-free runs, see finetune_setup
    if "label" in columns and (columns["label"] == -100).all():
        del columns["label"]
    pl.DataFrame(columns).write_parquet(
        Path(get_experiment_output_path()) / "predictions.parquet"
    )


if __name__ == "__main__":
    main()
