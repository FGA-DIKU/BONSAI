import logging
import math

import lightning as L
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
from torchmetrics import AUROC, Accuracy, AveragePrecision, MetricCollection


class FinetuneModule(L.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        compile_mode: str = None,
        pos_weight: torch.Tensor = None,
        learning_rate: float = 5e-4,
        optimizer_epsilon: float = 1e-6,
        scheduler_warmup_epochs: int = 0,
    ):
        super().__init__()
        self.learning_rate = learning_rate
        self.optimizer_epsilon = optimizer_epsilon
        self.scheduler_warmup_epochs = scheduler_warmup_epochs

        self.model = model
        if compile_mode is not None:
            self.model.compile(mode=compile_mode)
        self.train_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.val_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.train_metrics = self.configure_metrics("train")
        self.val_metrics = self.configure_metrics("val")
        self.test_metrics = self.configure_metrics("test")

        hparams = self.model.hparams.copy()
        hparams.update(
            {
                "learning_rate": learning_rate,
                "optimizer_epsilon": optimizer_epsilon,
                "scheduler_warmup_epochs": scheduler_warmup_epochs,
                "pos_weight": None if pos_weight is None else pos_weight.item(),
            }
        )
        self.save_hyperparameters(hparams)

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Warn on value_embedding_mode changes vs the pretrain ckpt."""
        for key in ["value_embedding_mode", "causal"]:
            ckpt_value = checkpoint.get("hyper_parameters", {}).get(key)
            ft_value = self.model.hparams.get(key)
            if ckpt_value != ft_value:
                logging.warning(
                    "%s changed between pretrain and finetune: "
                    "checkpoint=%r, finetune model=%r. ",
                    key,
                    ckpt_value,
                    ft_value,
                )

    def configure_metrics(self, prefix: str):
        return MetricCollection(
            {
                f"{prefix}/Accuracy": Accuracy(
                    task="binary",
                    threshold=0.6,
                ),
                f"{prefix}/AUROC": AUROC(
                    task="binary",
                ),
                f"{prefix}/AveragePrecision": AveragePrecision(
                    task="binary",
                ),
            },
        )

    def training_step(self, batch, batch_idx):
        labels = batch["target"]
        logits = self.model(batch).float()  # Sigmoid in float32 for metric precision
        probs = torch.sigmoid(logits)
        loss = self.train_loss(logits, labels.float())
        self.train_metrics(probs, labels)
        self.log("train/loss", loss, prog_bar=True)
        self.log_dict(self.train_metrics)
        return loss

    def validation_step(self, batch, batch_idx):
        labels = batch["target"]
        logits = self.model(batch).float()  # Sigmoid in float32 for metric precision
        probs = torch.sigmoid(logits)
        loss = self.val_loss(logits, labels.float())
        self.log("val/loss", loss, prog_bar=True)
        self.val_metrics(probs, labels)
        self.log_dict(self.val_metrics)
        return loss

    def test_step(self, batch, batch_idx):
        labels = batch["target"]
        logits = self.model(batch).float()  # Sigmoid in float32 for metric precision
        probs = torch.sigmoid(logits)
        self.test_metrics(probs, labels)
        self.log_dict(self.test_metrics)

    def predict_step(self, batch, batch_idx):
        hidden = self.model.encode(batch)
        hidden_state = hidden[batch["code"] == self.model.hparams["predict_token_id"]]
        logits = self.model.finetune_head(hidden_state).squeeze(-1).float()
        return {
            "subject_id": batch["subject_id"],
            "logit": logits,
            "prob": torch.sigmoid(logits),
            "label": batch["target"].squeeze(-1),
            "hidden_state": hidden_state.float(),
        }

    def configure_optimizers(self):
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            eps=self.optimizer_epsilon,
        )
        if self.scheduler_warmup_epochs == 0:
            return optimizer
        assert self.scheduler_warmup_epochs > 0

        steps_per_epoch = (
            self.trainer.estimated_stepping_batches // self.trainer.max_epochs
        )
        scheduler = LinearLR(
            optimizer=optimizer,
            start_factor=1e-4,
            total_iters=math.ceil(steps_per_epoch * self.scheduler_warmup_epochs),
        )
        scheduler_config = {
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,
        }
        return [optimizer], [scheduler_config]
