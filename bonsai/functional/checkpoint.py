from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf


def get_run_config(checkpoint):
    config_path = checkpoint.parent / "hydra" / "config.yaml"
    return OmegaConf.load(config_path)


def load_model(checkpoint: Path, run_cfg: DictConfig, attn_type=None):
    """Restore a BONSAI model using its original training configuration."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    hp = saved["hyper_parameters"]

    weights = {
        name.removeprefix("model."): tensor
        for name, tensor in saved["state_dict"].items()
        if name.startswith("model.")
    }

    # A classification head is what makes a checkpoint finetuned; predict_step relies on it too
    stage = "finetuned" if "finetune_head.weight" in weights else "pretrained"

    model_kwargs = {
        key: hp[key]
        for key in (
            "vocab_size",
            "max_seqlen",
            "hidden_size",
            "num_layers",
            "bias",
            "causal",
            "attn_type",
        )
    }
    model_kwargs["attn_type"] = attn_type if attn_type is not None else hp["attn_type"]

    if stage == "finetuned":
        model_kwargs["predict_token_id"] = hp["predict_token_id"]

    model = instantiate(run_cfg.model, **model_kwargs)
    model.load_state_dict(weights, strict=True)

    return model.eval(), hp, stage, model_kwargs["attn_type"]
