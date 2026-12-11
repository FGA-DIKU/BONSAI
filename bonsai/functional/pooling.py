import torch


def pool_hidden_states(
    hidden: torch.Tensor, attention_mask: torch.Tensor, mode: str
) -> torch.Tensor:
    """One vector per subject: the mean over valid tokens, or the last valid token."""
    if not attention_mask.any(1).all():
        # e.g. a cutoff_date after the subject's whole history
        raise ValueError("Cannot pool a subject with no tokens.")
    if mode == "mean":
        mask = attention_mask.unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1)
    if mode == "last":
        # Batches are right-padded, so the last valid token sits at length - 1
        last = attention_mask.sum(1) - 1
        return hidden[torch.arange(len(last), device=hidden.device), last]
    raise ValueError(f"Unknown pooling: {mode}. Use 'mean' or 'last'.")
