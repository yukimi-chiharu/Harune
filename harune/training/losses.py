import torch

def cross_entropy(
    logits : torch.Tensor,
    target: torch.Tensor,
    reduction : str = "mean",
) -> torch.Tensor:
    log_z = torch.logsumexp(logits, dim = -1)
    correct_logits = torch.gather(
        logits,
        dim = -1,
        index = target.unsqueeze(-1)
    ).squeeze(-1)

    losses = log_z - correct_logits

    if reduction == "mean":
        return losses.mean()
    elif reduction == "none":
        return losses
    elif reduction == "sum":
        return losses.sum()
    else:
        raise ValueError("Invalid reduction")