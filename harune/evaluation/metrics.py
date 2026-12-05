from harune.training.losses import cross_entropy
import torch

def evaluate(logtis : torch.Tensor, target : torch.Tensor):
    losses = cross_entropy(
        logits=logtis,
        target=target, 
        reduction="none",
    )

    position_loss = losses.mean(0)

    predictions = logtis.argmax(dim = -1)
    correct = predictions == target
    position_accuracy = correct.float().mean(dim = 0)

    return  position_loss, position_accuracy