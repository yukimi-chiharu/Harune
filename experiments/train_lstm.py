import torch

from harune.models.LSTM import LSTMModel
from harune.training.losses import cross_entropy
from harune.evaluation.metrics import evaluate

def make_batch(batch_size: int, vocab_size: int):
    prefix = torch.randint(
        0, vocab_size, (batch_size, 2)
    )

    sequences = torch.cat([prefix, prefix], dim=1)

    x = sequences[:, :-1]
    y = sequences[:, 1:]

    return x, y

def make_all():
    tokens = torch.arange(8)
    pairs = torch.cartesian_prod(tokens, tokens)

    sequences = torch.cat([pairs, pairs], dim = 1)

    x = sequences[:, :-1]
    y = sequences[:, 1:]

    return x, y

def main():
    torch.manual_seed(42)

    vocab_size = 8
    embedding_dim = 16
    hidden_dim = 32

    batch_size = 64
    learning_rate = 0.03
    num_steps = 10000

    model = LSTMModel(
        vocab_size = vocab_size,
        embedding_dim = embedding_dim,
        hidden_dim = hidden_dim,
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = 0.001,
        weight_decay=0.0,
    )

    # pytorch adamW optimizer

    for step in range(num_steps):
        # if step < 5000:
        #     learning_rate = 0.1
        # elif step < 7500:
        #     learning_rate = 0.03
        # else:
        #     learning_rate = 0.01

        if step % 500 == 0:
            x, y = make_all()
            model.eval()

            with torch.no_grad():
                logits = model(x)
                position_loss, position_accuracy = evaluate(logtis = logits, target = y)
                print("Eval loss:", position_loss.tolist())
                print("Eval accuracy:", position_accuracy.tolist())

            model.train()
            
        x, y = make_batch(batch_size, vocab_size)

        logits = model(x)

        loss = cross_entropy(logits, y)

        # clear
        # for p in model.parameters():
        #     p.grad = None
        optimizer.zero_grad()

        loss.backward()

        # self implemented SGD
        # with torch.no_grad():
        #     for p in model.parameters():
        #         p -= learning_rate * p.grad
        optimizer.step()

        # if step % 100 == 0:
        #     print(f"Step {step}: Loss = {loss.item():.4f}")


    # save the training result
    from pathlib import Path

    save_dir = Path("outputs")
    save_dir.mkdir(exist_ok=True)

    torch.save(
        {
            "model_config": {
                "vocab_size": vocab_size,
                "embedding_dim": embedding_dim,
                "hidden_dim": hidden_dim,
            },
            "model_state_dict": model.state_dict(),
        },
        save_dir / "lstm_v1.pt"
    )

if __name__ == "__main__":
    main()
