import torch
from harune.models.LSTM import LSTMModel
from harune.generation.sampler import generate

checkpoint = torch.load(
    "outputs/lstm_v1.pt",
    map_location="cpu",
    weights_only=True
)

model_config = checkpoint["model_config"]

model = LSTMModel(**model_config)
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

prompt = torch.tensor([[2, 5]])

tokens = generate(
    model,
    prompt=prompt,
    max_new_tokens=2
)

print(tokens.tolist())