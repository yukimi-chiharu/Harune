import torch

@torch.no_grad()
def generate(
    model, 
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
):
    tokens = prompt
    logits, state = model.forward_with_state(prompt)

    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :]
        probs = torch.softmax(next_logits / temperature, dim = -1)
        next_token = torch.multinomial(probs, num_samples = 1)
        tokens = torch.cat([tokens, next_token], dim = -1)

        logits, state = model.forward_with_state(next_token, state)

    return tokens