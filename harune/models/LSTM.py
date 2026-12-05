import torch
import torch.nn as nn

# (B, E), ((B, H), (B, H)) -> ((B, H), (B, H))
class LSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # simplified Xavier initialization
        self.scale = (input_dim + hidden_dim) ** -0.5

        self.W = nn.Parameter(
            data = torch.randn(
                input_dim + hidden_dim, 4 * hidden_dim
            ) * self.scale
        )

        self.B = nn.Parameter(
            data = torch.zeros(
                4 * hidden_dim
            )
        )

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor
    ):
        # (B, E) (B, H) -> (B, E + H)
        u = torch.cat([x, h], dim = -1)

        # (B, E + H) @ (E + H, H + H + H + H) -> (B, H + H + H + H)
        z = u @ self.W + self.B
        f, i, g, o = torch.chunk(z, 4, dim = -1)
        # f, i, g, o : (B, H)

        g = torch.tanh(g)
        f = torch.sigmoid(f)
        i = torch.sigmoid(i)
        o = torch.sigmoid(o)

        c = f * c + i * g
        h = o * torch.tanh(c)

        return [h, c]

# (B, T, E) -> (B, T, E)
class LSTM(nn.Module):
    def __init__(self, input_dim : int, hidden_dim: int):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.cell = LSTMCell(input_dim, hidden_dim)

    def forward(
        self, 
        x: torch.Tensor, # (B, T, E)
        state: tuple[torch.Tensor, torch.Tensor] | None = None, # (B,)
    ):
        B, T, E = x.shape

        if state == None:
            h = x.new_zeros((B, self.hidden_dim))
            c = x.new_zeros((B, self.hidden_dim))
        else:
            h, c = state

        outputs = []

        for t in range(T):
            h, c = self.cell(x[:, t, :], h, c)
            outputs.append(h)

        output = torch.stack(outputs, dim = 1) # (B, T, E)

        return output, (h, c)

# (B, T) -> (B, T, V)
class LSTMModel(nn.Module):
    def __init__(
        self, 
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
    ):
        super().__init__()

        self.embedding = nn.Parameter(
            torch.randn(vocab_size, embedding_dim) * 0.1
        )

        self.lstm = LSTM(
            embedding_dim,
            hidden_dim,
        )

        self.W_out = nn.Parameter(
            torch.randn(hidden_dim, vocab_size) * (hidden_dim ** -0.5)
        )

        self.b_out = nn.Parameter(
            torch.zeros(vocab_size)
        )

    def forward_with_state(self, tokens, state = None):
        h, state = self.lstm(self.embedding[tokens], state)
        logits = h @ self.W_out + self.b_out
        return logits, state

    def forward(self, tokens):
        logits, _ = self.forward_with_state(tokens)
        return logits

