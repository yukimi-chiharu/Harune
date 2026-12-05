from torch.utils.data import DataLoader

from harune.data.pop909 import POP909Dataset


dataset = POP909Dataset(
    root="data/raw/POP909-Dataset/POP909",
    seq_len=32,
    stride=1,
    max_songs=10,
)

print("Songs:", len(dataset.songs))
print("Samples:", len(dataset))

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
)

x, y = next(iter(loader))

print("Input shape:", x.shape)
print("Target shape:", y.shape)

print("Input:", x[0])
print("Target:", y[0])

assert (x[:, 1:] == y[:, :-1]).all()