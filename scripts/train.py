# this connects all the file and runs the training loop
from torch.utils.data import DataLoader
from src.data.dataset import DataSet


tokens = [10, 20, 30, 40, 50, 60, 70, 80]

dataset = DataSet(
    tokens=tokens,
    block_size=3,
    stride=2
)

train_loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    drop_last=False
)

for batch_idx, (x, y) in enumerate(train_loader):
    print(f"Batch {batch_idx + 1}")
    print("Input:", x)
    print("Target:", y)
    print("Input shape:", x.shape)
    print("Target shape:", y.shape)