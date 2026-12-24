from torch.utils.data import DataLoader


def dataloader(dataset, batch_size, shuffle=False, drop_last=False):
    dataload = DataLoader(dataset, batch_size, shuffle, drop_last)
    return dataload

