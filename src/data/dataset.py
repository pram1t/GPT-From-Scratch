import torch
from torch.utils.data import Dataset

class DataSet(Dataset):
    def __init__(self, tokens, block_size, stride):
        self.tokens = tokens
        self.block_size = block_size
        self.stride = stride

    def __len__(self):
        length = ((len(self.tokens) - self.block_size - 1) // self.stride)+1
        return length

    def __getitem__(self, idx):# this idx is not the index of the starting position
        # but rather it represets which block to return
        # first block starts a 0, next, starts a 0+stride = 2, next? at 4,
        # if the user wants the 3rd ie the index 2 then it will be from 4th!
        # formula is idx*stride
        #input = torch.tensor(i for i in self.tokens[(idx-1)*stride:((idx-1)*stride)+self.block_size], dtype=torch.long) 
        # this above i for i... passes a generator to torch.tensor(), instead we are gonna do slicing
        start = idx * self.stride 
        input = torch.tensor(self.tokens[start:start+self.block_size], dtype=torch.long)
        output = torch.tensor(self.tokens[start+1:start+self.block_size+1], dtype=torch.long)
        return (input, output)




if __name__ == '__main__':
    tokens = [10, 20, 30, 40, 50, 60, 70, 80]
    block_size = 3
    stride = 2
    dataset = DataSet(tokens, block_size, stride)
    print(len(dataset))
    from torch.utils.data import DataLoader
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    for x,y in dataloader:
        print(x,y)
        print(x.shape,y.shape)
    """Why does this loop work? Your Dataset returns (input, target), and DataLoader groups those pairs into batches. 
    Python unpacks each batch into x and y."""
