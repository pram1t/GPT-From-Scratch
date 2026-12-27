import tiktoken

class Tokenizer:
    def __init__(self):
        self.tokenizer = tiktoken.get_encoding("gpt2")

    def encode(self, dataset):
        return self.tokenizer.encode(dataset)
    def decode(self, dataset):
        return self.tokenizer.decode(dataset)
    @property
    def vocab_size(self):
        return self.tokenizer.n_vocab



if __name__ == "__main__":
    tokenizer = Tokenizer()
    txt= tokenizer.encode("hello world")
    print(txt)
    print(tokenizer.decode(txt))