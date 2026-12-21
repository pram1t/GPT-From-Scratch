# needs transformers.py

import torch
import torch.nn as nn
from embeddings import GPTEmbedding
from transformer import Transformer


class GPT(nn.Module):
  def __init__(self, block_size, vocab_size, n_embd, n_head, dropout, n_block, eps=1e-5, bias=False, expand_factor=4):
    super().__init__()
    self.n_block = n_block
    self.transformers = nn.ModuleList([Transformer(block_size, n_embd, n_head, dropout, eps, bias, expand_factor) for _ in range(n_block)])
    self.ln_f = nn.LayerNorm(n_embd) # this will be the final layer norm that takes in the input of the last of the transformer block
    # as the output of this layer norm will be the input to the language model input!
    self.LM = nn.Linear(n_embd, vocab_size, bias)
    self.embedding = GPTEmbedding(block_size, vocab_size, n_embd)
    self.loss_fn = nn.CrossEntropyLoss()

  def forward(self, x, targets=None): # target is set to None as its optional during the final text generation we don't need that
    # blocks_output = [out = block(out) for block in self.transformer]
    # 1. this out=Block(out) doesn't work, with a one line loop (list comprehension)
    # 2. no need to store this as an list where it captures list comprehension, we just need to return the final out
    embeddings_output = self.embedding(x)
    output = embeddings_output
    for block in self.transformers:
      output = block(output)

    ln_f_output = self.ln_f(output)
    lm_output = self.LM(ln_f_output)
    B, T, vocab_size = lm_output.shape
    # if targets : this is wrong as a python tensor can't be evaluated as a single boolean
    loss = None
    if targets is not None:
        lm_flat = lm_output.reshape(B*T, vocab_size)
        targets_flat = targets.view(B*T)
        loss = self.loss_fn(lm_flat, targets_flat)
    return lm_output, loss


if __name__ == "__main__":


    # Model configuration
    block_size = 1024
    vocab_size = 50257
    n_embd = 384
    n_head = 8
    dropout = 0.1
    n_block = 6

    # Initialize model
    model = GPT(
        block_size=block_size,
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        dropout=dropout,
        n_block=n_block
    )
    from training.optimizer import Vanilla_SGD

    optimize = Vanilla_SGD(model.parameters(), learning_rate=0.001)
    
    # Create dummy input and target token IDs
    x = torch.randint(0, vocab_size, (2, 10))
    targets = torch.randint(0, vocab_size, (2, 10))

    # Forward pass
    logits, loss = model(x, targets)

    # 1. Check logits shape
    print("Logits shape:", logits.shape)
    assert logits.shape == (2, 10, vocab_size)

    before = next(model.parameters()).detach().clone()
    
    # 2. Check loss is scalar
    print("Loss:", loss.item())
    print("Loss shape:", loss.shape)
    assert loss.shape == torch.Size([])

    # 3. Backpropagation
    optimize.zero_grad()
    loss.backward()
    optimize.step()

    after = next(model.parameters()).detach()
    print("optimizer testing: ", torch.equal(before, after))

    # Check whether model parameters received gradients
    params_with_grad = 0
    params_without_grad = 0

    for name, param in model.named_parameters():
        if param.grad is not None:
            params_with_grad += 1
        else:
            params_without_grad += 1

    print("Parameters with gradients:", params_with_grad)
    print("Parameters without gradients:", params_without_grad)

    assert params_with_grad > 0
    assert params_without_grad == 0

    print("\nAll GPT training tests passed!")

    # x = torch.randn(2, 10, n_embd)
    # x = torch.randint(0, vocab_size, (2, 10)) # syntax: torch.randint(low, high, size)