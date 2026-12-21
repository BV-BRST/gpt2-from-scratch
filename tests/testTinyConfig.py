import torch
from src.model import GPT, GPTConfig
# cd /Users/mac/gpt2-from-scratch
# test by python3 -m tests.testTinyConfig. run tests as a module


model = GPT(GPTConfig(
    block_size=16,
    vocab_size=100,
    n_layer=2,
    n_head=2,
    n_emb=32
))

B, T, V = 2, 8, 100

x = torch.randint(0, V, (B, T))
y = torch.randint(0, V, (B, T))

# model() always returns a tuple

logits1, loss1 = model(x)
# for generation, target = None by default
logits2, loss2 = model(x, y)
# for traning

assert logits1.shape == (B, T, V)
assert loss1 is None
assert loss2.ndim == 0

torch.testing.assert_close(logits1, logits2)

loss2.backward()

print("All tests passed!")