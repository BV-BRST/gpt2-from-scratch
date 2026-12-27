# GPT-2 From Scratch

This project explores the complete lifecycle of a GPT-style language model, from building the Transformer architecture and importing reference weights to training from random initialization, evaluating checkpoints, and generating text.

To understand how GPT-2 (124M) learns to predict the next token, I followed Andrej Karpathy’s lecture [Let’s reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) and adapted the PyTorch code from his [build-nanogpt](https://github.com/karpathy/build-nanogpt) repository.

I split Karpathy’s [training script](https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py) into separate modules for the [model](src/model.py), [data loader](src/data_loader.py), and [training loop](src/train.py). I also added a [small CPU test](tests/testTinyConfig.py) and adapted the plotting code from his [notebook](https://github.com/karpathy/build-nanogpt/blob/master/play.ipynb) into a [command-line tool](src/plot_losses.py).

## Try the model on CPU

With PyTorch 2.x installed, run this command from the repository root. It uses random token IDs and requires no dataset or pretrained weights.

```bash
python3 -m tests.testTinyConfig
```

The test runs a two-layer model on two sequences of eight tokens. It checks the output shape, verifies that supplying targets leaves the logits unchanged, and backpropagates the cross-entropy loss. On success, it prints `All tests passed!`.

## What “from scratch” means

I built the decoder-only Transformer in [`src/model.py`](src/model.py) using PyTorch modules such as `nn.Embedding`, `nn.Linear`, and `nn.LayerNorm`. The code explicitly constructs queries, keys, and values, splits them across attention heads, and calls PyTorch’s `scaled_dot_product_attention` with `is_causal=True`.

The project uses `tiktoken` for GPT-2 tokenization and Hugging Face Transformers for loading reference weights.

## Architecture

```mermaid
flowchart LR
    T["Token embeddings"] --> S(("+"))
    P["Position embeddings"] --> S
    S --> B["12 Transformer blocks"]
    B --> N["Final LayerNorm"]
    N --> H["Language model head"]
```

For a batch of `B` sequences of `T` tokens, the model adds a learned position embedding to each token embedding. In the default GPT-2 configuration, this turns token IDs of shape `(B, T)` into a tensor of shape `(B, T, 768)`, with up to 1,024 tokens per sequence.

### Inside a Transformer block

In `Block.forward`, layer normalization comes before attention and again before the feed-forward network. Each sublayer adds its output back to its input through a residual connection.

```python
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))
```

1. **Causal self-attention** lets each token attend to itself and earlier tokens. The 12 heads each use 64 dimensions. The model concatenates their outputs and projects the result back to 768 dimensions.
2. **The feed-forward network** processes each position independently. It expands the vector from 768 to 3,072 dimensions, applies GELU, and projects back to 768 dimensions.

Both updates preserve the shape `(B, T, 768)`, so the output of one block can feed directly into the next.

### From hidden states to predictions

After the final layer normalization, the language model head projects each position to a score for every vocabulary entry. It shares its weight matrix with the token embedding layer. The resulting logits have shape `(B, T, V)`, where `V` is 50,257 for pretrained GPT-2. The training script pads this dimension to 50,304.

The [data loader](src/data_loader.py) pairs each input token with the next token as its target. For example, in `["The", " cat", " sat"]`, the target at the `" cat"` position is `" sat"`. The causal mask lets the model see only `"The"` and `" cat"` at that position.

- During training, `model(x, y)` returns the logits and the mean cross-entropy loss across all positions in the batch.
- During generation, `model(x)` returns `(logits, None)`. The sampler uses `logits[:, -1, :]` to choose the next token.

## Pretrained weights and training from scratch

- `GPT.from_pretrained("gpt2")` loads OpenAI’s **pretrained weights** through Hugging Face Transformers. The [saved text sample](results/first_generation.txt) comes from a [reference experiment](experiments/01_pretrained.py) that runs Hugging Face’s model directly.
- [`train.py`](src/train.py) starts with **random weights** and trains on FineWeb-Edu shards. It uses AdamW, gradient accumulation, and a learning rate schedule with linear warmup and cosine decay. The script includes distributed training with PyTorch DDP, validation, text sampling, and HellaSwag evaluation.

Full multi-GPU training and benchmarking are still pending.

## Plot a training log

When launched from `src/`, the training script writes metrics to `src/log/log.txt`. With Matplotlib installed, plot that log from the repository root.

```bash
python3 src/plot_losses.py src/log/log.txt --no-show
```

The script saves training and validation loss curves to `src/log/losses.png` and adds HellaSwag accuracy when available. The dashed lines show reference values from Karpathy’s notebook.

## Source credits

I reused Karpathy’s [FineWeb-Edu preprocessing](src/fineweb.py) and [HellaSwag evaluation](src/hellaswag.py) scripts from [build-nanogpt](https://github.com/karpathy/build-nanogpt) with only comments added. The [sample text](src/input.txt) also comes from the lecture repository. The pretrained weight loader follows the approach in Karpathy’s [nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/model.py).

<details>
<summary>MIT license for the upstream code</summary>

Karpathy lists [build-nanogpt](https://github.com/karpathy/build-nanogpt#license) under the MIT License. The following notice comes from [nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/LICENSE).

```text
MIT License

Copyright (c) 2022 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
