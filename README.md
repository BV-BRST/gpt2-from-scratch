# GPT-2 From Scratch

An educational, end-to-end implementation of GPT-2 in PyTorch.

This project explores the complete lifecycle of a GPT-style language model:
building the Transformer architecture, importing reference weights, training from random initialization, evaluating checkpoints, and generating text.

The goal is to understand how GPT-2 works internally without hiding its core components behind a high-level model implementation.

## Project goals

- Implement the GPT-2 architecture using standard PyTorch modules
- Understand causal self-attention and autoregressive language modeling
- Verify architectural compatibility with Hugging Face GPT-2
- Build a complete training and checkpointing pipeline
- Train GPT-style models from random initialization
- Implement configurable text generation
- Experiment with performance and training improvements

## What “from scratch” means

The Transformer model itself is implemented directly with PyTorch components such as `Linear`, `Embedding`, and `LayerNorm`.

The project may still use external tools for supporting functionality:

- PyTorch for tensor operations and automatic differentiation
- `tiktoken` for GPT-2 tokenization
- Hugging Face models as a compatibility reference
- Hugging Face pretrained weights for architecture validation

Loading pretrained weights and training from random initialization are treated as two separate workflows.

## Architecture

The implementation follows the decoder-only GPT-2 architecture:

```text
Token embeddings + positional embeddings
                    │
                    ▼
        Repeated Transformer blocks
        ├── Layer normalization
        ├── Causal multi-head self-attention
        ├── Residual connection
        ├── Layer normalization
        ├── Feed-forward network
        └── Residual connection
                    │
                    ▼
          Final layer normalization
                    │
                    ▼
              Language-model head