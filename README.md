# Mini Transformer (Character LM)

A compact decoder-only Transformer for next-character prediction on Tiny Shakespeare, refactored to showcase modern LLM practices: stackable decoder layers, explicit scaled dot-product attention, causal masking, weight tying, top-k/top-p decoding, and validation perplexity.

## Features
- Stackable N-layer decoder with sinusoidal positional encoding and residual LayerNorm
- Explicit scaled dot-product attention with causal mask (no future leakage)
- Weight tying between token embeddings and output projection
- Top-k and nucleus (top-p) sampling for generation
- Validation perplexity for rigorous evaluation
- Shape-tracing and attention heatmaps for interpretability

## Project Layout
- text_generation_with_miniature_gpt.ipynb: full code, training, sampling, diagnostics
- README.md: you are here

## Setup
```bash
pip install tensorflow matplotlib numpy
```
GPU is recommended for faster training; CPU works for short demos.

## Quickstart
1) Open the notebook in VS Code or Jupyter.
2) Run the setup and data cells to download Tiny Shakespeare and build datasets.
3) Train: the notebook fits on the training split and reports validation loss/perplexity.
4) Sample: use the provided top-k/top-p generate helper or the training callback outputs.

## Key Hyperparameters
- seq_len: 128
- embed_dim: 128, num_heads: 4, num_layers: 4, ff_dim: 256
- dropout_rate: 0.1, learning_rate: 3e-4
- Sampling defaults: top_k=30, top_p=0.9, temperature=0.8

## What to Highlight in an Interview
- Architecture: decoder-only stack with causal masking and explicit Attention(Q,K,V)=softmax((QK^T)/sqrt(d_k))V
- Efficiency: weight tying reduces parameters; top-k/top-p decoding mirrors modern LLM inference
- Evaluation: validation perplexity demonstrates generalization beyond memorization
- Interpretability: attention maps and shape prints confirm correct tensor flow

## Possible Extensions
- Add trainable positional embeddings or Rotary embeddings
- Implement layer dropout, label smoothing, or gradient clipping
- Swap in mixed precision (fp16/bf16) for GPU/TPU runs
- Scale depth/width and compare perplexity vs. compute

## License
Public domain corpus; code intended for educational use.
