# Architecture

A decoder-only transformer, defined in `pipeline/model/s07_architecture.py`.

```text
token ids -> embedding -> dropout -> N x block -> RMSNorm -> output head (tied to embedding)
block: x + s*attention(RMSNorm(x)); x + s*feed_forward(RMSNorm(x))
```

| Component | Choice |
|---|---|
| Attention | Grouped-query, RoPE, RMSNorm on queries and keys, PyTorch scaled dot-product attention |
| Feed-forward | SwiGLU, hidden size about 8/3 of model width, rounded up to 32 |
| Residual scale `s` | 1 / sqrt(2 x layers) |
| Initialisation | Normal, standard deviation 0.02 |
| Optional | Sparse top-1 MoE and sliding-window attention (both off by default) |

## Size profiles
AutoPilot picks a profile limited by both data and GPU memory. It can add larger candidates on larger GPUs.

| Profile | Width | Heads / KV | Layers | Context |
|---|---|---|---|---|
| Micro | 64 | 4 / 2 | 2 | 128 |
| Tiny | 96 | 4 / 2 | 3 | 256 |
| Base | 128 | 4 / 2 | 4 | 384 |
| Medium | 192 | 6 / 2 | 6 | 512 |
| Large | 256 | 8 / 4 | 8 | 512 |
| XL | 320 | 10 / 2 | 10 | 768 |
