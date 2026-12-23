# Changelog

## 1.0.0
- First public structure of HyperArc-v1-Instruct.
- Two-stage training, data-aware sizing, release gate, export bundle and API.
- `hyperarc` command line, Colab notebook and single-file trainer.
- Training loss is computed in FP32 under mixed precision (seen rounding to BF16 steps on PyTorch 2.14.1).
- Relative run folders no longer break the export self-test.
