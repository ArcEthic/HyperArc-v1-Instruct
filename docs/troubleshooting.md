# Troubleshooting

| Problem | What to do |
|---|---|
| "GPU-only" error | Use a GPU runtime and a CUDA or ROCm PyTorch build. |
| Out of memory | Free the GPU. The trainer also halves the microbatch and retries. |
| Resume mismatch | Restore the same data and settings, or use a new run folder. |
| Production export blocked | Read `release_gate` in the report. |
| Sync check fails | Run `python scripts/sync.py` and commit. |
