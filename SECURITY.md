# Security

Report vulnerabilities privately to **arcethic.official@gmail.com**, not in public issues.

- Resuming a run loads checkpoints with `torch.load(..., weights_only=False)`, which can execute code. **Only load checkpoints you created or fully trust.**
- Keep `HF_TOKEN` and `HYPERARC_API_TOKEN` out of git.
- Expose the exported API only behind TLS and a reverse proxy.
