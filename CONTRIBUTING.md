# Contributing

1. Fork, branch, and run `pip install --no-deps -e .`
2. Edit the stage files in `src/hyperarc/pipeline/`. Do not edit the single file or notebook source cells directly.
3. Run `python scripts/sync.py`, then `python -m unittest discover -s tests`.
4. Open a pull request.

Contributions are accepted under the Apache License 2.0.

CI has no GPU. If you change the model or training, include results from a real GPU run.
