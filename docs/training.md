# Training

1. **Data:** load, repair, de-duplicate, audit and split into train, validation and test.
2. **Stage 1:** causal language-model pretraining on your training text (plus optional text you own).
3. **Stage 2:** instruction training with LR reduction and early stopping on validation loss.
4. **Evaluation:** the test split is used only after training.

## Checkpoints and resume
| File | Purpose | Saved |
|---|---|---|
| `..._pretrain_latest.pt` | Resume stage 1 | every 50 steps |
| `..._latest.pt` | Resume stage 2 | every 100 steps and at clean finish |
| `..._checkpoint.pt` | Best / final model | on improvement and at the end |

`hyperarc train` resumes automatically from the run folder. Data and settings must match; use a new run folder otherwise.

## Release gate
Production export needs every automatic check to pass (including arithmetic, code, format and safety-refusal diagnostics, leakage checks, and at least 30 test examples) **and** `--approve-release`. Small models often fail; you then get a research-only bundle.

## Multiple GPUs
`hyperarc train --gpus 4 --config configs/default.env`. The hyperparameter search and chat are skipped.
