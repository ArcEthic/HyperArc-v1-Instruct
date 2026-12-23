<div align="center">

# HyperArc-v1-Instruct

**Train a compact instruction model from random initialization, evaluate it honestly, and ship it behind a release gate.**

[![CI](https://github.com/ArcEthic/HyperArc-v1-Instruct/actions/workflows/ci.yml/badge.svg)](https://github.com/ArcEthic/HyperArc-v1-Instruct/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArcEthic/HyperArc-v1-Instruct/blob/main/jupyter-single-file/HyperArc_v1_Instruct.ipynb)

</div>

## Highlights
- **Architecture:** RMSNorm, rotary embeddings, grouped-query attention, SwiGLU, tied embeddings, KV cache.
- **AutoPilot:** model size, batch size and step count chosen from your data and GPU.
- **Two-stage training:** language-model pretraining, then instruction training.
- **Safe to interrupt:** atomic checkpoints with backups and resume.
- **Release gate:** automatic checks plus explicit human approval.
- **Deployable:** each export has a CLI, FastAPI server, Dockerfile and checksums.

```mermaid
flowchart LR
    A[JSONL or Hugging Face] --> B[Audit and split] --> C[Tokenizer and sizing]
    C --> D[Stage 1: pretraining] --> E[Stage 2: instruction] --> F[Evaluation and release gate] --> G[Export and API]
```

## Quick start
Requires Python 3.10+ and a CUDA (or ROCm) GPU. There is no CPU training.

**Jupyter or Colab:** use [`jupyter-single-file/`](jupyter-single-file), or click the Colab badge above.

**Command line:**
```bash
git clone https://github.com/ArcEthic/HyperArc-v1-Instruct.git
cd HyperArc-v1-Instruct
python -m pip install -e ".[all]"

# 1. Check the pipeline on your GPU
python scripts/make_smoke_data.py
hyperarc train --config configs/smoke_test.env

# 2. Train on your data
hyperarc train --config configs/default.env     # data/train.jsonl
hyperarc train --config configs/full_data.env   # plus corpus.txt and preferences.jsonl
```

**Single file:** `python jupyter-single-file/hyperarc_v1_instruct.py` (settings via `HYPERARC_*` variables).

## Data format
`data/train.jsonl`, one object per line:
```json
{"user": "What does a keyword argument improve? [topic: Python Functions]", "assistant": "It identifies a parameter by name, making calls clearer and allowing arguments to be supplied in a different order."}
```
Optional: `corpus.txt` (plain paragraphs) and `preferences.jsonl` (`prompt`, `chosen`, `rejected`). See the [data format guide](docs/data-format.md) and [`data/examples/`](data/examples).

## Repository layout
```text
src/hyperarc/          package: CLI, assembly, and the pipeline stages
  pipeline/core/       environment, settings, utilities, runtime
  pipeline/data/       dataset audits, corpus, tokenizers
  pipeline/model/      architecture, resume, sizing, self-tests
  pipeline/training/   tuning, optimizer, stage 1, stage 2
  pipeline/release/    export, release gate, report, tests, chat
jupyter-single-file/   for Jupyter and Colab users: notebook and single-file trainer
configs/               ready-made run settings
scripts/               sync, smoke data, data preview
tests/                 checks that run without a GPU
docs/                  guides
```

## Documentation
| Guide | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Model design and size profiles |
| [Training](docs/training.md) | Stages, checkpoints, resume, release gate |
| [Configuration](docs/configuration.md) | Every environment variable |
| [Data format](docs/data-format.md) | JSONL schema |
| [Deployment](docs/deployment.md) | Export bundle and API |
| [Project structure](docs/project-structure.md) | How the source is organised |
| [Troubleshooting](docs/troubleshooting.md) | Common problems |
| [Model card](docs/model-card.md) | Intended use and limits |

## Scope and limitations
HyperArc-v1 learns only from the data you give it. It is not a pretrained foundation model, and low loss does not show that answers are correct or safe. No pretrained weights or benchmark results are published in this repository.

---

## About ArcEthic
HyperArc-v1 is built by **ArcEthic**, an independent research and development lab building foundational software, developer tools and experimental systems.

- **Website:** [arcethic.ct.ws](https://arcethic.ct.ws)
- **GitHub:** [@ArcEthic](https://github.com/ArcEthic)
- **Hugging Face:** [huggingface.co/ArcEthic](https://huggingface.co/ArcEthic)
- **Contact:** arcethic.official@gmail.com

Copyright 2026 ArcEthic. Released under the [Apache License 2.0](LICENSE).
