# Configuration

Set variables in your shell or a `configs/*.env` file (shell values win). Model and optimizer defaults live in `src/hyperarc/pipeline/core/s02_settings.py`.

| Variable | Meaning |
|---|---|
| `HYPERARC_ALLOW_INSECURE_REMOTE` | `1` allows remote access without a token (trusted networks only) |
| `HYPERARC_API_TOKEN` | Bearer token for the exported API |
| `HYPERARC_APPROVE_RELEASE` | `1` is your release sign-off |
| `HYPERARC_AUTO_PILOT` | `0` uses the manual values in settings |
| `HYPERARC_COLAB_MODE` | `auto`, `true` or `false` |
| `HYPERARC_DATASET_MANIFEST_PATH` | Override path of the dataset manifest |
| `HYPERARC_DATA_PATH` | Local JSONL file |
| `HYPERARC_DATA_SCAN_TOKEN_CAP` | Tokens scanned for sizing, 0 = all |
| `HYPERARC_DATA_SOURCE` | `auto`, `local` or `huggingface` |
| `HYPERARC_EXPERIMENT_LEDGER_PATH` | Override path of the experiment ledger |
| `HYPERARC_EXPORT_BUNDLE_PATH` | Override path of the export bundle |
| `HYPERARC_EXPORT_DIR` | Override path of the export |
| `HYPERARC_GPU_MEMORY_FRACTION` | Share of free VRAM used for sizing |
| `HYPERARC_HF_DATASET_CONFIG` | Dataset config |
| `HYPERARC_HF_DATASET_ID` | Hugging Face dataset, `owner/name` |
| `HYPERARC_HF_DATASET_SPLIT` | Dataset split |
| `HYPERARC_HF_MAX_RECORDS` | Record cap, 0 = none |
| `HYPERARC_HF_STREAMING` | Stream the dataset |
| `HYPERARC_LATEST_PATH` | Override path of the latest |
| `HYPERARC_LORA_ADAPTER_PATH` | Override path of the lora adapter |
| `HYPERARC_MAX_EXAMPLE_CHARS` | Per-record size limit |
| `HYPERARC_MAX_TRAIN_STEPS` | Step cap, 0 = none |
| `HYPERARC_MIN_TRAIN_STEPS` | Minimum steps |
| `HYPERARC_MODEL_REGISTRY_DIR` | Override path of the model registry |
| `HYPERARC_PREFERENCE_CANDIDATE_PATH` | Override path of the preference candidate |
| `HYPERARC_PREFERENCE_DATA_PATH` | Preference JSONL |
| `HYPERARC_PRETRAIN_BEST_PATH` | Override path of the pretrain best |
| `HYPERARC_PRETRAIN_LATEST_PATH` | Override path of the pretrain latest |
| `HYPERARC_PRETRAIN_MAX_CHARS` | 0 = RAM-aware, negative = unlimited |
| `HYPERARC_PRETRAIN_MAX_STEPS` | Stage-1 cap, 0 = automatic |
| `HYPERARC_PRETRAIN_MAX_TOKENS` | 0 = RAM-aware, negative = unlimited |
| `HYPERARC_PRETRAIN_TEXT_PATH` | Extra text you own for stage 1 |
| `HYPERARC_REPORT_PATH` | Override path of the report |
| `HYPERARC_RESEARCH_EXPORT_BUNDLE_PATH` | Override path of the research export bundle |
| `HYPERARC_RESEARCH_EXPORT_DIR` | Override path of the research export |
| `HYPERARC_RESUME_PRETRAINING` | `1` resumes stage 1 (set by the CLI) |
| `HYPERARC_RESUME_TRAINING` | `1` resumes stage 2 (set by the CLI) |
| `HYPERARC_RUN_DIR` | Folder for all outputs |
| `HYPERARC_SAVE_PATH` | Override path of the save |
| `HYPERARC_TARGET_DATA_PASSES` | Passes over training examples |
| `HYPERARC_TRAINING_DIAGNOSTICS_PATH` | Override path of the training diagnostics |
