# ----------------------------- Settings -------------------------------------
# AUTO_PILOT_MODE is the default. Set HYPERARC_AUTO_PILOT=0 to keep the
# explicitly edited values below as the source of truth (manual/override mode).
AUTO_PILOT_MODE = os.getenv("HYPERARC_AUTO_PILOT", "1").strip().lower() not in {"0", "false", "no", "off"}
# Dataset source: auto prefers DATA_PATH when it exists, otherwise uses the
# optional Hugging Face dataset ID. Set to "local" or "huggingface" to force it.
DATA_SOURCE_MODE = os.getenv("HYPERARC_DATA_SOURCE", "auto").strip().lower()
# Colab mode restores familiar /content defaults; other environments stay portable.
# HYPERARC_RUN_DIR overrides either default, including to persistent Drive storage.
_DEFAULT_RUN_DIR = Path("/content/hyperarc_v1_runs") if COLAB_MODE else (Path.cwd() / "hyperarc_v1_runs")
RUN_DIR = Path(os.getenv("HYPERARC_RUN_DIR", str(_DEFAULT_RUN_DIR))).expanduser()
RUN_DIR.mkdir(parents=True, exist_ok=True)

def _configured_path(env_name, default_name):
    """Return an env-overridable path and ensure its parent directory exists."""
    value = os.getenv(env_name, "").strip()
    path = Path(value).expanduser() if value else (RUN_DIR / default_name)
    # These settings may point to individual artifacts or export/registry folders;
    # create only the parent, leaving directory creation to the owning subsystem.
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)

HF_DATASET_ID = os.getenv("HYPERARC_HF_DATASET_ID", "").strip()
HF_DATASET_CONFIG = os.getenv("HYPERARC_HF_DATASET_CONFIG", "").strip() or None
HF_DATASET_SPLIT = os.getenv("HYPERARC_HF_DATASET_SPLIT", "train").strip() or "train"
HF_DATASET_TOKEN = os.getenv("HF_TOKEN", "").strip() or None
HF_DATASET_STREAMING = os.getenv("HYPERARC_HF_STREAMING", "1").strip().lower() in {"1", "true", "yes", "on"}
HF_DATASET_MAX_RECORDS = int(os.getenv("HYPERARC_HF_MAX_RECORDS", "0") or 0)  # 0 = no record-count cap
AUTO_TARGET_DATA_PASSES = float(os.getenv("HYPERARC_TARGET_DATA_PASSES", "4.0") or 4.0)
AUTO_MAX_TRAIN_STEPS = int(os.getenv("HYPERARC_MAX_TRAIN_STEPS", "0") or 0)  # 0 = no arbitrary step ceiling; set a positive value to cap manually
AUTO_MIN_TRAIN_STEPS = int(os.getenv("HYPERARC_MIN_TRAIN_STEPS", "20") or 20)

SEED = 42
TRAIN_STEPS = 500                 # Manual-mode value; AutoPilot recalculates from inspected data.
REQUESTED_BATCH_SIZE = 8          # AutoPilot may reduce this to fit the current GPU.
TARGET_EFFECTIVE_BATCH = 16       # Maintained approximately via gradient accumulation.
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WARMUP_STEPS = 30
LOG_EVERY = 25
BLOCK_SIZE = 384
D_MODEL = 128
N_HEADS = 4
N_KV_HEADS = 2
N_LAYERS = 4
DROPOUT = 0.05
WEIGHT_DECAY = 0.1
GRAD_CLIP_NORM = 1.0

# Quality/data controls.
AUTO_SUBWORD_TOKENIZER = True     # BPE generally uses context more efficiently than characters.
BPE_VOCAB_SIZE = 4096
VALIDATION_FRACTION = 0.10
TEST_FRACTION = 0.10                # Held-out test set is never used by hyperparameter selection.
MAX_EVAL_BATCHES = 20               # Fixed, repeatable validation subset for predictable runtime.
MAX_EXAMPLE_CHARS = int(os.getenv("HYPERARC_MAX_EXAMPLE_CHARS", "200000") or 200000)  # Per-record safety limit; override for long samples.
MAX_NEAR_DUPLICATE_PAIRS = 50_000   # Bounds lexical similarity diagnostics on large datasets.
NEAR_DUPLICATE_JACCARD = 0.82       # Lexical proxy only; not a semantic embedding model.

# Adaptive controller and safe resource tuning.
AUTO_TRAIN_CONTROLLER = True
AUTO_LR_REDUCE_AFTER = 3
AUTO_STOP_AFTER = 10
AUTO_LR_FACTOR = 0.5
MAX_AUTO_LR_REDUCTIONS = 4
AUTO_TUNE_MICROBATCH = True

# Two-stage training uses ONLY your own data. No model weights or datasets are
# downloaded. Stage 1 learns from corpus.txt plus the TRAIN split of train.jsonl.
RUN_TWO_STAGE_TRAINING = True
PRETRAIN_TEXT_PATH = os.getenv("HYPERARC_PRETRAIN_TEXT_PATH", "").strip() or None
PRETRAIN_MAX_CHARS = int(os.getenv("HYPERARC_PRETRAIN_MAX_CHARS", "0") or 0)  # 0=RAM-aware auto cap; negative=unbounded.
PRETRAIN_MAX_TOKENS_REQUESTED = int(os.getenv("HYPERARC_PRETRAIN_MAX_TOKENS", "0") or 0)  # 0=RAM-aware auto cap; negative=unbounded.
PRETRAIN_MAX_TOKENS = PRETRAIN_MAX_TOKENS_REQUESTED
PRETRAIN_MAX_STEPS = int(os.getenv("HYPERARC_PRETRAIN_MAX_STEPS", "0") or 0)  # 0=autopilot-sized; positive=optional manual ceiling.
PRETRAIN_EPOCHS = 3             # Approximate passes over packed training sequences.
PRETRAIN_LEARNING_RATE = 2e-4
PRETRAIN_MIN_LEARNING_RATE = 2e-5
PRETRAIN_LOG_EVERY = 25
PRETRAIN_CHECKPOINT_EVERY = 50
RESUME_PRETRAINING = os.getenv("HYPERARC_RESUME_PRETRAINING", "0").strip().lower() in {"1", "true", "yes", "on"}      # True resumes stage 1 from PRETRAIN_LATEST_PATH.
PRETRAIN_LATEST_PATH = _configured_path("HYPERARC_PRETRAIN_LATEST_PATH", "hyperarc_v1_autopilot_pretrain_latest.pt")
PRETRAIN_BEST_PATH = _configured_path("HYPERARC_PRETRAIN_BEST_PATH", "hyperarc_v1_autopilot_pretrain_best.pt")

# Data-aware model sizing.
AUTO_SIZE_MODEL_BY_DATA = True
AUTO_ADAPT_BPE_VOCAB_BY_DATA = True
DATA_AWARE_TOKEN_SCAN_CAP = int(os.getenv("HYPERARC_DATA_SCAN_TOKEN_CAP", "0") or 0)  # 0 = inspect all instruction data
AUTO_SIZE_MIN_TOKENS_PER_PARAMETER = 2.0
AUTO_SIZE_MAX_TRAINING_FLOPS = 0.0
AUTO_SIZE_ESTIMATED_FLOPS_PER_SECOND = 0.0
AUTO_SIZE_USE_PRIOR_OVERFIT_SIGNAL = True
RUN_MULTI_SEED_TRAINING_REPLICATES = False
MULTI_SEED_REPLICATE_SEEDS = [41, 42, 43]
MULTI_SEED_REPLICATE_STEPS = 8
AUTO_ACTIVATION_CHECKPOINTING = True
AUTO_MODEL_SIZE_RECOMMENDATION = True
USE_KV_CACHE = True
RUN_QUALITY_BENCHMARKS = True
QUALITY_BENCHMARK_MAX_NEW_TOKENS = 48
RUN_HPARAM_SEARCH = True
HPARAM_EARLY_PRUNE = True
HPARAM_PRUNE_MARGIN_CE = 0.40
HPARAM_SWEEP_STEPS = 8
HPARAM_SWEEP_TRIALS = [
    {"learning_rate": 1.5e-4, "weight_decay": 0.10},
    {"learning_rate": 3.0e-4, "weight_decay": 0.10},
    {"learning_rate": 4.5e-4, "weight_decay": 0.05},
]

# Checkpointing. LATEST is for exact resume; FINAL/BEST is the best validation model.
_DEFAULT_DATA_PATH = Path("/content/train.jsonl") if COLAB_MODE else (Path.cwd() / "train.jsonl")
DATA_PATH = str(Path(os.getenv("HYPERARC_DATA_PATH", str(_DEFAULT_DATA_PATH)).strip() or str(_DEFAULT_DATA_PATH)).expanduser())
SAVE_PATH = _configured_path("HYPERARC_SAVE_PATH", "hyperarc_v1_autopilot_checkpoint.pt")
LATEST_PATH = _configured_path("HYPERARC_LATEST_PATH", "hyperarc_v1_autopilot_latest.pt")
REPORT_PATH = _configured_path("HYPERARC_REPORT_PATH", "hyperarc_v1_autopilot_report.json")
DATASET_MANIFEST_PATH = _configured_path("HYPERARC_DATASET_MANIFEST_PATH", "hyperarc_v1_dataset_manifest.json")
CHECKPOINT_EVERY = 100
RESUME_TRAINING = os.getenv("HYPERARC_RESUME_TRAINING", "0").strip().lower() in {"1", "true", "yes", "on"}           # Set True to resume from LATEST_PATH on a later run.
EXPORT_DIR = _configured_path("HYPERARC_EXPORT_DIR", "hyperarc_v1_export")
EXPORT_BUNDLE_PATH = _configured_path("HYPERARC_EXPORT_BUNDLE_PATH", "hyperarc_v1_export.zip")

# Runtime flags. Keep the original architecture; these affect execution only.
USE_TF32 = True
USE_TORCH_COMPILE = False
USE_FUSED_ADAMW = True
TOKEN_BASED_LR_SCHEDULE = True
MAX_TRAINING_WALL_SECONDS = 0.0
TRAINING_DIAGNOSTICS_PATH = _configured_path("HYPERARC_TRAINING_DIAGNOSTICS_PATH", "hyperarc_v1_training_diagnostics.json")
EXPERIMENT_LEDGER_PATH = _configured_path("HYPERARC_EXPERIMENT_LEDGER_PATH", "hyperarc_v1_experiment_ledger.jsonl")
EXPERIMENT_WALL_BUDGET_SECONDS = 1800.0
RUN_MULTI_SEED_EVAL = True
REQUIRE_RELEASE_GATE_FOR_EXPORT = True
HUMAN_APPROVE_PRODUCTION_RELEASE = os.getenv("HYPERARC_APPROVE_RELEASE", "0").strip().lower() in {"1", "true", "yes", "on"}  # Flip True after reviewing your first run's report.

EXPORT_RESEARCH_BUNDLE_ON_BLOCK = True
RESEARCH_EXPORT_DIR = _configured_path("HYPERARC_RESEARCH_EXPORT_DIR", "hyperarc_v1_research_export")
RESEARCH_EXPORT_BUNDLE_PATH = _configured_path("HYPERARC_RESEARCH_EXPORT_BUNDLE_PATH", "hyperarc_v1_research_export.zip")
RELEASE_POLICY_VERSION = "1.0"
RELEASE_MIN_HELDOUT_EXAMPLES = 30
ENABLE_CPU_INT8_EXPERIMENTAL = False
ENABLE_API_DOCS = False

# ----------------------- Next-generation optional integrations ----------------
RUN_MODEL_QUALITY_LAB = True
MODEL_QUALITY_LAB_MAX_EXAMPLES = 12
MODEL_QUALITY_LAB_MAX_NEW_TOKENS = 48
ENABLE_MODEL_REGISTRY = True
MODEL_REGISTRY_DIR = _configured_path("HYPERARC_MODEL_REGISTRY_DIR", "hyperarc_v1_model_registry")

ENABLE_STRUCTURED_OUTPUT_TOOLS = True
RUN_LORA_ADAPTER_EXPERIMENT = True
LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_DROPOUT = 0.05
LORA_ADAPTER_STEPS = 50
LORA_ADAPTER_BATCH_SIZE = 4
LORA_ADAPTER_LR = 1.0e-4
LORA_TARGET_MODULES = ("q_proj", "v_proj", "o_proj", "up_proj", "down_proj")
LORA_ADAPTER_PATH = _configured_path("HYPERARC_LORA_ADAPTER_PATH", "hyperarc_v1_lora_adapter.pt")

# Preference data is JSONL: {"prompt":"...", "chosen":"...", "rejected":"..."}.
RUN_PREFERENCE_OPTIMIZATION = True
_DEFAULT_PREFERENCE_DATA_PATH = Path("/content/preferences.jsonl") if COLAB_MODE else (Path.cwd() / "preferences.jsonl")
PREFERENCE_DATA_PATH = os.getenv("HYPERARC_PREFERENCE_DATA_PATH", str(_DEFAULT_PREFERENCE_DATA_PATH)).strip()
PREFERENCE_STEPS = 50
PREFERENCE_BATCH_SIZE = 2
PREFERENCE_LEARNING_RATE = 1.0e-5
PREFERENCE_BETA = 0.1
PREFERENCE_CANDIDATE_PATH = _configured_path("HYPERARC_PREFERENCE_CANDIDATE_PATH", "hyperarc_v1_preference_candidate.pt")
PROMOTE_PREFERENCE_CANDIDATE_IF_HELDOUT_IMPROVES = False  # Explicit opt-in; validation non-regression guard also applies.
PREFERENCE_MAX_EXAMPLES = 5000
PREFERENCE_PROMOTION_MAX_VALIDATION_CE_REGRESSION = 0.005  # Nats/token; candidate must stay within this margin.

NEXTGEN_FEATURES_VERSION = "1.0.0"
API_MAX_PROMPT_CHARS = 12_000
API_MAX_BATCH_PROMPTS = 32
API_MAX_BATCH_TOTAL_CHARS = 60_000
API_QUEUE_MAXSIZE = 128
API_MAX_BATCH_SIZE = 8
API_BATCH_WAIT_MS = 8
API_QUEUE_TIMEOUT_SECONDS = 10.0
API_GENERATION_TIMEOUT_SECONDS = 60.0
API_REQUESTS_PER_MINUTE = 60
API_MAX_CONCURRENT_STREAMS = 1
ENABLE_DISTRIBUTED_TRAINING = True

SYSTEM_PREFIX = "User: "
ASSISTANT_PREFIX = "\nAssistant: "
END_MARKER = "\n<END>\n"
END_TOKEN = "<END>"



