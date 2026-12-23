# ----------------------------- Reproducibility ------------------------------
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
try:
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = bool(USE_TF32)
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = bool(USE_TF32)
    if hasattr(torch, "set_float32_matmul_precision") and USE_TF32:
        torch.set_float32_matmul_precision("high")
except Exception:
    pass

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
DISTRIBUTED = WORLD_SIZE > 1 and ENABLE_DISTRIBUTED_TRAINING
if WORLD_SIZE > 1 and not ENABLE_DISTRIBUTED_TRAINING:
    raise RuntimeError("WORLD_SIZE > 1 but ENABLE_DISTRIBUTED_TRAINING=False. Use one process or enable DDP.")
if DISTRIBUTED:
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed mode currently requires CUDA/NCCL; CPU multi-process DDP is not enabled.")
    if not torch.distributed.is_available():
        raise RuntimeError("This PyTorch build does not include torch.distributed.")
    torch.cuda.set_device(LOCAL_RANK)
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
IS_MAIN_PROCESS = (RANK == 0)
DEVICE = "cuda"  # This release intentionally has no CPU training path.
if torch.cuda.device_count() < 1:
    raise RuntimeError("PyTorch reports CUDA compatibility but exposes no visible GPU. Check driver/runtime/device visibility.")
if not (0 <= LOCAL_RANK < torch.cuda.device_count()):
    if DISTRIBUTED:
        raise RuntimeError(f"LOCAL_RANK={LOCAL_RANK} is outside visible GPU range 0..{torch.cuda.device_count()-1}.")
    LOCAL_RANK = 0
    RANK = 0
    IS_MAIN_PROCESS = True
GPU_NAME = torch.cuda.get_device_name(LOCAL_RANK)
GPU_VRAM_GIB = torch.cuda.get_device_properties(LOCAL_RANK).total_memory / (1024 ** 3)
try:
    _gpu_free_bytes, _gpu_total_bytes = torch.cuda.mem_get_info(LOCAL_RANK)
    GPU_AVAILABLE_VRAM_GIB = min(GPU_VRAM_GIB, max(0.0, float(_gpu_free_bytes) / (1024 ** 3)))
except Exception:
    # Older PyTorch builds may not expose mem_get_info(device); fall back to total VRAM.
    GPU_AVAILABLE_VRAM_GIB = GPU_VRAM_GIB
BF16_AVAILABLE = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
AMP_DTYPE = torch.bfloat16 if BF16_AVAILABLE else torch.float16
AMP_NAME = "BF16" if BF16_AVAILABLE else "FP16"
if IS_MAIN_PROCESS:
    _gpu_backend_name = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
    print(f"Device: {_gpu_backend_name} GPU | GPU: {GPU_NAME} | VRAM total/available: {GPU_VRAM_GIB:.1f}/{GPU_AVAILABLE_VRAM_GIB:.1f} GiB | AMP: {AMP_NAME} | ranks={WORLD_SIZE}")


def safe_torch_load_checkpoint(path, map_location="cpu"):
    """Load a trusted local checkpoint, falling back to its previous atomic-save backup."""
    candidates = [str(path), str(path) + ".bak"]
    errors = []
    for candidate in candidates:
        if not os.path.isfile(candidate):
            continue
        try:
            try:
                obj = torch.load(candidate, map_location=map_location, weights_only=False)
            except TypeError:
                obj = torch.load(candidate, map_location=map_location)
            if not isinstance(obj, dict) or not ("model_state_dict" in obj or "model_weights" in obj):
                raise ValueError("Checkpoint is not a recognized HyperArc-v1 dictionary.")
            if candidate != str(path) and IS_MAIN_PROCESS:
                print(f"WARNING: primary checkpoint could not be loaded; recovered backup: {candidate}")
            return obj
        except Exception as exc:
            errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Could not load checkpoint or backup. Only load checkpoints you trust. Details: " + " | ".join(errors))


def atomic_save_checkpoint(obj, path):
    """Atomic checkpoint replacement; retain one previous generation as .bak."""
    checkpoint_started = time.perf_counter()
    if not IS_MAIN_PROCESS:
        return
    path = str(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temp_path = path + ".tmp"
    backup_path = path + ".bak"
    try:
        with open(temp_path, "wb") as handle:
            torch.save(obj, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if os.path.exists(path):
            backup_tmp = backup_path + ".tmp"
            shutil.copy2(path, backup_tmp)
            with open(backup_tmp, "rb") as handle:
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
            os.replace(backup_tmp, backup_path)
        os.replace(temp_path, path)
    finally:
        for leftover in (temp_path, backup_path + ".tmp"):
            try:
                if os.path.exists(leftover):
                    os.remove(leftover)
            except OSError:
                pass
        if "TRAINING_DIAGNOSTICS" in globals():
            TRAINING_DIAGNOSTICS["time_breakdown_seconds"]["checkpoint_io"] += max(0.0, time.perf_counter() - checkpoint_started)


def autocast_context():
    if DEVICE == "cuda":
        return torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=True)
    return contextlib.nullcontext()


def make_grad_scaler():
    enabled = DEVICE == "cuda" and AMP_DTYPE == torch.float16
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def is_oom_error(exc):
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

