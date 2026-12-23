# ----------------------------- Safe GPU microbatch tuning --------------------
def auto_tune_microbatch(requested, training_examples, tokenizer_obj):
    requested = max(1, min(int(requested), len(training_examples)))
    if DEVICE != "cuda" or not AUTO_TUNE_MICROBATCH:
        return requested
    model.train()
    # Probe with long examples first: a batch of the longest sequences is a
    # conservative proxy for the activation memory that the real loop needs.
    long_examples = sorted(training_examples, key=lambda ex: len(ex[0]), reverse=True)
    candidate = requested
    while candidate >= 1:
        batch = long_examples[:candidate]
        x, y = collate(batch, tokenizer_obj)
        x, y = x.to(DEVICE), y.to(DEVICE)
        try:
            model.zero_grad(set_to_none=True)
            with autocast_context():
                _, loss = model(x, y)
            loss.backward()
            model.zero_grad(set_to_none=True)
            del x, y, loss
            torch.cuda.empty_cache()
            print(f"AutoPilot memory probe: microbatch={candidate} passed.")
            return candidate
        except RuntimeError as exc:
            model.zero_grad(set_to_none=True)
            if not is_oom_error(exc):
                raise
            print(f"AutoPilot memory probe: microbatch={candidate} ran out of memory; backing off.")
            candidate = candidate // 2
            try:
                del loss
            except UnboundLocalError:
                pass
            del x, y
            torch.cuda.empty_cache()
    return 1


_memory_probe_examples = pretrain_train_examples if (RUN_TWO_STAGE_TRAINING and resume_obj is None and pretrain_train_examples) else train_examples
MICROBATCH_SIZE = auto_tune_microbatch(REQUESTED_BATCH_SIZE, _memory_probe_examples, tokenizer)
GRAD_ACCUM_STEPS = max(1, math.ceil(TARGET_EFFECTIVE_BATCH / MICROBATCH_SIZE))
print(f"Effective batch target: {TARGET_EFFECTIVE_BATCH} | microbatch={MICROBATCH_SIZE} | gradient accumulation={GRAD_ACCUM_STEPS}")

# Rank-local sampler creates distinct microbatches under DDP; single-GPU behaviour is unchanged.
TRAIN_RNG = random.Random(SEED + 7919 * RANK)
def sample_training_batch(dataset, count):
    return TRAIN_RNG.sample(dataset, min(int(count), len(dataset)))

# ---------------------- Compute-aware scheduling and profiling ----------------
TRAINING_DIAGNOSTICS = {
    "steps": [],
    "gpu_samples": [],
    "optimizer": {"requested_fused_adamw": bool(USE_FUSED_ADAMW), "actual_fused_adamw": None},
    "lr_schedule": "token-based cosine" if TOKEN_BASED_LR_SCHEDULE else "step-based cosine",
    "wall_budget_seconds": float(MAX_TRAINING_WALL_SECONDS),
    "attention_backend": "torch.nn.functional.scaled_dot_product_attention (PyTorch selects a supported backend)",
    "requested_fused_adamw": bool(USE_FUSED_ADAMW),
    "optional_cpu_int8_experiment_enabled": bool(ENABLE_CPU_INT8_EXPERIMENTAL),
    "time_breakdown_seconds": {
        "training_steps": 0.0, "evaluation": 0.0, "checkpoint_io": 0.0,
        "hyperparameter_search": 0.0, "inference_benchmark": 0.0,
    },
}

def scheduled_learning_rate(step, total_steps, base_lr, min_lr, warmup_steps, tokens_seen, token_budget):
    """Warmup by step, then cosine decay by seen target tokens (or by steps as fallback)."""
    warmup_steps = max(1, int(warmup_steps))
    total_steps = max(1, int(total_steps))
    if step <= warmup_steps:
        return float(base_lr) * int(step) / warmup_steps
    if TOKEN_BASED_LR_SCHEDULE and token_budget and int(token_budget) > 0:
        warmup_token_budget = float(token_budget) * min(warmup_steps, total_steps) / total_steps
        numerator = max(0.0, float(tokens_seen) - warmup_token_budget)
        denominator = max(1.0, float(token_budget) - warmup_token_budget)
        progress = min(1.0, numerator / denominator)
    else:
        progress = min(1.0, max(0.0, (int(step) - warmup_steps) / max(1, total_steps - warmup_steps)))
    return float(min_lr) + 0.5 * (float(base_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * progress))

def sample_gpu_telemetry():
    """Best-effort GPU telemetry; missing nvidia-smi is reported, never fatal."""
    if DEVICE != "cuda":
        return {"available": False, "reason": "CUDA unavailable"}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=2, check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return {"available": False, "reason": "nvidia-smi query unavailable"}
        first = result.stdout.strip().splitlines()[LOCAL_RANK if LOCAL_RANK < len(result.stdout.strip().splitlines()) else 0]
        cols = [x.strip() for x in first.split(",")]
        def _as_float(idx):
            try: return float(cols[idx]) if len(cols) > idx and cols[idx] not in ("[N/A]", "N/A") else None
            except Exception: return None
        return {"available": True, "gpu_utilization_percent": _as_float(0), "memory_used_mib": _as_float(1), "memory_total_mib": _as_float(2), "power_watts": _as_float(3)}
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

def _record_step_diagnostic(stage, step, step_seconds, tokens, gradient_norm, optimizer_step_skipped, lr, amp_scale):
    record = {
        "stage": str(stage), "step": int(step), "elapsed_seconds": round(float(step_seconds), 6),
        "target_tokens_processed": int(tokens),
        "target_tokens_per_second": round(int(tokens) / max(1e-9, float(step_seconds)), 3),
        "gradient_norm_before_clip": (float(gradient_norm) if gradient_norm is not None and math.isfinite(float(gradient_norm)) else None),
        "optimizer_step_skipped_by_grad_scaler": bool(optimizer_step_skipped),
        "learning_rate": float(lr), "grad_scaler_scale": float(amp_scale),
    }
    TRAINING_DIAGNOSTICS["steps"].append(record)
    TRAINING_DIAGNOSTICS["time_breakdown_seconds"]["training_steps"] += max(0.0, float(step_seconds))
    if DEVICE == "cuda" and len(TRAINING_DIAGNOSTICS["steps"]) % 50 == 0:
        sample = sample_gpu_telemetry()
        sample["step"] = int(step)
        TRAINING_DIAGNOSTICS["gpu_samples"].append(sample)
    # Keep the report bounded during very long runs. Full loss history remains in the regular report.
    if len(TRAINING_DIAGNOSTICS["steps"]) > 20_000:
        del TRAINING_DIAGNOSTICS["steps"][:5_000]

def _wall_budget_exceeded():
    return bool(MAX_TRAINING_WALL_SECONDS and MAX_TRAINING_WALL_SECONDS > 0 and (time.time() - FULL_RUN_STARTED) >= MAX_TRAINING_WALL_SECONDS)

