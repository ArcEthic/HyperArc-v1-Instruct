# -------------------------- Stage 1: causal LM -------------------------------
pretraining_metrics = {
    "enabled": bool(RUN_TWO_STAGE_TRAINING),
    "completed_steps": 0,
    "planned_steps": 0,
    "initial_validation_loss": None,
    "best_validation_loss": None,
    "final_validation_loss": None,
    "train_tokens_available": int(pretrain_train_report["tokens"]),
    "validation_tokens_available": int(pretrain_val_report["tokens"]),
    "external_local_corpus": bool(PRETRAIN_TEXT_PATH),
    "resumed": False,
    "history": [],
}
if resume_obj is not None and isinstance(resume_obj.get("two_stage_training"), dict):
    # Preserve Stage-1 metrics when a long Stage-2 run is resumed.
    pretraining_metrics = copy.deepcopy(resume_obj["two_stage_training"])
    pretraining_metrics["resumed"] = True


def evaluate_causal_loss(dataset, batch_size, max_batches=MAX_EVAL_BATCHES):
    """Token-weighted next-token loss for packed, unmasked causal-LM sequences."""
    if not dataset:
        return float("nan"), 0
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    effective_bs = max(1, min(int(batch_size), len(dataset)))
    subset = dataset[:effective_bs * max_batches]
    try:
        with torch.no_grad():
            for offset in range(0, len(subset), effective_bs):
                batch = subset[offset:offset + effective_bs]
                x, y = collate(batch, tokenizer)
                x, y = x.to(DEVICE), y.to(DEVICE)
                with autocast_context():
                    logits, _ = model(x)
                valid = y != -100
                n_tokens = int(valid.sum().item())
                if n_tokens:
                    loss_sum = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                        ignore_index=-100, reduction="sum")
                    if torch.isfinite(loss_sum):
                        total_loss += float(loss_sum.item())
                        total_tokens += n_tokens
                del x, y, logits
    finally:
        model.train(was_training)
    if total_tokens == 0:
        return float("nan"), 0
    return total_loss / total_tokens, total_tokens


_evaluate_causal_loss_unprofiled = evaluate_causal_loss
def evaluate_causal_loss(dataset, batch_size, max_batches=MAX_EVAL_BATCHES):
    t0 = time.perf_counter()
    try:
        return _evaluate_causal_loss_unprofiled(dataset, batch_size, max_batches)
    finally:
        TRAINING_DIAGNOSTICS["time_breakdown_seconds"]["evaluation"] += max(0.0, time.perf_counter() - t0)


def save_stage1_payload(path, step, optimizer_obj, scaler_obj, best_state_obj,
                        best_loss, history, planned_steps, include_optimizer=True):
    payload = {
        "format_version": 1,
        "stage": "causal_lm_pretraining",
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "best_model_state_dict": ({k: v.detach().cpu() for k, v in best_state_obj.items()} if best_state_obj is not None else None),
        "tokenizer_state": tokenizer.state_dict(),
        "tokenizer_kind": tokenizer.kind,
        "config": asdict(cfg),
        "pretrain_data_fingerprint": PRETRAIN_DATA_FINGERPRINT,
        "instruction_dataset_fingerprint": DATASET_FINGERPRINT,
        "step": int(step),
        "tokens_seen_pretraining": int(TOKENS_SEEN_PRETRAIN),
        "planned_steps": int(planned_steps),
        "best_validation_loss": float(best_loss) if math.isfinite(best_loss) else None,
        "history": list(history),
        "python_rng_state": random.getstate(),
        "train_rng_state": TRAIN_RNG.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if DEVICE == "cuda" else None,
    }
    if include_optimizer:
        payload["optimizer_state_dict"] = optimizer_obj.state_dict()
        payload["scaler_state_dict"] = scaler_obj.state_dict()
    payload["resume_signature"] = CURRENT_RESUME_SIGNATURE
    atomic_save_checkpoint(payload, path)


if RUN_TWO_STAGE_TRAINING and resume_obj is None:
    effective_stage1_bs = max(1, int(TARGET_EFFECTIVE_BATCH))
    steps_per_epoch = max(1, int(math.ceil(len(pretrain_train_examples) / effective_stage1_bs)))
    _pretrain_epoch_budget = max(1, steps_per_epoch * max(1, int(PRETRAIN_EPOCHS)))
    planned_pretrain_steps = max(1, min(int(PRETRAIN_MAX_STEPS), _pretrain_epoch_budget)) if int(PRETRAIN_MAX_STEPS) > 0 else _pretrain_epoch_budget
    if pretrain_resume_obj is not None:
        planned_pretrain_steps = max(planned_pretrain_steps, int(pretrain_resume_obj.get("planned_steps", planned_pretrain_steps)))
        print(f"\nResuming stage-1 causal LM training from step {pretrain_resume_obj.get('step', 0)}.")
    else:
        print("\nStarting Stage 1/2: causal language-model pretraining from random initialization.")
    pretraining_metrics["planned_steps"] = int(planned_pretrain_steps)
    pretraining_metrics["resumed"] = pretrain_resume_obj is not None
    if pretrain_train_report["tokens"] < 10_000 and not PRETRAIN_TEXT_PATH:
        print("IMPORTANT LIMITATION: stage 1 only sees your own small instruction dataset. It cannot learn broad language knowledge from examples that are not present.")
    elif pretrain_train_report["tokens"] < 10_000:
        print("WARNING: stage-1 corpus contains fewer than 10k tokens; expect very limited general-language learning.")

    pre_optimizer = create_optimizer(model, lr=PRETRAIN_LEARNING_RATE)
    pre_scaler = make_grad_scaler()
    pre_start_step = 0
    pre_history = []
    pre_best_state = None
    pre_best_val = float("inf")
    if pretrain_resume_obj is not None:
        model.load_state_dict(pretrain_resume_obj["model_state_dict"])
        if pretrain_resume_obj.get("optimizer_state_dict"):
            try:
                pre_optimizer.load_state_dict(pretrain_resume_obj["optimizer_state_dict"])
            except Exception as exc:
                print(f"WARNING: stage-1 optimizer state could not be restored ({exc}); using fresh optimizer state.")
        if pretrain_resume_obj.get("scaler_state_dict"):
            try:
                pre_scaler.load_state_dict(pretrain_resume_obj["scaler_state_dict"])
            except Exception:
                pass
        pre_start_step = int(pretrain_resume_obj.get("step", 0))
        TOKENS_SEEN_PRETRAIN = int(pretrain_resume_obj.get("tokens_seen_pretraining", 0))
        if pretrain_resume_obj.get("train_rng_state") is not None:
            try: TRAIN_RNG.setstate(pretrain_resume_obj["train_rng_state"])
            except Exception: pass
        pre_history = list(pretrain_resume_obj.get("history", []))
        previous_pre_best = pretrain_resume_obj.get("best_validation_loss")
        if previous_pre_best is not None and math.isfinite(float(previous_pre_best)):
            pre_best_val = float(previous_pre_best)
        if pretrain_resume_obj.get("best_model_state_dict") is not None:
            pre_best_state = {k: v.detach().cpu().clone() for k, v in pretrain_resume_obj["best_model_state_dict"].items()}
        if pretrain_resume_obj.get("python_rng_state"):
            random.setstate(pretrain_resume_obj["python_rng_state"])
        if pretrain_resume_obj.get("train_rng_state") is not None:
            try: TRAIN_RNG.setstate(pretrain_resume_obj["train_rng_state"])
            except Exception: pass
        if pretrain_resume_obj.get("torch_rng_state") is not None:
            try: torch.set_rng_state(pretrain_resume_obj["torch_rng_state"])
            except Exception: pass
        if DEVICE == "cuda" and pretrain_resume_obj.get("cuda_rng_state") is not None:
            try: torch.cuda.set_rng_state_all(pretrain_resume_obj["cuda_rng_state"])
            except Exception: pass

    pre_initial_val, pre_initial_tokens = evaluate_causal_loss(pretrain_val_examples, min(MICROBATCH_SIZE, 8))
    pretraining_metrics["initial_validation_loss"] = pre_initial_val if math.isfinite(pre_initial_val) else None
    print(f"Stage-1 baseline CE/token: {pre_initial_val:.4f} over {pre_initial_tokens:,} tokens" if math.isfinite(pre_initial_val) else "Stage-1 baseline validation loss unavailable.")
    pre_started = time.time()
    pre_schedule_token_budget = max(1, planned_pretrain_steps * max(1, TARGET_EFFECTIVE_BATCH) * max(1, BLOCK_SIZE))
    pre_optimizer.zero_grad(set_to_none=True)
    pre_stop_step = pre_start_step
    stage1_wall_budget_stop = False
    for pre_step in range(pre_start_step + 1, planned_pretrain_steps + 1):
        if _wall_budget_exceeded():
            stage1_wall_budget_stop = True
            print("Stage 1 stopping cleanly at the configured wall-clock budget.")
            break
        step_started_at = time.perf_counter()
        warmup_steps = min(10, max(1, planned_pretrain_steps // 10))
        pre_lr = scheduled_learning_rate(
            pre_step, planned_pretrain_steps, PRETRAIN_LEARNING_RATE, PRETRAIN_MIN_LEARNING_RATE,
            warmup_steps, TOKENS_SEEN_PRETRAIN, pre_schedule_token_budget,
        )
        for group in pre_optimizer.param_groups:
            group["lr"] = pre_lr

        oom_attempt = 0
        while True:
            oom_attempt += 1
            accumulation = max(1, math.ceil(TARGET_EFFECTIVE_BATCH / MICROBATCH_SIZE))
            pre_optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            attempt_tokens = 0
            try:
                training_model.train()
                prepared_batches = []
                for _ in range(accumulation):
                    batch = sample_training_batch(pretrain_train_examples, MICROBATCH_SIZE)
                    x_cpu, y_cpu = collate(batch, tokenizer)
                    valid_count = int((y_cpu != -100).sum().item())
                    prepared_batches.append((x_cpu, y_cpu, valid_count))
                    attempt_tokens += valid_count
                if attempt_tokens <= 0:
                    raise RuntimeError("Stage-1 accumulation batch contains no valid target tokens.")
                global_attempt_tokens = attempt_tokens
                if DISTRIBUTED:
                    _global_count = torch.tensor([attempt_tokens], dtype=torch.long, device=DEVICE)
                    torch.distributed.all_reduce(_global_count, op=torch.distributed.ReduceOp.SUM)
                    global_attempt_tokens = int(_global_count.item())
                for x_cpu, y_cpu, valid_count in prepared_batches:
                    x, y = x_cpu.to(DEVICE), y_cpu.to(DEVICE)
                    with autocast_context():
                        _, loss = training_model(x, y)
                        if loss is None or not torch.isfinite(loss):
                            raise FloatingPointError("Stage-1 loss became non-finite.")
                        token_weight = valid_count * (WORLD_SIZE if DISTRIBUTED else 1) / global_attempt_tokens
                        scaled_loss = _token_weighted_loss_component(
                            loss, valid_count, global_attempt_tokens, WORLD_SIZE if DISTRIBUTED else 1
                        )
                    pre_scaler.scale(scaled_loss).backward()
                    step_loss += float(loss.detach().float().item()) * token_weight
                    del x, y, loss, scaled_loss
                del prepared_batches
                break
            except RuntimeError as exc:
                pre_optimizer.zero_grad(set_to_none=True)
                try:
                    del prepared_batches
                except UnboundLocalError:
                    pass
                if DEVICE != "cuda" or not is_oom_error(exc) or MICROBATCH_SIZE <= 1 or oom_attempt >= 6:
                    raise
                old_batch = MICROBATCH_SIZE
                MICROBATCH_SIZE = max(1, MICROBATCH_SIZE // 2)
                torch.cuda.empty_cache()
                print(f"Stage-1 OOM recovery at step {pre_step}: microbatch {old_batch} -> {MICROBATCH_SIZE}; retrying.")

        pre_scaler.unscale_(pre_optimizer)
        pre_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        pre_scale_before = float(pre_scaler.get_scale())
        pre_scaler.step(pre_optimizer)
        pre_scaler.update()
        pre_scale_after = float(pre_scaler.get_scale())
        _record_step_diagnostic(
            "causal_lm_pretraining", pre_step, time.perf_counter() - step_started_at, attempt_tokens,
            float(pre_grad_norm) if torch.is_tensor(pre_grad_norm) else pre_grad_norm,
            pre_scale_after < pre_scale_before, pre_lr, pre_scale_after,
        )
        pre_optimizer.zero_grad(set_to_none=True)
        TOKENS_SEEN_PRETRAIN += attempt_tokens
        pre_stop_step = pre_step

        should_eval_pre = (pre_step == 1 or pre_step % PRETRAIN_LOG_EVERY == 0 or pre_step == planned_pretrain_steps)
        if should_eval_pre:
            val_ce, val_tokens = evaluate_causal_loss(pretrain_val_examples, min(MICROBATCH_SIZE, 8))
            pre_history.append({"step": int(pre_step), "train_ce": float(step_loss), "validation_ce": float(val_ce) if math.isfinite(val_ce) else None, "validation_tokens": int(val_tokens), "lr": float(pre_lr)})
            if math.isfinite(val_ce) and val_ce < pre_best_val:
                pre_best_val = val_ce
                pre_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_stage1_payload(PRETRAIN_BEST_PATH, pre_step, pre_optimizer, pre_scaler, pre_best_state, pre_best_val, pre_history, planned_pretrain_steps, include_optimizer=False)
            elapsed_pre = time.time() - pre_started
            print(f"Stage 1 | step {pre_step}/{planned_pretrain_steps} | train CE={step_loss:.4f} | val CE={val_ce:.4f} | LR={pre_lr:.2e} | elapsed={elapsed_pre:.1f}s")

        if pre_step % PRETRAIN_CHECKPOINT_EVERY == 0 or pre_step == planned_pretrain_steps:
            save_stage1_payload(PRETRAIN_LATEST_PATH, pre_step, pre_optimizer, pre_scaler, pre_best_state, pre_best_val, pre_history, planned_pretrain_steps, include_optimizer=True)

    # Ensure a usable final stage-1 latest checkpoint exists, including for resumed runs.
    save_stage1_payload(PRETRAIN_LATEST_PATH, pre_stop_step, pre_optimizer, pre_scaler, pre_best_state, pre_best_val, pre_history, planned_pretrain_steps, include_optimizer=True)
    if pre_best_state is not None:
        model.load_state_dict(pre_best_state)
    pre_final_val, pre_final_tokens = evaluate_causal_loss(pretrain_val_examples, min(MICROBATCH_SIZE, 8))
    pretraining_metrics.update({
        "completed_steps": int(pre_stop_step),
        "initial_validation_loss": pre_initial_val if math.isfinite(pre_initial_val) else None,
        "best_validation_loss": pre_best_val if math.isfinite(pre_best_val) else None,
        "final_validation_loss": pre_final_val if math.isfinite(pre_final_val) else None,
        "final_validation_tokens": int(pre_final_tokens),
        "elapsed_seconds": time.time() - pre_started,
        "history": pre_history,
        "latest_checkpoint": PRETRAIN_LATEST_PATH,
        "best_checkpoint": PRETRAIN_BEST_PATH if os.path.isfile(PRETRAIN_BEST_PATH) else None,
    })
    print(f"Stage 1 complete. Best validation CE/token={pre_best_val:.4f}" if math.isfinite(pre_best_val) else "Stage 1 complete; best validation loss unavailable.")
    # Stage 2 gets a fresh optimizer and scaler; do not carry stage-1 moments across objectives.
    optimizer = create_optimizer(model)
    scaler = make_grad_scaler()
    start_step = 0
    print("Starting Stage 2/2: supervised instruction fine-tuning with prompt-token loss masking.")
elif RUN_TWO_STAGE_TRAINING and resume_obj is not None:
    print("Stage 1 skipped because an instruction-stage checkpoint is being resumed; continuing Stage 2 directly.")
else:
    print("Two-stage training disabled; running the existing instruction-only training path.")

# Baseline validation is useful to distinguish actual learning from a raw loss number.
print("\nMeasuring validation loss before this session...")
measured_start_val_loss, baseline_val_tokens = estimate_loss(val_examples, min(MICROBATCH_SIZE, 8))
if resume_obj is not None and resume_obj.get("baseline_validation_loss") is not None:
    baseline_val_loss = float(resume_obj["baseline_validation_loss"])
    print(f"Original pre-training baseline CE/token: {baseline_val_loss:.4f}")
    print(f"Current resume-point CE/token:            {measured_start_val_loss:.4f} over {baseline_val_tokens:,} target tokens")
else:
    baseline_val_loss = measured_start_val_loss
    print(f"Initial baseline validation CE/token: {baseline_val_loss:.4f} over {baseline_val_tokens:,} target tokens")

# Bounded LR/weight-decay search. Each trial starts from the same Stage-1 (or
# random-init) weights, sees validation only for selection, and its trial weights
# are discarded. The untouched test split is never used by this controller.
EXPERIMENT_RUN_ID = uuid.uuid4().hex

def append_experiment_ledger(record):
    if not IS_MAIN_PROCESS:
        return
    row = dict(record)
    row.setdefault("run_id", EXPERIMENT_RUN_ID)
    row.setdefault("timestamp_unix", time.time())
    row.setdefault("feature_version", NEXTGEN_FEATURES_VERSION)
    row.setdefault("environment", {"python": platform.python_version(), "pytorch": str(torch.__version__),
                                    "device": DEVICE, "gpu_name": GPU_NAME, "world_size": int(WORLD_SIZE),
                                    "platform": platform.platform()})
    row.setdefault("reproducibility", {"seed": int(SEED), "dataset_fingerprint": DATASET_FINGERPRINT,
                                       "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
                                       "architecture": {k: getattr(cfg, k) for k in _ARCH_KEYS}})
    line = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
    os.makedirs(os.path.dirname(EXPERIMENT_LEDGER_PATH) or ".", exist_ok=True)
    with open(EXPERIMENT_LEDGER_PATH, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()

def run_bounded_hparam_search():
    global ACTIVE_LEARNING_RATE, ACTIVE_WEIGHT_DECAY, optimizer, HYPERPARAM_SEARCH_REPORT
    if not RUN_HPARAM_SEARCH:
        HYPERPARAM_SEARCH_REPORT["skipped_reason"] = "disabled by configuration"
        return
    if DISTRIBUTED:
        HYPERPARAM_SEARCH_REPORT["skipped_reason"] = "DDP run: skipped to prevent rank-local tuning divergence; tune in a separate single-process trial"
        return
    if resume_obj is not None:
        HYPERPARAM_SEARCH_REPORT["skipped_reason"] = "resume retains the checkpoint's selected hyperparameters"
        return
    if len(train_examples) < 5 or len(val_examples) < 3:
        HYPERPARAM_SEARCH_REPORT["skipped_reason"] = "insufficient distinct training/validation examples for a meaningful sweep"
        return
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_hash = hashlib.sha256()
    for _name, _tensor in sorted(base_state.items()):
        base_hash.update(_name.encode("utf-8"))
        base_hash.update(_tensor.contiguous().numpy().tobytes())
    base_weights_sha256 = base_hash.hexdigest()
    prior_completed_trials = {}
    if os.path.isfile(EXPERIMENT_LEDGER_PATH):
        try:
            with open(EXPERIMENT_LEDGER_PATH, "r", encoding="utf-8") as ledger_handle:
                for ledger_line in ledger_handle:
                    try:
                        ledger_row = json.loads(ledger_line)
                    except json.JSONDecodeError:
                        continue
                    if ledger_row.get("event") == "trial_complete" and ledger_row.get("status") == "ok" and math.isfinite(float(ledger_row.get("validation_ce_per_token", float("nan")))):
                        prior_completed_trials[ledger_row.get("config_sha256")] = ledger_row
        except OSError:
            pass
    py_rng_state = random.getstate()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if DEVICE == "cuda" else None
    train_rng_state = TRAIN_RNG.getstate()
    best_score = float("inf")
    best_hp = {"learning_rate": ACTIVE_LEARNING_RATE, "weight_decay": ACTIVE_WEIGHT_DECAY}
    trials = []
    print("\nRunning bounded validation-only hyperparameter search (same starting weights for each trial)...")
    try:
        search_started = time.perf_counter()
        for trial_index, trial_cfg in enumerate(HPARAM_SWEEP_TRIALS[:6], start=1):
            if EXPERIMENT_WALL_BUDGET_SECONDS > 0 and (time.perf_counter() - search_started) >= EXPERIMENT_WALL_BUDGET_SECONDS:
                skipped = {"trial": trial_index, "status": "pruned_budget", "reason": "hyperparameter search wall-clock budget exhausted"}
                trials.append(skipped)
                append_experiment_ledger({"event": "trial_pruned", **skipped})
                break
            trial_started = time.perf_counter()
            model.load_state_dict(base_state)
            random.setstate(py_rng_state)
            torch.set_rng_state(torch_rng_state)
            if DEVICE == "cuda" and cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
            TRAIN_RNG.setstate(train_rng_state)
            trial_lr = float(trial_cfg["learning_rate"])
            trial_wd = float(trial_cfg["weight_decay"])
            trial_signature = {
                "learning_rate": trial_lr, "weight_decay": trial_wd,
                "steps": int(HPARAM_SWEEP_STEPS), "seed": int(SEED),
                "dataset_fingerprint": DATASET_FINGERPRINT,
                "pretrain_data_fingerprint": PRETRAIN_DATA_FINGERPRINT,
                "base_weights_sha256": base_weights_sha256,
                "architecture": {"vocab_size": cfg.vocab_size, "d_model": cfg.d_model, "n_heads": cfg.n_heads, "n_kv_heads": cfg.n_kv_heads, "n_layers": cfg.n_layers, "block_size": cfg.block_size},
                "target_effective_batch": int(TARGET_EFFECTIVE_BATCH),
                "microbatch_size": int(MICROBATCH_SIZE),
                "tokenizer_kind": tokenizer.kind,
            }
            trial_config_sha = hashlib.sha256(json.dumps(trial_signature, sort_keys=True).encode("utf-8")).hexdigest()
            reused = prior_completed_trials.get(trial_config_sha)
            if reused is not None:
                cached = dict(reused)
                cached.update({"trial": trial_index, "experiment_id": f"{EXPERIMENT_RUN_ID}-trial-{trial_index:02d}", "config_sha256": trial_config_sha, "reused_from_ledger": True})
                trials.append(cached)
                cached_score = float(cached["validation_ce_per_token"])
                if cached_score < best_score:
                    best_score = cached_score
                    best_hp = {"learning_rate": trial_lr, "weight_decay": trial_wd}
                print(f"  Trial {trial_index}: reused matching completed ledger result, val CE={cached_score:.5f}")
                continue
            trial_optimizer = create_optimizer(model, lr=trial_lr, weight_decay=trial_wd)
            trial_scaler = make_grad_scaler()
            failed = None
            steps_done = 0
            try:
                for trial_step in range(max(1, int(HPARAM_SWEEP_STEPS))):
                    if _wall_budget_exceeded():
                        failed = "global training wall-clock budget exhausted during tuning"
                        break
                    trial_optimizer.zero_grad(set_to_none=True)
                    accumulation = max(1, math.ceil(TARGET_EFFECTIVE_BATCH / MICROBATCH_SIZE))
                    training_model.train()
                    for _ in range(accumulation):
                        batch = sample_training_batch(train_examples, MICROBATCH_SIZE)
                        x, y = collate(batch, tokenizer)
                        x, y = x.to(DEVICE), y.to(DEVICE)
                        with autocast_context():
                            _, loss = training_model(x, y)
                            if loss is None or not torch.isfinite(loss):
                                raise FloatingPointError("Non-finite loss during trial")
                            scaled_loss = loss / accumulation
                        trial_scaler.scale(scaled_loss).backward()
                        del x, y, loss, scaled_loss
                    trial_scaler.unscale_(trial_optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                    trial_scaler.step(trial_optimizer)
                    trial_scaler.update()
                    steps_done += 1
                    midpoint = max(1, int(math.ceil(max(1, int(HPARAM_SWEEP_STEPS)) / 2)))
                    if (HPARAM_EARLY_PRUNE and math.isfinite(best_score) and steps_done >= midpoint
                            and steps_done < max(1, int(HPARAM_SWEEP_STEPS))):
                        interim_val, _interim_tokens = estimate_loss(val_examples, min(MICROBATCH_SIZE, 8))
                        if math.isfinite(interim_val) and interim_val > best_score + max(0.05, float(HPARAM_PRUNE_MARGIN_CE)):
                            failed = f"pruned at step {steps_done}: interim validation CE exceeded current best by configured margin"
                            break
                if failed and "pruned at step" in failed:
                    trial_record = {"trial": trial_index, "learning_rate": trial_lr, "weight_decay": trial_wd, "steps": steps_done, "status": "pruned_unpromising", "reason": failed}
                elif failed and "wall-clock budget" in failed:
                    trial_record = {"trial": trial_index, "learning_rate": trial_lr, "weight_decay": trial_wd, "steps": steps_done, "status": "pruned_budget", "reason": failed}
                else:
                    val_loss, val_tokens = estimate_loss(val_examples, min(MICROBATCH_SIZE, 8))
                    trial_record = {"trial": trial_index, "learning_rate": trial_lr, "weight_decay": trial_wd, "steps": steps_done, "validation_ce_per_token": float(val_loss) if math.isfinite(val_loss) else None, "validation_tokens": int(val_tokens), "status": "ok" if math.isfinite(val_loss) else "invalid_validation"}
                if math.isfinite(val_loss) and val_loss < best_score:
                    best_score = val_loss
                    best_hp = {"learning_rate": trial_lr, "weight_decay": trial_wd}
            except Exception as exc:
                failed = f"{type(exc).__name__}: {exc}"
                trial_record = {"trial": trial_index, "learning_rate": trial_lr, "weight_decay": trial_wd, "steps": steps_done, "status": "failed", "error": failed}
                if DEVICE == "cuda" and is_oom_error(exc):
                    torch.cuda.empty_cache()
            trial_record["elapsed_seconds"] = round(time.perf_counter() - trial_started, 6)
            trial_record["experiment_id"] = f"{EXPERIMENT_RUN_ID}-trial-{trial_index:02d}"
            trial_record["config_sha256"] = trial_config_sha
            trial_record["starting_weights_sha256"] = base_weights_sha256
            trial_record["tokens_seen_estimate"] = int(steps_done * TARGET_EFFECTIVE_BATCH * max(1, BLOCK_SIZE))
            trial_record["reused_from_ledger"] = False
            trials.append(trial_record)
            append_experiment_ledger({"event": "trial_complete", **trial_record})
            print(f"  Trial {trial_index}: lr={trial_lr:.2e}, wd={trial_wd:.3g}, val CE={trial_record.get('validation_ce_per_token', 'n/a')}, status={trial_record['status']}, elapsed={trial_record['elapsed_seconds']:.1f}s")
    finally:
        model.load_state_dict(base_state)
        random.setstate(py_rng_state)
        torch.set_rng_state(torch_rng_state)
        if DEVICE == "cuda" and cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
        TRAIN_RNG.setstate(train_rng_state)
    ACTIVE_LEARNING_RATE = float(best_hp["learning_rate"])
    ACTIVE_WEIGHT_DECAY = float(best_hp["weight_decay"])
    optimizer = create_optimizer(model, lr=ACTIVE_LEARNING_RATE, weight_decay=ACTIVE_WEIGHT_DECAY)
    HYPERPARAM_SEARCH_REPORT = {
        "enabled": True,
        "selection_metric": "fixed validation token-weighted cross-entropy; test split not used",
        "trials": trials,
        "experiment_run_id": EXPERIMENT_RUN_ID,
        "ledger_path": EXPERIMENT_LEDGER_PATH,
        "wall_budget_seconds": EXPERIMENT_WALL_BUDGET_SECONDS,
        "selected": {**best_hp, "best_validation_ce_per_token": (best_score if math.isfinite(best_score) else None)},
        "skipped_reason": None if trials else "no successful trials",
        "limitations": "Few-step sweeps are noisy; the selected values are a bounded starting point, not a global optimum.",
    }
    if IS_MAIN_PROCESS:
        print(f"Selected Stage-2 settings: lr={ACTIVE_LEARNING_RATE:.2e}, weight_decay={ACTIVE_WEIGHT_DECAY:.3g}")


_hparam_search_started = time.perf_counter()
run_bounded_hparam_search()
TRAINING_DIAGNOSTICS["time_breakdown_seconds"]["hyperparameter_search"] += max(0.0, time.perf_counter() - _hparam_search_started)

