# ----------------------------- Checkpoint utilities --------------------------
def atomic_torch_save(obj, path):
    atomic_save_checkpoint(obj, path)


def checkpoint_payload(step, model_state=None, include_optimizer=True):
    state = model.state_dict() if model_state is None else model_state
    payload = {
        "format_version": 3,
        "resume_signature": CURRENT_RESUME_SIGNATURE,
        "model_state_dict": {k: v.detach().cpu() for k, v in state.items()},
        "tokenizer_state": tokenizer.state_dict(),
        "tokenizer_kind": tokenizer.kind,
        "config": asdict(cfg),
        "dataset_fingerprint": DATASET_FINGERPRINT,
        "dataset_summary": {"unique_pairs": len(TRAINING_PAIRS), "train_pairs": len(train_pairs), "validation_pairs": len(val_pairs)},
        "step": int(step),
        "train_steps_target": int(TRAIN_STEPS),
        "train_steps": list(train_steps),
        "train_losses": list(train_losses),
        "val_losses": list(val_losses),
        "validation_tokens": list(validation_tokens),
        "baseline_validation_loss": baseline_val_loss,
        "best_validation_loss": best_val_loss,
        "auto_controller": {"enabled": AUTO_TRAIN_CONTROLLER, "lr_scale": auto_lr_scale, "lr_reductions": auto_lr_reductions, "checks_without_improvement": auto_checks_without_improvement, "best_validation_loss": controller_best_val_loss, "events": list(auto_controller_events)},
        "runtime": {"device": DEVICE, "gpu_name": GPU_NAME, "amp": AMP_NAME, "microbatch": MICROBATCH_SIZE, "grad_accum_steps": max(1, math.ceil(TARGET_EFFECTIVE_BATCH / MICROBATCH_SIZE)), "distributed": DISTRIBUTED, "world_size": WORLD_SIZE},
        "active_hyperparameters": {"learning_rate": float(ACTIVE_LEARNING_RATE), "weight_decay": float(ACTIVE_WEIGHT_DECAY)},
        "hyperparameter_search": HYPERPARAM_SEARCH_REPORT,
        "quality_benchmarks": QUALITY_BENCHMARKS,
        "two_stage_training": copy.deepcopy(pretraining_metrics),
        "tokens_seen_instruction": int(TOKENS_SEEN_INSTRUCTION),
        "tokens_seen_pretraining": int(TOKENS_SEEN_PRETRAIN),
        "python_rng_state": random.getstate(),
        "train_rng_state": TRAIN_RNG.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if DEVICE == "cuda" else None,
    }
    if best_state is not None:
        payload["best_model_state_dict"] = {k: v.detach().cpu() for k, v in best_state.items()}
    if include_optimizer:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["scaler_state_dict"] = scaler.state_dict()
    return payload

# ----------------------------- Train with dashboard --------------------------
print(f"\nStarting training on {DEVICE}: {len(train_examples):,} train examples, {len(val_examples):,} validation examples.")
print("Validation loss measures next-token fit on held-out responses; it is not a direct measure of answer helpfulness or factuality.")
train_steps, train_losses, val_losses, validation_tokens = [], [], [], []
recent_losses = []
auto_lr_scale = 1.0
auto_checks_without_improvement = 0
auto_lr_reductions = 0
best_val_loss = float("inf")             # Strict lowest validation loss; selects final weights.
controller_best_val_loss = float("inf")  # Meaningful-improvement baseline for plateau control.
best_state = None
auto_controller_events = []
started = time.time()
last_checkpoint_step = start_step

# Keep checkpoint metadata from a resumed run so a new run can continue the same history.
if resume_obj is not None:
    train_steps = list(resume_obj.get("train_steps", []))
    train_losses = list(resume_obj.get("train_losses", []))
    val_losses = list(resume_obj.get("val_losses", []))
    validation_tokens = list(resume_obj.get("validation_tokens", []))
    prior_controller = resume_obj.get("auto_controller", {})
    auto_lr_scale = float(prior_controller.get("lr_scale", 1.0))
    auto_lr_reductions = int(prior_controller.get("lr_reductions", 0))
    auto_checks_without_improvement = int(prior_controller.get("checks_without_improvement", 0))
    auto_controller_events = list(prior_controller.get("events", []))
    previous_best = resume_obj.get("best_validation_loss")
    if previous_best is not None and math.isfinite(float(previous_best)):
        best_val_loss = float(previous_best)
    previous_controller_best = prior_controller.get("best_validation_loss")
    if previous_controller_best is not None and math.isfinite(float(previous_controller_best)):
        controller_best_val_loss = float(previous_controller_best)
    elif math.isfinite(best_val_loss):
        controller_best_val_loss = best_val_loss
    if resume_obj.get("best_model_state_dict") is not None:
        best_state = {k: v.detach().cpu().clone() for k, v in resume_obj["best_model_state_dict"].items()}

progress = widgets.IntProgress(value=min(start_step, TRAIN_STEPS), min=0, max=TRAIN_STEPS, description="Training:", bar_style="info", layout=widgets.Layout(width="100%"))
status = widgets.HTML()
chart_out = widgets.Output()
display(widgets.VBox([progress, status, chart_out]))
optimizer.zero_grad(set_to_none=True)
stop_for_plateau = False
completed_steps = start_step
step = start_step

_avg_instruction_target_tokens = sum(max(1, sum(1 for label in labels[1:] if label != -100)) for _, labels in train_examples) / max(1, len(train_examples))
instruction_schedule_token_budget = max(1, int(TRAIN_STEPS * max(1, TARGET_EFFECTIVE_BATCH) * _avg_instruction_target_tokens))
wall_budget_stop = False
for step in range(start_step + 1, TRAIN_STEPS + 1):
    if _wall_budget_exceeded():
        wall_budget_stop = True
        print("Stage 2 stopping cleanly at the configured wall-clock budget.")
        break
    step_started_at = time.perf_counter()
    completed_steps = step
    active_min_lr = min(MIN_LEARNING_RATE, ACTIVE_LEARNING_RATE * 0.20)
    base_lr = scheduled_learning_rate(
        step, TRAIN_STEPS, ACTIVE_LEARNING_RATE, active_min_lr, WARMUP_STEPS,
        TOKENS_SEEN_INSTRUCTION, instruction_schedule_token_budget,
    )
    current_lr = base_lr * auto_lr_scale
    for group in optimizer.param_groups:
        group["lr"] = current_lr

    # If later batches are longer or GPU memory fragments, safely retry the same
    # optimizer step with a smaller microbatch instead of killing the whole run.
    attempt_ok = False
    attempt = 0
    while not attempt_ok:
        attempt += 1
        grad_accum_steps = max(1, math.ceil(TARGET_EFFECTIVE_BATCH / MICROBATCH_SIZE))
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        attempt_tokens = 0
        try:
            training_model.train()
            prepared_batches = []
            for _ in range(grad_accum_steps):
                batch = sample_training_batch(train_examples, MICROBATCH_SIZE)
                x_cpu, y_cpu = collate(batch, tokenizer)
                valid_count = int((y_cpu != -100).sum().item())
                prepared_batches.append((x_cpu, y_cpu, valid_count))
                attempt_tokens += valid_count
            if attempt_tokens <= 0:
                raise RuntimeError("Instruction accumulation batch contains no valid target tokens.")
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
                        raise FloatingPointError("Training loss became non-finite.")
                    token_weight = valid_count * (WORLD_SIZE if DISTRIBUTED else 1) / global_attempt_tokens
                    scaled_loss = _token_weighted_loss_component(
                        loss, valid_count, global_attempt_tokens, WORLD_SIZE if DISTRIBUTED else 1
                    )
                scaler.scale(scaled_loss).backward()
                step_loss += float(loss.detach().float().item()) * token_weight
                del x, y, loss, scaled_loss
            del prepared_batches
            attempt_ok = True
        except RuntimeError as exc:
            optimizer.zero_grad(set_to_none=True)
            try:
                del prepared_batches
            except UnboundLocalError:
                pass
            if DEVICE != "cuda" or not is_oom_error(exc) or MICROBATCH_SIZE <= 1 or attempt >= 6:
                raise
            old_bs = MICROBATCH_SIZE
            MICROBATCH_SIZE = max(1, MICROBATCH_SIZE // 2)
            try:
                del x, y, loss, scaled_loss
            except UnboundLocalError:
                pass
            torch.cuda.empty_cache()
            print(f"\nOOM recovery at step {step}: microbatch {old_bs} -> {MICROBATCH_SIZE}; retrying step.")

    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
    scale_before = float(scaler.get_scale())
    scaler.step(optimizer)
    scaler.update()
    scale_after = float(scaler.get_scale())
    optimizer_step_skipped = scale_after < scale_before
    _record_step_diagnostic(
        "instruction_finetuning", step, time.perf_counter() - step_started_at, attempt_tokens,
        float(grad_norm) if torch.is_tensor(grad_norm) else grad_norm, optimizer_step_skipped, current_lr, scale_after,
    )
    optimizer.zero_grad(set_to_none=True)
    TOKENS_SEEN_INSTRUCTION += attempt_tokens
    recent_losses.append(step_loss)

    should_log = (step == 1) or (step % LOG_EVERY == 0) or (step == TRAIN_STEPS)
    if should_log:
        window = recent_losses[-min(LOG_EVERY, len(recent_losses)):]
        tr = sum(window) / max(1, len(window))
        vl, val_token_count = estimate_loss(val_examples, min(MICROBATCH_SIZE, 8))
        train_steps.append(step)
        train_losses.append(tr)
        val_losses.append(vl)
        validation_tokens.append(val_token_count)

        if AUTO_TRAIN_CONTROLLER and math.isfinite(vl):
            recent_vals = [v for v in val_losses[-7:] if math.isfinite(v)]
            deltas = [abs(recent_vals[i] - recent_vals[i - 1]) for i in range(1, len(recent_vals))]
            if deltas:
                ordered = sorted(deltas)
                median_delta = ordered[len(ordered) // 2]
                deviations = sorted(abs(d - median_delta) for d in deltas)
                mad = deviations[len(deviations) // 2] if deviations else 0.0
                min_delta = max(1e-5, median_delta * 0.10, mad * 0.25)
            else:
                min_delta = 1e-5

            # Always retain the strict lowest-loss weights. Separately use a
            # noise-aware threshold for plateau detection so tiny changes do not
            # indefinitely postpone LR reduction / early stopping.
            if vl < best_val_loss:
                best_val_loss = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                # A best checkpoint is immediately durable even if the runtime disconnects.
                atomic_torch_save(checkpoint_payload(step, best_state, include_optimizer=False), SAVE_PATH)

            if vl < controller_best_val_loss - min_delta:
                controller_best_val_loss = vl
                auto_checks_without_improvement = 0
                auto_controller_events.append({"step": step, "event": "meaningful_validation_improvement", "val_loss": vl, "min_delta": min_delta, "lr_scale": auto_lr_scale})
            else:
                auto_checks_without_improvement += 1
                if auto_checks_without_improvement % AUTO_LR_REDUCE_AFTER == 0 and auto_lr_reductions < MAX_AUTO_LR_REDUCTIONS:
                    auto_lr_scale *= AUTO_LR_FACTOR
                    auto_lr_reductions += 1
                    auto_controller_events.append({"step": step, "event": "reduce_lr", "val_loss": vl, "min_delta": min_delta, "lr_scale": auto_lr_scale})
                if (auto_checks_without_improvement >= AUTO_STOP_AFTER or auto_lr_reductions >= MAX_AUTO_LR_REDUCTIONS):
                    stop_for_plateau = True
                    auto_controller_events.append({"step": step, "event": "early_stop", "val_loss": vl, "min_delta": min_delta, "lr_scale": auto_lr_scale})

        elapsed = time.time() - started
        ppl = math.exp(min(vl, 30)) if math.isfinite(vl) else float("nan")
        status.value = (
            f"<b>Step</b> {step}/{TRAIN_STEPS} &nbsp; "
            f"<b>Train CE</b> {tr:.4f} &nbsp; <b>Validation CE</b> {vl:.4f} &nbsp; "
            f"<b>Val perplexity</b> {ppl:.2f} &nbsp; <b>LR</b> {current_lr:.2e} &nbsp; "
            f"<b>Microbatch</b> {MICROBATCH_SIZE} &nbsp; <b>LR scale</b> {auto_lr_scale:.3g} &nbsp; "
            f"<b>Elapsed</b> {elapsed:.1f}s"
        )
        if MATPLOTLIB_AVAILABLE and plt is not None:
            with chart_out:
                clear_output(wait=True)
                fig, ax = plt.subplots(figsize=(9, 3.5))
                ax.plot(train_steps, train_losses, marker="o", markersize=3, label="Train CE")
                ax.plot(train_steps, val_losses, marker="o", markersize=3, label="Validation CE")
                ax.set_title("HyperArc-v1 AutoPilot — token-weighted cross-entropy")
                ax.set_xlabel("Optimizer step")
                ax.set_ylabel("Cross-entropy / target token")
                ax.grid(True, alpha=0.3)
                ax.legend()
                display(fig)
                plt.close(fig)

    progress.value = step

    if step % CHECKPOINT_EVERY == 0 or step == TRAIN_STEPS or stop_for_plateau or wall_budget_stop:
        latest_payload = checkpoint_payload(step, include_optimizer=True)
        atomic_torch_save(latest_payload, LATEST_PATH)
        last_checkpoint_step = step

    if stop_for_plateau:
        print(f"\nAutoPilot stopped at step {step}: validation stopped improving after learning-rate reductions.")
        break

# Always persist a resumable state at clean termination, including a wall-budget
# stop before the next scheduled checkpoint. This does not overwrite the best model.
if IS_MAIN_PROCESS and (last_checkpoint_step != completed_steps or not os.path.isfile(LATEST_PATH)):
    try:
        atomic_torch_save(checkpoint_payload(completed_steps, include_optimizer=True), LATEST_PATH)
        last_checkpoint_step = completed_steps
    except Exception as exc:
        print(f"WARNING: final resumable checkpoint could not be saved: {type(exc).__name__}: {exc}")

