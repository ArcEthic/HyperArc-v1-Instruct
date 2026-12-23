# ----------------------------- Honest report ---------------------------------
def safe_improvement(before, after):
    if before is None or after is None or not math.isfinite(float(before)) or not math.isfinite(float(after)) or before == 0:
        return None
    return 100.0 * (float(before) - float(after)) / abs(float(before))

elapsed_total = time.time() - FULL_RUN_STARTED
best_for_report = best_val_loss if math.isfinite(best_val_loss) else final_val_loss
peak_vram_gib = peak_before_inference_allocated_gib
reserved_vram_gib = peak_before_inference_reserved_gib
train_tokens_total = int(TOKENS_SEEN_PRETRAIN + TOKENS_SEEN_INSTRUCTION)
tokens_per_second = train_tokens_total / max(1e-9, elapsed_total)
report = {
    "trainer": "HyperArc-v1 AutoPilot",
    "format_version": 6,
    "dataset_fingerprint_sha256": DATASET_FINGERPRINT,
    "autopilot_config_plan": AUTO_CONFIG_REPORT,
    "dataset_source": {"mode": DATA_SOURCE_MODE, "selected_source": ACTIVE_DATASET_SOURCE,
                       "local_path": DATA_PATH if ACTIVE_DATASET_SOURCE == "local" else None,
                       "huggingface_dataset_id": HF_DATASET_ID or None if ACTIVE_DATASET_SOURCE == "huggingface" else None,
                       "huggingface_config": HF_DATASET_CONFIG if ACTIVE_DATASET_SOURCE == "huggingface" else None,
                       "huggingface_split": HF_DATASET_SPLIT if ACTIVE_DATASET_SOURCE == "huggingface" else None},
    "completed_optimizer_steps": int(completed_steps),
    "requested_optimizer_steps": int(TRAIN_STEPS),
    "elapsed_seconds_this_session": elapsed_total,
    "device": DEVICE,
    "gpu_backend": ("ROCm" if getattr(torch.version, "hip", None) else "CUDA"),
    "gpu_backend_support_note": "Training requires a CUDA-compatible PyTorch backend. CPU fallback is disabled; MPS/XPU are not supported end-to-end in this release.",
    "run_directory": str(RUN_DIR),
    "hf_streaming_memory_note": "HF streaming avoids eagerly downloading a full remote cache, but normalized pairs and tokenized examples are still held in RAM; this version is not bounded-memory end-to-end streaming.",
    "pretraining_memory_limits": {
        "requested_local_text_char_cap": int(PRETRAIN_MAX_CHARS),
        "effective_local_text_char_cap": PRETRAIN_CHAR_LIMIT_EFFECTIVE,
        "local_text_cap_policy": PRETRAIN_CHAR_LIMIT_POLICY,
        "requested_token_cap": int(PRETRAIN_MAX_TOKENS_REQUESTED),
        "effective_token_cap": int(PRETRAIN_MAX_TOKENS) if PRETRAIN_MAX_TOKENS > 0 else None,
        "token_cap_policy": _PRETRAIN_TOKEN_BUDGET["policy"],
        "available_host_ram_at_token_budget_gib": (round(_PRETRAIN_TOKEN_BUDGET["available_ram_bytes"] / (1024 ** 3), 3) if _PRETRAIN_TOKEN_BUDGET["available_ram_bytes"] else None),
        "step_cap_policy": "user-defined positive ceiling when configured; otherwise autopilot scales stage 1 to 35% of instruction-stage steps",
    },
    "gpu_name": GPU_NAME,
    "gpu_vram_gib": GPU_VRAM_GIB if DEVICE == "cuda" else None,
    "gpu_available_vram_gib_at_start": GPU_AVAILABLE_VRAM_GIB if DEVICE == "cuda" else None,
    "gpu_memory_planning_fraction": float(_AUTO_GPU_MEMORY_FRACTION),
    "gpu_memory_planning_budget_gib": round(_AUTO_GPU_MEMORY_BUDGET_GIB, 3),
    "peak_gpu_memory_allocated_gib_before_inference_microbenchmark": peak_vram_gib,
    "peak_gpu_memory_reserved_gib_before_inference_microbenchmark": reserved_vram_gib,
    "distributed_training": {"enabled": DISTRIBUTED, "world_size": WORLD_SIZE, "rank0_metrics_are_local": DISTRIBUTED},
    "amp": AMP_NAME,
    "tokenizer": tokenizer.kind,
    "vocab_size": int(cfg.vocab_size),
    "two_stage_training": pretraining_metrics,
    "activation_checkpointing": bool(cfg.activation_checkpointing),
    "model_size_recommendation": model_size_recommendation,
    "pretraining_data_source": "user-owned local text plus own training split" if PRETRAIN_TEXT_PATH else "own instruction dataset training split only",
    "parameter_count": int(sum(p.numel() for p in model.parameters())),
    "train_pairs": len(train_pairs),
    "validation_pairs": len(val_pairs),
    "untouched_test_pairs": len(test_pairs),
    "split_method": split_method,
    "topic_independent_split_available": bool(use_topic_split),
    "test_split_policy": "test pairs are not used for repeated baseline/final quality comparisons or hyperparameter selection; only final post-training loss and generation diagnostics use them",
    "data_quality_report": DATA_QUALITY_REPORT,
    "dataset_split_audit": DATASET_SPLIT_AUDIT,
    "supervised_target_tokens_after_shift": SUPERVISED_TARGET_TOKENS,
    "loss_sanity_audit": LOSS_SANITY_AUDIT,
    "model_quality_lab": MODEL_QUALITY_LAB,
    "lora_adapter_experiment": LORA_ADAPTER_EXPERIMENT_RESULT,
    "preference_optimization_experiment": PREFERENCE_EXPERIMENT_RESULT,
    "next_generation_features": {"version": NEXTGEN_FEATURES_VERSION,
                                  "model_quality_lab_enabled": bool(RUN_MODEL_QUALITY_LAB),
                                  "model_registry_enabled": bool(ENABLE_MODEL_REGISTRY),
                                  "structured_output_tools_enabled": bool(ENABLE_STRUCTURED_OUTPUT_TOOLS),
                                  "lora_adapter_experiment_enabled": bool(RUN_LORA_ADAPTER_EXPERIMENT),
                                  "preference_optimization_enabled": bool(RUN_PREFERENCE_OPTIMIZATION)},
    "dataset_manifest_path": manifest_path,
    "skipped_rows_log_path": DATA_PATH + ".bad_lines.jsonl" if ACTIVE_DATASET_SOURCE == "local" else None,
    "unique_pairs": len(TRAINING_PAIRS),
    "duplicates_removed": duplicates_removed,
    "train_target_tokens_sampled_at_validation": int(sum(validation_tokens)),
    "baseline_validation_cross_entropy_per_token": baseline_val_loss if math.isfinite(baseline_val_loss) else None,
    "final_validation_cross_entropy_per_token": final_val_loss if math.isfinite(final_val_loss) else None,
    "best_validation_cross_entropy_per_token": best_for_report if math.isfinite(best_for_report) else None,
    "final_validation_perplexity": final_val_ppl,
    "baseline_untouched_test_cross_entropy_per_token": None,
    "baseline_test_evaluation_policy": "intentionally_not_measured; test split reserved for final post-training audit",
    "final_untouched_test_cross_entropy_per_token": final_test_loss if math.isfinite(final_test_loss) else None,
    "final_untouched_test_target_tokens": int(final_test_tokens),
    "final_untouched_test_perplexity": final_test_ppl,
    "inference_benchmark": inference_benchmark,
    "relative_validation_ce_reduction_percent": safe_improvement(baseline_val_loss, final_val_loss),
    "tokens_seen_pretraining": int(TOKENS_SEEN_PRETRAIN),
    "tokens_seen_instruction_finetuning": int(TOKENS_SEEN_INSTRUCTION),
    "total_training_tokens_seen": train_tokens_total,
    "total_training_tokens_per_second_including_validation_and_benchmarks": round(tokens_per_second, 3),
    "hyperparameter_search": HYPERPARAM_SEARCH_REPORT,
    "experiment_ledger_path": EXPERIMENT_LEDGER_PATH,
    "model_size_plan": model_size_recommendation,
    "multi_seed_training_replicates": MULTI_SEED_TRAINING_DIAGNOSTIC,
    "cpu_int8_experiment": CPU_INT8_EXPERIMENT,
    "training_compute_budget": {
        "wall_budget_seconds": float(MAX_TRAINING_WALL_SECONDS),
        "explicit_flop_budget": float(AUTO_SIZE_MAX_TRAINING_FLOPS),
        "estimated_flops_per_second_override": float(AUTO_SIZE_ESTIMATED_FLOPS_PER_SECOND),
        "note": "Compute budgets are enforced only when explicitly configured; measured runtime telemetry does not infer unmeasured FLOPs/s.",
    },
    "training_diagnostics": TRAINING_DIAGNOSTICS,
    "release_gate": release_gate,
    "quality_benchmarks": QUALITY_BENCHMARKS,
    "quality_improvement_outcome": quality_outcome,
    "quality_improvement_claim_allowed": QUALITY_BENCHMARKS["quality_improvement_claim_allowed"],
    "export_paths": export_paths,
    "production_export_paths": production_export_paths,
    "research_export_paths": research_export_paths,
    "effective_batch_target_per_rank": TARGET_EFFECTIVE_BATCH,
    "estimated_global_effective_batch_target": TARGET_EFFECTIVE_BATCH * WORLD_SIZE,
    "session_start_validation_cross_entropy_per_token": measured_start_val_loss if math.isfinite(measured_start_val_loss) else None,
    "active_hyperparameters": {"learning_rate": ACTIVE_LEARNING_RATE, "weight_decay": ACTIVE_WEIGHT_DECAY},
    "final_microbatch_size": MICROBATCH_SIZE,
    "final_gradient_accumulation_steps": max(1, math.ceil(TARGET_EFFECTIVE_BATCH / MICROBATCH_SIZE)),
    "controller_events": auto_controller_events,
    "training_curve": [{"step": int(s), "train_ce": (float(tr) if math.isfinite(float(tr)) else None), "validation_ce": (float(vl) if math.isfinite(float(vl)) else None), "validation_target_tokens": int(vt)} for s, tr, vl, vt in zip(train_steps, train_losses, val_losses, validation_tokens)],
    "limitations": [
        "This is a randomly initialized small model, not a pretrained foundation model.",
        "Validation cross-entropy is a fit metric, not a direct measure of helpfulness, reasoning, safety, or factual accuracy.",
        "A small or narrow dataset limits generalization; low training loss can reflect memorization.",
        "Stage 1 uses only user-provided local text and the training split of the user's own instruction dataset; no external corpus or pretrained model is downloaded.",
        "Causal-LM pretraining on a tiny instruction dataset is not equivalent to broad general-text pretraining; source diversity remains the limiting factor.",
        "Rule-based benchmark scores are smoke diagnostics, not authoritative correctness/safety evaluations.",
        "Instruction steps are budgeted in example-equivalent passes, but batches are still sampled randomly with replacement; this is expected coverage, not exact epoch traversal.",
        "Preference candidates are not promoted by default; opting in additionally requires a prompt-grouped held-out preference-margin gain and validation CE non-regression within the configured tolerance.",
        "Structured JSON output is validated after generation; it is not constrained decoding, and invalid output may still be produced.",
        "LoRA adapters and preference-optimized candidates are separate optional experiments; they do not change the base model unless explicitly applied or promoted.",
        "Model-registry aliases require an approved release record for production promotion; registry rollback verifies artifact checksums.",
        "Repeated baseline/final quality benchmarks use validation pairs only. Test results are reserved for final audit; validation cross-entropy is the model-selection metric.",
        "Inference timings are local microbenchmarks and do not establish a production service-level objective.",
        "Lexical near-duplicate detection does not understand true semantic equivalence and deliberately does not auto-delete similar rows.",
        "Multi-GPU resume records rank-0 RNG only; exact bitwise resume across multiple ranks is not guaranteed.",
        "Repeated before/after quality benchmarks use validation pairs only; the test split is reserved for final post-training audit.",
    ],
}
if IS_MAIN_PROCESS:
    # Separate diagnostics file is useful for plotting without parsing the full report.
    _diagnostics_tmp = TRAINING_DIAGNOSTICS_PATH + ".tmp"
    with open(_diagnostics_tmp, "w", encoding="utf-8") as f:
        json.dump(TRAINING_DIAGNOSTICS, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(_diagnostics_tmp, TRAINING_DIAGNOSTICS_PATH)
    with open(REPORT_PATH + ".tmp", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(REPORT_PATH + ".tmp", REPORT_PATH)
    if ENABLE_MODEL_REGISTRY:
        try:
            MODEL_REGISTRY_RESULT = register_model_artifact(
                model, cfg, tokenizer, registry_dir=MODEL_REGISTRY_DIR,
                metrics={"final_validation_ce": final_val_loss if math.isfinite(final_val_loss) else None,
                         "final_test_ce": final_test_loss if math.isfinite(final_test_loss) else None,
                         "quality_lab": MODEL_QUALITY_LAB.get("completed", False)},
                release_info={"production_approved": bool(release_gate.get("production_approved")),
                              "automatic_checks_passed": bool(release_gate.get("automatic_checks_passed")),
                              "release_policy_version": RELEASE_POLICY_VERSION})
            report["model_registry"] = MODEL_REGISTRY_RESULT
            _atomic_json_write(REPORT_PATH, report)
        except Exception as exc:
            MODEL_REGISTRY_RESULT = {"enabled": True, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            report["model_registry"] = MODEL_REGISTRY_RESULT
            _atomic_json_write(REPORT_PATH, report)
    else:
        MODEL_REGISTRY_RESULT = {"enabled": False, "reason": "disabled by configuration"}
        report["model_registry"] = MODEL_REGISTRY_RESULT
        _atomic_json_write(REPORT_PATH, report)

# All ranks wait until rank 0 has flushed the shared checkpoint, export and report.
if DISTRIBUTED:
    torch.distributed.barrier()

if IS_MAIN_PROCESS:
    print("\n================ AUTOPILOT TRAINING REPORT ================")
    print(f"Completed optimizer steps:        {completed_steps}/{TRAIN_STEPS}")
    print(f"Elapsed this session:             {elapsed_total:.1f}s")
    print(f"Training device / precision:      {DEVICE} / {AMP_NAME}")
    print(f"Tokenizer / vocabulary:           {tokenizer.kind} / {cfg.vocab_size:,}")
    print(f"Train / validation pairs:         {len(train_pairs):,} / {len(val_pairs):,}")
    if pretraining_metrics.get("enabled"):
        print(f"Stage-1 steps / available tokens:  {pretraining_metrics.get('completed_steps', 0)} / {pretraining_metrics.get('train_tokens_available', 0):,}")
        _p1 = pretraining_metrics.get("best_validation_loss")
        print(f"Stage-1 best validation CE/token: {_p1:.4f}" if _p1 is not None else "Stage-1 best validation CE/token: unavailable")
    print(f"Baseline validation CE/token:     {baseline_val_loss:.4f}")
    print(f"Final validation CE/token:        {final_val_loss:.4f}")
    print(f"Final validation perplexity:      {final_val_ppl:.2f}" if final_val_ppl is not None else "Final validation perplexity: unavailable")
    reduction = safe_improvement(baseline_val_loss, final_val_loss)
    print(f"Validation CE reduction:          {reduction:.2f}%" if reduction is not None else "Validation CE reduction: unavailable")
    print("Interpretation: these metrics do not prove broad ability or answer quality.")
    print(f"Best/final model checkpoint:      {SAVE_PATH}")
    print(f"Latest resumable checkpoint:      {LATEST_PATH}")
    print(f"Machine-readable report:          {REPORT_PATH}")
    print(f"Step/GPU diagnostics:              {TRAINING_DIAGNOSTICS_PATH}")
    print(f"Production approved:               {release_gate['production_approved']} (explicit operator approval required)")
    if research_export_paths:
        print(f"Research-only export:              {research_export_paths['zip']}")
    print(f"Experiment ledger:                 {EXPERIMENT_LEDGER_PATH}")
    print(f"Model registry:                    {MODEL_REGISTRY_RESULT.get('registry_path', MODEL_REGISTRY_RESULT.get('error', 'disabled'))}")
    print(f"Held-out quality lab:               {'completed' if MODEL_QUALITY_LAB.get('completed') else MODEL_QUALITY_LAB.get('reason', 'not run')}")
    print(f"Automatic release checks:          {'PASS' if release_gate['automatic_checks_passed'] else 'FAIL'} (human review still required)")
    print("===========================================================\n")


