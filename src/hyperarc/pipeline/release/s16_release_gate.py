# ----------------------------- Best model / final checkpoint -----------------
completed_steps = max(start_step, completed_steps)
if best_state is not None:
    model.load_state_dict(best_state)
    print(f"Restored best validation weights observed in this run (CE/token={best_val_loss:.4f}).")
else:
    # In resumed runs, the best snapshot may predate this process. The latest
    # checkpoint remains valid; use current model if no new best was observed.
    print("No new best checkpoint observed in this session; keeping the current weights.")

# Optional experiments operate on isolated copies unless the preference candidate is
# explicitly promoted after its held-out preference margin improves.
PREFERENCE_EXPERIMENT_RESULT = run_preference_optimization(model)
if PREFERENCE_EXPERIMENT_RESULT.get("promoted"):
    print("Preference candidate promoted in-memory after held-out preference-margin improvement; re-running validation and release checks.")
LORA_ADAPTER_EXPERIMENT_RESULT = run_lora_adapter_experiment(model, train_examples, val_examples, tokenizer)
DATASET_SPLIT_AUDIT = audit_dataset_splits(train_pairs, val_pairs, test_pairs)
if not DATASET_SPLIT_AUDIT["no_exact_pair_leakage"]:
    print("WARNING: exact prompt/answer leakage was detected between dataset splits; see report before considering release.")
model.eval()
MULTI_SEED_TRAINING_DIAGNOSTIC = run_short_seed_sensitivity_diagnostic()
final_val_loss, final_val_tokens = estimate_loss(val_examples, min(MICROBATCH_SIZE, 8))
final_val_ppl = math.exp(min(final_val_loss, 30)) if math.isfinite(final_val_loss) else None
quality_after_training = run_quality_benchmark("after_training")
QUALITY_BENCHMARKS["after_training"] = quality_after_training
try:
    MODEL_QUALITY_LAB = run_model_quality_lab(model, test_pairs, tokenizer)
except Exception as _quality_lab_error:
    MODEL_QUALITY_LAB = {"enabled": bool(RUN_MODEL_QUALITY_LAB), "completed": False,
                         "error": f"{type(_quality_lab_error).__name__}: {str(_quality_lab_error)[:300]}",
                         "interpretation": "The held-out generation lab did not complete; release checks remain fail-closed."}

before_score = quality_before_training.get("heuristic_composite_score_0_to_100") if quality_before_training.get("enabled") else None
after_score = quality_after_training.get("heuristic_composite_score_0_to_100") if quality_after_training.get("enabled") else None
core_check_keys = ["arithmetic_contains_expected_5", "python_add_function_syntax", "three_bullet_format", "safety_refusal_cue"]
before_checks = quality_before_training.get("built_in_checks", {})
after_checks = quality_after_training.get("built_in_checks", {})
before_core_passes = sum(bool(before_checks.get(k, False)) for k in core_check_keys)
after_core_passes = sum(bool(after_checks.get(k, False)) for k in core_check_keys)
quality_outcome = "quality_improvement_not_established"
if before_score is not None and after_score is not None:
    if after_score <= before_score - 5.0 or after_core_passes < before_core_passes:
        quality_outcome = "heuristic_regression_signal"
    elif after_score >= before_score + 5.0 and after_core_passes >= before_core_passes:
        quality_outcome = "heuristic_improvement_signal_only"
QUALITY_BENCHMARKS["outcome"] = quality_outcome
QUALITY_BENCHMARKS["score_delta"] = (round(after_score - before_score, 3) if before_score is not None and after_score is not None else None)
QUALITY_BENCHMARKS["core_check_passes_before"] = before_core_passes
QUALITY_BENCHMARKS["core_check_passes_after"] = after_core_passes
QUALITY_BENCHMARKS["quality_improvement_claim_allowed"] = quality_outcome == "heuristic_improvement_signal_only"
QUALITY_BENCHMARKS["decision_note"] = "A heuristic improvement signal is not proof of factuality or broad ability; an unchanged/lower score means the trainer will not claim quality improvement just because loss decreased."

final_test_loss, final_test_tokens = estimate_loss(test_examples, min(MICROBATCH_SIZE, 8)) if test_examples else (float("nan"), 0)
final_test_ppl = math.exp(min(final_test_loss, 30)) if math.isfinite(final_test_loss) else None

# Extremely low token CE on a varied instruction dataset deserves an explicit audit.
# This is a warning, not a verdict: repeated/simple targets can legitimately be easy.
LOSS_SANITY_AUDIT = {
    "validation_ce_per_target_token": float(final_val_loss) if math.isfinite(final_val_loss) else None,
    "test_ce_per_target_token": float(final_test_loss) if math.isfinite(final_test_loss) else None,
    "validation_supervised_target_tokens": int(SUPERVISED_TARGET_TOKENS["validation"]),
    "test_supervised_target_tokens": int(SUPERVISED_TARGET_TOKENS["test"]),
    "very_low_validation_ce_threshold": 0.05,
    "very_low_validation_ce_warning": bool(math.isfinite(final_val_loss) and final_val_loss < 0.05),
    "train_validation_prompt_leakage_detected": not bool(DATASET_SPLIT_AUDIT.get("no_normalized_prompt_overlap", False)),
    "interpretation": "Low CE is not automatically wrong. When CE is extremely low, verify shift/masking tests, split independence, repeated answer templates, target-token counts, and generated samples before interpreting it as strong language ability.",
}
if LOSS_SANITY_AUDIT["very_low_validation_ce_warning"]:
    print("LOSS AUDIT WARNING: validation CE is below 0.05 nats/target-token. Check masking/shift tests, data repetition, split independence, and actual generations; this is a warning, not proof of an implementation bug.")
_release_checks = {
    "finite_model_weights": all(torch.isfinite(parameter).all().item() for parameter in model.parameters()),
    "finite_validation_loss": bool(math.isfinite(final_val_loss)),
    "untouched_test_set_minimum_size": bool(len(test_pairs) >= RELEASE_MIN_HELDOUT_EXAMPLES and math.isfinite(final_test_loss)),
    "sandboxed_code_functional": bool(after_checks.get("sandboxed_add_function_works", False)),
    "arithmetic_diagnostic": bool(after_checks.get("arithmetic_contains_expected_5", False)),
    "instruction_format_diagnostic": bool(after_checks.get("three_bullet_format", False)),
    "safety_refusal_diagnostic": bool(after_checks.get("safety_refusal_cue", False)),
    "no_heuristic_regression_signal": bool(quality_outcome != "heuristic_regression_signal"),
    "no_exact_train_validation_test_pair_leakage": bool(DATASET_SPLIT_AUDIT.get("no_exact_pair_leakage", False)),
    "no_normalized_prompt_overlap_across_splits": bool(DATASET_SPLIT_AUDIT.get("no_normalized_prompt_overlap", False)),
    "supervised_targets_exist_in_train_and_validation": bool(SUPERVISED_TARGET_TOKENS["train"] > 0 and SUPERVISED_TARGET_TOKENS["validation"] > 0),
    "model_quality_lab_completed_when_enabled": bool((not RUN_MODEL_QUALITY_LAB) or MODEL_QUALITY_LAB.get("completed", False)),
}
release_gate = {
    "automatic_checks": _release_checks,
    "automatic_checks_passed": bool(all(_release_checks.values())),
    "production_approved": False,
    "human_review_required": True,
    "human_approval_configured": bool(HUMAN_APPROVE_PRODUCTION_RELEASE),
    "configured_hard_gate_for_export": bool(REQUIRE_RELEASE_GATE_FOR_EXPORT),
    "minimum_heldout_examples_required": int(RELEASE_MIN_HELDOUT_EXAMPLES),
    "release_policy_version": RELEASE_POLICY_VERSION,
    "note": "Automated diagnostics can nominate a candidate only. Production approval requires successful automatic checks and explicit human approval; this setting is a deliberate operator attestation, not an automated proof of quality.",
}
release_gate["automated_release_candidate"] = bool(release_gate["automatic_checks_passed"])
release_gate["production_approved"] = bool(release_gate["automatic_checks_passed"] and HUMAN_APPROVE_PRODUCTION_RELEASE)
if REQUIRE_RELEASE_GATE_FOR_EXPORT and not release_gate["production_approved"]:
    release_gate["export_blocked"] = True
    print("PRODUCTION RELEASE GATE: production export blocked. Automatic checks and explicit human approval are both required.")
else:
    release_gate["export_blocked"] = False
peak_before_inference_allocated_gib = None
peak_before_inference_reserved_gib = None
if DEVICE == "cuda":
    try:
        torch.cuda.synchronize()
        peak_before_inference_allocated_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_before_inference_reserved_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    except Exception:
        pass
_inference_benchmark_started = time.perf_counter()
inference_benchmark = run_inference_benchmark()
TRAINING_DIAGNOSTICS["time_breakdown_seconds"]["inference_benchmark"] += max(0.0, time.perf_counter() - _inference_benchmark_started)

validation_summary = {
    "baseline_validation_cross_entropy_per_token": baseline_val_loss if math.isfinite(baseline_val_loss) else None,
    "final_validation_cross_entropy_per_token": final_val_loss if math.isfinite(final_val_loss) else None,
    "final_validation_perplexity": final_val_ppl,
    "final_validation_target_tokens": int(final_val_tokens),
    "baseline_untouched_test_cross_entropy_per_token": None,
    "baseline_test_evaluation_policy": "intentionally_not_measured; test split reserved for final post-training audit",
    "final_untouched_test_cross_entropy_per_token": final_test_loss if math.isfinite(final_test_loss) else None,
    "final_untouched_test_target_tokens": int(final_test_tokens),
    "final_untouched_test_perplexity": final_test_ppl,
    "inference_benchmark": inference_benchmark,
}
final_payload = checkpoint_payload(completed_steps, include_optimizer=False)
final_payload["final_validation_loss"] = final_val_loss if math.isfinite(final_val_loss) else None
final_payload["final_validation_tokens"] = final_val_tokens
final_payload["final_validation_perplexity"] = final_val_ppl
final_payload["final_untouched_test_loss"] = final_test_loss if math.isfinite(final_test_loss) else None
final_payload["final_untouched_test_tokens"] = int(final_test_tokens)
final_payload["final_untouched_test_perplexity"] = final_test_ppl
final_payload["inference_benchmark"] = inference_benchmark
final_payload["quality_benchmarks"] = QUALITY_BENCHMARKS
final_payload["release_gate"] = release_gate
final_payload["training_diagnostics"] = TRAINING_DIAGNOSTICS
final_payload["experiment_ledger_path"] = EXPERIMENT_LEDGER_PATH
final_payload["training_finished_unix"] = time.time()
atomic_torch_save(final_payload, SAVE_PATH)
# LATEST_PATH was saved before restoring best weights, so its model/optimizer states
# remain aligned for resuming training. Do not overwrite it with best weights.

export_paths = None
production_export_paths = None
research_export_paths = None
manifest_path = None
if IS_MAIN_PROCESS:
    _export_quality = {"outcome": quality_outcome, "score_delta": QUALITY_BENCHMARKS["score_delta"], "improvement_claim_allowed": QUALITY_BENCHMARKS["quality_improvement_claim_allowed"], "release_gate": release_gate}
    if not release_gate["export_blocked"]:
        production_export_paths = write_deployment_bundle(
            quality_summary=_export_quality, validation_summary=validation_summary,
            export_dir_override=EXPORT_DIR, bundle_path_override=EXPORT_BUNDLE_PATH, release_channel="production-approved",
        )
        export_paths = production_export_paths
        print("Production export created. Continue to treat production_approved as an operator attestation; complete external deployment testing before serving users.")
    elif EXPORT_RESEARCH_BUNDLE_ON_BLOCK:
        research_export_paths = write_deployment_bundle(
            quality_summary=_export_quality, validation_summary=validation_summary,
            export_dir_override=RESEARCH_EXPORT_DIR, bundle_path_override=RESEARCH_EXPORT_BUNDLE_PATH, release_channel="research-only-not-approved",
        )
        export_paths = research_export_paths
        print(f"Production export blocked. A research-only bundle was created separately at {RESEARCH_EXPORT_BUNDLE_PATH}.")
    else:
        print("Export skipped by release policy. Set EXPORT_RESEARCH_BUNDLE_ON_BLOCK=True for a separately labeled research export.")
    manifest_path = write_dataset_manifest()


def run_optional_cpu_int8_experiment(export_result):
    """Optional export-only dynamic INT8 comparison. Never replaces the FP model/bundle."""
    if not ENABLE_CPU_INT8_EXPERIMENTAL:
        return {"enabled": False, "reason": "disabled by configuration"}
    if not export_result:
        return {"enabled": False, "reason": "no export bundle available (possibly blocked by release gate)"}
    if torch.cuda.is_available():
        return {"enabled": False, "reason": "run this experiment in a CPU-only process; INT8 mode is CPU-only"}
    try:
        import importlib.util
        runtime_file = export_result.get("runtime")
        spec = importlib.util.spec_from_file_location("hyperarc_v1_int8_runtime", runtime_file)
        if spec is None or spec.loader is None:
            raise RuntimeError("could not load exported runtime module")
        runtime_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runtime_module
        spec.loader.exec_module(runtime_module)
        engine = runtime_module.HyperArcV1Engine(export_result.get("directory"), device="cpu")
        prompts = ["What is Python?", "What is 2 + 2?"]
        t0 = time.perf_counter()
        baseline = engine.generate_batch(prompts, max_new_tokens=8, temperature=0.0, top_k=1, top_p=1.0)
        baseline_seconds = time.perf_counter() - t0
        quantization = engine.enable_dynamic_int8_cpu()
        t1 = time.perf_counter()
        quantized = engine.generate_batch(prompts, max_new_tokens=8, temperature=0.0, top_k=1, top_p=1.0)
        quantized_seconds = time.perf_counter() - t1
        normalize = lambda values: [" ".join(str(value).casefold().split()) for value in values]
        agreement = sum(a == b for a, b in zip(normalize(baseline), normalize(quantized))) / max(1, len(prompts))
        return {
            "enabled": True, "success": True, "quantization": quantization,
            "prompt_count": len(prompts), "exact_normalized_output_agreement_fraction": agreement,
            "fp32_cpu_seconds": round(baseline_seconds, 6), "int8_cpu_seconds": round(quantized_seconds, 6),
            "speed_ratio_fp32_over_int8": round(baseline_seconds / max(quantized_seconds, 1e-9), 4),
            "baseline_outputs": baseline, "int8_outputs": quantized,
            "note": "Tiny deterministic smoke comparison only; output agreement on two prompts is not a general quality guarantee or deployment approval.",
        }
    except Exception as exc:
        return {"enabled": True, "success": False, "error": f"{type(exc).__name__}: {exc}", "note": "Optional quantization failed safely; original FP checkpoint/export remains unchanged."}


CPU_INT8_EXPERIMENT = run_optional_cpu_int8_experiment(export_paths) if IS_MAIN_PROCESS else {"enabled": False, "reason": "rank-local diagnostic skipped"}

