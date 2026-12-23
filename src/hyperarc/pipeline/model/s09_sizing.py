# ---------------------- Data-aware architecture selection --------------------
def _estimate_profile_parameters(vocab_size, d_model, n_heads, n_kv_heads, n_layers):
    head_dim = d_model // n_heads
    hidden = ((int(8 * d_model / 3) + 31) // 32) * 32
    embedding = vocab_size * d_model  # tied input embedding / LM head
    # Include Q/K normalization parameters as well as each block's two norms.
    per_layer = (2 * d_model * d_model + 2 * d_model * n_kv_heads * head_dim
                 + 3 * d_model * hidden + 2 * d_model + 2 * head_dim)
    return int(embedding + n_layers * per_layer + d_model)


def _count_tokens_capped(texts, tokenizer_obj, cap):
    """Count tokens in chunks; cap<=0 means inspect the full supplied dataset."""
    total = 0
    cap = int(cap or 0)
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        for start in range(0, len(text), 16_384):
            total += len(tokenizer_obj.encode(text[start:start + 16_384]))
            if cap > 0 and total >= cap:
                return cap
    return total


def _resolve_pretrain_token_budget(requested_cap, block_size):
    """Use explicit limits when supplied; otherwise reserve a small part of free RAM."""
    requested_cap = int(requested_cap or 0)
    if requested_cap > 0:
        return {"effective_cap": max(int(block_size) + 1, requested_cap), "policy": "explicit user token cap", "available_ram_bytes": None}
    if requested_cap < 0:
        return {"effective_cap": 0, "policy": "explicit unbounded token stream", "available_ram_bytes": _available_host_memory_bytes()}
    available_ram = _available_host_memory_bytes()
    if available_ram is None or available_ram <= 0:
        return {"effective_cap": 0, "policy": "unbounded token stream; host RAM query unavailable", "available_ram_bytes": None}
    # Python token lists, packed chunks and labels have substantial object overhead;
    # conservatively budget 96 bytes per token and use only 10% of currently free RAM.
    auto_cap = max(int(block_size) + 1, int((available_ram * 0.10) / 96))
    return {"effective_cap": auto_cap, "policy": "available-host-RAM autopilot cap", "available_ram_bytes": int(available_ram)}


_PRETRAIN_TOKEN_BUDGET = _resolve_pretrain_token_budget(PRETRAIN_MAX_TOKENS_REQUESTED, BLOCK_SIZE)
PRETRAIN_MAX_TOKENS = int(_PRETRAIN_TOKEN_BUDGET["effective_cap"])


def _auto_gpu_memory_fraction():
    """Fraction of visible VRAM available to the model, optimizer and activations."""
    try:
        requested = float(os.getenv("HYPERARC_GPU_MEMORY_FRACTION", "0.55"))
    except (TypeError, ValueError):
        requested = 0.55
    if not math.isfinite(requested):
        requested = 0.55
    # Keep substantial headroom for CUDA context, temporary tensors, and backend variance.
    return min(0.75, max(0.35, requested))


def _estimate_profile_training_memory_gib(vocab_size, profile):
    """Conservative planning estimate, not a substitute for live CUDA memory probing."""
    params = _estimate_profile_parameters(
        int(vocab_size), int(profile["d_model"]), int(profile["n_heads"]),
        int(profile["n_kv_heads"]), int(profile["n_layers"]),
    )
    d_model = int(profile["d_model"])
    n_heads = int(profile["n_heads"])
    n_layers = int(profile["n_layers"])
    block_size = int(profile["block_size"])
    # FP32 parameters + gradients + Adam moments, with a small extra margin.
    parameter_optimizer_bytes = params * 18
    # Saved per-layer activations for a one-sequence microbatch.
    activation_bytes = 12 * block_size * d_model * n_layers * 2
    # Conservative attention-workspace allowance for implementations that cannot
    # use a memory-efficient SDPA kernel. Actual SDPA kernels may use much less.
    attention_workspace_bytes = 4 * n_heads * block_size * block_size * n_layers
    return (parameter_optimizer_bytes + activation_bytes + attention_workspace_bytes) / (1024 ** 3)


_DATA_MODEL_PROFILES = [
    {"name": "Micro",  "d_model": 64,  "n_heads": 4,  "n_kv_heads": 2, "n_layers": 2,  "block_size": 128,
     "min_effective_tokens": 0, "min_prompts": 0, "min_answers": 0, "min_quality": 0},
    {"name": "Tiny",   "d_model": 96,  "n_heads": 4,  "n_kv_heads": 2, "n_layers": 3,  "block_size": 256,
     "min_effective_tokens": 15_000, "min_prompts": 20, "min_answers": 10, "min_quality": 5},
    {"name": "Base",   "d_model": 128, "n_heads": 4,  "n_kv_heads": 2, "n_layers": 4,  "block_size": 384,
     "min_effective_tokens": 100_000, "min_prompts": 100, "min_answers": 40, "min_quality": 10},
    {"name": "Medium", "d_model": 192, "n_heads": 6,  "n_kv_heads": 2, "n_layers": 6,  "block_size": 512,
     "min_effective_tokens": 500_000, "min_prompts": 300, "min_answers": 120, "min_quality": 18},
    {"name": "Large",  "d_model": 256, "n_heads": 8,  "n_kv_heads": 4, "n_layers": 8,  "block_size": 512,
     "min_effective_tokens": 2_000_000, "min_prompts": 800, "min_answers": 300, "min_quality": 30},
    {"name": "XL",     "d_model": 320, "n_heads": 10, "n_kv_heads": 2, "n_layers": 10, "block_size": 768,
     "min_effective_tokens": 7_000_000, "min_prompts": 2_000, "min_answers": 800, "min_quality": 40},
]

# Expand the architecture ladder from the actual visible GPU instead of stopping
# at a single hard-coded XL profile. Every added candidate must fit a conservative
# per-GPU memory estimate before it is eligible for data-aware selection.
_AUTO_GPU_MEMORY_FRACTION = _auto_gpu_memory_fraction()
_AUTO_GPU_MEMORY_BUDGET_GIB = GPU_AVAILABLE_VRAM_GIB * _AUTO_GPU_MEMORY_FRACTION
_auto_d_model = 384
while True:  # memory estimates naturally stop this ladder; there is no fixed model-size ceiling.
    _auto_n_heads = _auto_d_model // 64  # 64-dimensional attention heads.
    _auto_kv_choices = [
        value for value in range(1, min(8, max(1, _auto_n_heads // 2)) + 1)
        if _auto_n_heads % value == 0
    ]
    _auto_n_kv_heads = max(_auto_kv_choices) if _auto_kv_choices else 1
    _auto_n_layers = min(64, max(12, _auto_d_model // 32))
    _auto_block_size = min(4096, max(768, 2 ** int(math.ceil(math.log2(_auto_d_model)))))
    _auto_params = _estimate_profile_parameters(
        tokenizer.vocab_size, _auto_d_model, _auto_n_heads,
        _auto_n_kv_heads, _auto_n_layers,
    )
    _auto_profile = {
        "name": f"Auto-{_auto_d_model}",
        "d_model": _auto_d_model,
        "n_heads": _auto_n_heads,
        "n_kv_heads": _auto_n_kv_heads,
        "n_layers": _auto_n_layers,
        "block_size": _auto_block_size,
        "min_effective_tokens": int(_auto_params * AUTO_SIZE_MIN_TOKENS_PER_PARAMETER),
        "min_prompts": max(3_000, int(_auto_params / 50_000)),
        "min_answers": max(1_000, int(_auto_params / 150_000)),
        "min_quality": min(85, 40 + int(_auto_params / 250_000_000) * 5),
    }
    _auto_memory_gib = _estimate_profile_training_memory_gib(tokenizer.vocab_size, _auto_profile)
    if _auto_memory_gib > _AUTO_GPU_MEMORY_BUDGET_GIB:
        break
    _auto_profile["estimated_training_memory_gib"] = round(_auto_memory_gib, 3)
    _DATA_MODEL_PROFILES.append(_auto_profile)
    _auto_d_model += 128

# Keep the detected memory estimate attached to the original profiles too, so the
# planner and report describe the same memory assumptions for every candidate.
for _profile in _DATA_MODEL_PROFILES:
    _profile["estimated_training_memory_gib"] = round(
        _estimate_profile_training_memory_gib(tokenizer.vocab_size, _profile), 3
    )



def _prior_same_dataset_overfit_signal():
    """Use a previous report only when its dataset fingerprint exactly matches."""
    if not AUTO_SIZE_USE_PRIOR_OVERFIT_SIGNAL or not os.path.isfile(REPORT_PATH):
        return {"detected": False, "reason": "no eligible prior report"}
    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as handle:
            prior = json.load(handle)
        if prior.get("dataset_fingerprint_sha256") != DATASET_FINGERPRINT:
            return {"detected": False, "reason": "previous report is for a different dataset"}
        curve = [row for row in prior.get("training_curve", []) if isinstance(row, dict)]
        curve = [row for row in curve if isinstance(row.get("train_ce"), (int, float)) and isinstance(row.get("validation_ce"), (int, float))]
        if len(curve) < 3:
            return {"detected": False, "reason": "not enough comparable history"}
        latest = curve[-1]
        best_val = min(float(row["validation_ce"]) for row in curve)
        generalization_gap = float(latest["validation_ce"]) - float(latest["train_ce"])
        validation_upturn = float(latest["validation_ce"]) - best_val
        detected = generalization_gap >= 0.75 and validation_upturn >= 0.10
        return {
            "detected": bool(detected), "reason": "same-dataset prior-run heuristic",
            "generalization_gap_ce": round(generalization_gap, 5),
            "validation_upturn_ce": round(validation_upturn, 5),
            "report_path": REPORT_PATH,
        }
    except Exception as exc:
        return {"detected": False, "reason": f"prior report unavailable: {type(exc).__name__}"}


def _effective_training_compute_budget_flops():
    explicit = float(AUTO_SIZE_MAX_TRAINING_FLOPS or 0.0)
    measured_rate = float(AUTO_SIZE_ESTIMATED_FLOPS_PER_SECOND or 0.0)
    wall_seconds = float(MAX_TRAINING_WALL_SECONDS or 0.0)
    if explicit > 0:
        return explicit, "explicit_flop_budget"
    if measured_rate > 0 and wall_seconds > 0:
        return measured_rate * wall_seconds, "measured_flops_per_second_x_wall_budget"
    return None, "no_compute_budget_configured"


def _model_data_and_resource_plan(tokenizer_obj):
    normalized_prompts = [normalize_for_duplicate_check(p) for p, _ in train_pairs]
    normalized_answers = [normalize_for_duplicate_check(a) for _, a in train_pairs]
    prompt_count = len(set(normalized_prompts))
    answer_counts = Counter(normalized_answers)
    answer_count = len(answer_counts)
    n = sum(answer_counts.values())
    if n and answer_count > 1:
        entropy = -sum((c / n) * math.log(c / n) for c in answer_counts.values())
        normalized_entropy = entropy / math.log(answer_count)
    else:
        normalized_entropy = 0.0

    quality = float(DATA_QUALITY_REPORT.get("heuristic_data_quality_score_0_to_100", 0.0))
    # A transparent diversity proxy: frequency balance, unique responses/prompts,
    # and the existing dataset-quality heuristic. It is not a semantic-quality score.
    diversity = (
        0.45 * normalized_entropy
        + 0.25 * min(1.0, answer_count / 100.0)
        + 0.20 * min(1.0, prompt_count / 500.0)
        + 0.10 * (quality / 100.0)
    )
    instruction_texts = (pair_as_lm_text(pair) for pair in train_pairs)
    instruction_tokens = _count_tokens_capped(instruction_texts, tokenizer_obj, DATA_AWARE_TOKEN_SCAN_CAP)
    # Stage 1 packs external documents first and has a token cap. Count only the
    # amount of external text that could fit into that stage, not arbitrarily more.
    external_tokens = _count_tokens_capped(_external_train_docs, tokenizer_obj, PRETRAIN_MAX_TOKENS)
    external_doc_count = len(_external_train_docs)
    instruction_effective_tokens = instruction_tokens * (0.25 + 0.75 * diversity)
    external_doc_factor = 0.35 + 0.65 * min(1.0, external_doc_count / 100.0)
    external_effective_tokens = external_tokens * external_doc_factor
    effective_tokens = int(instruction_effective_tokens + external_effective_tokens)

    # GPU is a hard upper bound based on detected per-device memory, not a
    # fixed list of VRAM tiers. Stop at the first profile that exceeds the budget.
    gpu_max_index = -1
    for _idx, _profile in enumerate(_DATA_MODEL_PROFILES):
        _profile_memory_gib = _estimate_profile_training_memory_gib(
            tokenizer_obj.vocab_size, _profile
        )
        if _profile_memory_gib > _AUTO_GPU_MEMORY_BUDGET_GIB:
            break
        gpu_max_index = _idx
    if gpu_max_index < 0:
        _smallest_memory = _estimate_profile_training_memory_gib(
            tokenizer_obj.vocab_size, _DATA_MODEL_PROFILES[0]
        )
        raise RuntimeError(
            f"Visible GPU {GPU_NAME} has {GPU_VRAM_GIB:.2f} GiB total VRAM and "
            f"{GPU_AVAILABLE_VRAM_GIB:.2f} GiB currently available, but the conservative "
            f"minimum training estimate is {_smallest_memory:.2f} GiB. Reduce the model/context "
            "settings or use a GPU with more VRAM. Training will not silently fall back to CPU."
        )
    gpu_label = (
        f"{GPU_NAME}: {GPU_VRAM_GIB:.1f} GiB total / {GPU_AVAILABLE_VRAM_GIB:.1f} GiB available; "
        f"planning budget {_AUTO_GPU_MEMORY_FRACTION:.0%} ({_AUTO_GPU_MEMORY_BUDGET_GIB:.1f} GiB)"
    )

    prior_overfit_signal = _prior_same_dataset_overfit_signal()
    compute_budget_flops, compute_budget_source = _effective_training_compute_budget_flops()
    planned_optimizer_steps = max(0, int(TRAIN_STEPS)) + (max(0, int(PRETRAIN_MAX_STEPS)) if RUN_TWO_STAGE_TRAINING else 0)
    data_max_index = 0
    explanations = []
    candidate_estimates = []
    for idx, profile in enumerate(_DATA_MODEL_PROFILES):
        params = _estimate_profile_parameters(
            tokenizer_obj.vocab_size, profile["d_model"], profile["n_heads"],
            profile["n_kv_heads"], profile["n_layers"])
        tokens_per_param = effective_tokens / max(1, params)
        has_instruction_diversity = (
            prompt_count >= profile["min_prompts"]
            and answer_count >= profile["min_answers"]
            and quality >= profile["min_quality"]
        )
        has_general_corpus = (
            external_tokens >= max(5_000, int(profile["min_effective_tokens"] * 0.5))
            and external_doc_count >= (5 if idx <= 1 else 20 if idx <= 2 else 50 if idx <= 3 else 100)
        )
        token_threshold = max(
            int(profile["min_effective_tokens"]),
            int(params * AUTO_SIZE_MIN_TOKENS_PER_PARAMETER),
        )
        # Training compute is estimated with the common dense-transformer rule
        # FLOPs ~= 6 * parameters * tokens. This is a rough budgeting estimate,
        # not a performance or scaling-law guarantee.
        profile_token_budget = int(planned_optimizer_steps * max(1, TARGET_EFFECTIVE_BATCH) * max(1, profile["block_size"]))
        estimated_training_flops = float(6.0 * params * profile_token_budget)
        compute_ok = compute_budget_flops is None or estimated_training_flops <= compute_budget_flops
        qualifies = idx == 0 or (
            effective_tokens >= token_threshold
            and (has_instruction_diversity or has_general_corpus)
            and compute_ok
        )
        candidate_estimates.append({
            "profile": profile["name"], "estimated_parameters": int(params),
            "estimated_training_memory_gib_approx": round(_estimate_profile_training_memory_gib(tokenizer_obj.vocab_size, profile), 3),
            "gpu_memory_budget_met": bool(_estimate_profile_training_memory_gib(tokenizer_obj.vocab_size, profile) <= _AUTO_GPU_MEMORY_BUDGET_GIB),
            "planned_training_tokens_approx": profile_token_budget,
            "estimated_training_flops_approx": int(estimated_training_flops),
            "effective_data_tokens_per_parameter": round(effective_tokens / max(1, params), 6),
            "data_threshold_met": bool(effective_tokens >= token_threshold and (has_instruction_diversity or has_general_corpus)),
            "compute_budget_met": bool(compute_ok),
        })
        if qualifies:
            data_max_index = idx
        else:
            reason = f"{profile['name']}: needs ~{token_threshold:,} effective tokens plus sufficient prompt/answer diversity or a broader local corpus"
            if not compute_ok:
                reason += f"; estimated training FLOPs {estimated_training_flops:.3g} exceed configured budget {compute_budget_flops:.3g}"
            explanations.append(reason)

    # A same-dataset prior overfitting signal conservatively reduces the data cap
    # by one profile. This is advisory and cannot replace live validation.
    pre_overfit_data_index = data_max_index
    if prior_overfit_signal.get("detected") and data_max_index > 0:
        data_max_index -= 1
        explanations.append("Prior same-dataset run showed a possible overfit trend; capped data-supported profile one level lower.")

    selected_index = min(data_max_index, gpu_max_index)
    data_profile = dict(_DATA_MODEL_PROFILES[data_max_index])
    selected_profile = dict(_DATA_MODEL_PROFILES[selected_index])
    return {
        "data_profile": data_profile,
        "selected_profile": selected_profile,
        "data_max_profile_index": data_max_index,
        "gpu_max_profile_index": gpu_max_index,
        "gpu_limit": gpu_label,
        "train_pairs_after_split": len(train_pairs),
        "unique_training_prompts": prompt_count,
        "unique_training_answers": answer_count,
        "normalized_answer_entropy_0_to_1": round(normalized_entropy, 4),
        "answer_prompt_diversity_heuristic_0_to_1": round(diversity, 4),
        "dataset_quality_heuristic_0_to_100": round(quality, 2),
        "estimated_instruction_tokens_scanned": int(instruction_tokens),
        "estimated_external_corpus_tokens_usable_by_stage1": int(external_tokens),
        "external_training_documents": external_doc_count,
        "instruction_tokens_effective_after_diversity_discount": int(instruction_effective_tokens),
        "external_tokens_effective_after_document_count_discount": int(external_effective_tokens),
        "effective_data_tokens_for_sizing": int(effective_tokens),
        "minimum_effective_tokens_per_parameter_heuristic": float(AUTO_SIZE_MIN_TOKENS_PER_PARAMETER),
        "planned_optimizer_steps_for_compute_estimate": int(planned_optimizer_steps),
        "compute_budget_flops": compute_budget_flops,
        "compute_budget_source": compute_budget_source,
        "candidate_compute_estimates": candidate_estimates,
        "prior_overfit_signal": prior_overfit_signal,
        "data_profile_before_prior_overfit_cap_index": int(pre_overfit_data_index),
        "selection_rule": "data tokens + prompt/answer diversity + optional compute budget + prior overfit signal; generated architecture ladder is then clamped to a conservative GPU-memory estimate",
        "gpu_memory_planning_fraction": float(_AUTO_GPU_MEMORY_FRACTION),
        "gpu_memory_planning_budget_gib": round(_AUTO_GPU_MEMORY_BUDGET_GIB, 3),
        "gpu_memory_estimate_caveat": "Planning estimates are heuristic and backend-dependent; runtime microbatch probing and OOM recovery remain important. This does not guarantee a candidate fits every driver/kernel combination.",
        "budget_caveat": "FLOPs/token estimates are approximate; set AUTO_SIZE_MAX_TRAINING_FLOPS or measured AUTO_SIZE_ESTIMATED_FLOPS_PER_SECOND and MAX_TRAINING_WALL_SECONDS to activate explicit compute-budget limiting.",
        "reasons_profiles_not_selected": explanations,
    }



def choose_autopilot_batch_target(gpu_vram_gib, training_pair_count):
    """Pick a logical batch from detected GPU VRAM and dataset cardinality."""
    vram = max(0.0, float(gpu_vram_gib))
    pairs = max(0, int(training_pair_count))
    gpu_ceiling = 8 if vram < 6 else 16 if vram < 12 else 32 if vram < 24 else 64
    if pairs < 8:
        data_ceiling = max(1, pairs)
    elif pairs < 64:
        data_ceiling = 8
    elif pairs < 256:
        data_ceiling = 16
    elif pairs < 2048:
        data_ceiling = 32
    else:
        data_ceiling = 64
    return {
        "selected_effective_batch": max(1, min(gpu_ceiling, data_ceiling)),
        "gpu_batch_ceiling": gpu_ceiling,
        "data_batch_ceiling": data_ceiling,
    }


def estimate_autopilot_step_budget(token_count, effective_batch, block_size,
                                   target_data_passes, min_steps, max_steps,
                                   example_count=None):
    """Estimate optimizer updates from actual examples when known, else token volume.

    Instruction SFT samples examples (not arbitrary contiguous blocks), so using
    tokens/(batch*context) underestimates the updates needed to cover examples when
    target answers are shorter than the context window. `example_count` fixes that
    mismatch. The token-only fallback keeps the helper usable for general callers.
    """
    tokens = max(1, int(token_count))
    batch = max(1, int(effective_batch))
    context = max(1, int(block_size))
    try:
        passes = float(target_data_passes)
    except (TypeError, ValueError):
        passes = 1.0
    if not math.isfinite(passes):
        passes = 1.0
    passes = max(0.25, passes)
    if example_count is not None:
        examples = max(1, int(example_count))
        steps_per_pass = max(1, math.ceil(examples / batch))
        step_basis = "train_examples_per_effective_batch"
    else:
        examples = None
        steps_per_pass = max(1, math.ceil(tokens / max(1, batch * context)))
        step_basis = "tokens_per_effective_batch_context"
    raw_steps = int(math.ceil(steps_per_pass * passes))
    requested_maximum = int(max_steps)
    safety_ceiling_enabled = requested_maximum > 0
    # Zero means no arbitrary default ceiling: use the observed-data pass estimate.
    maximum = max(1, requested_maximum) if safety_ceiling_enabled else max(1, raw_steps, int(min_steps))
    minimum = min(maximum, max(1, int(min_steps)))
    selected = min(maximum, max(minimum, raw_steps))
    return {
        "steps_per_pass": steps_per_pass,
        "raw_steps": raw_steps,
        "selected_steps": selected,
        "min_steps_effective": minimum,
        "max_steps_effective": maximum,
        "safety_ceiling_enabled": safety_ceiling_enabled,
        "target_data_passes_effective": passes,
        "step_basis": step_basis,
        "train_examples_for_budget": examples,
        "estimated_example_equivalent_passes": (selected * batch / examples if examples else None),
    }


# Autonomous training-budget selection: inspect the actual split and token lengths
# rather than assuming a fixed dataset size. Manual values remain available by
# setting HYPERARC_AUTO_PILOT=0 or editing the settings above.
AUTO_CONFIG_REPORT = {"enabled": bool(AUTO_PILOT_MODE), "source_mode": DATA_SOURCE_MODE}
if AUTO_PILOT_MODE and tokenizer_checkpoint is None:
    # Choose logical batch and optimizer budget from detected hardware + data.
    # Physical microbatch is probed later against actual GPU memory.
    _previous_effective_batch = int(TARGET_EFFECTIVE_BATCH)
    _batch_plan = choose_autopilot_batch_target(GPU_AVAILABLE_VRAM_GIB, len(train_pairs))
    TARGET_EFFECTIVE_BATCH = int(_batch_plan["selected_effective_batch"])
    REQUESTED_BATCH_SIZE = max(1, min(int(REQUESTED_BATCH_SIZE), TARGET_EFFECTIVE_BATCH, len(train_pairs)))
    _auto_train_texts = (pair_as_lm_text(pair) for pair in train_pairs)
    _auto_train_tokens = _count_tokens_capped(_auto_train_texts, tokenizer, DATA_AWARE_TOKEN_SCAN_CAP)
    _auto_effective_batch = max(1, int(TARGET_EFFECTIVE_BATCH))
    _auto_block = max(128, int(BLOCK_SIZE))
    _step_budget = estimate_autopilot_step_budget(
        _auto_train_tokens, _auto_effective_batch, _auto_block,
        AUTO_TARGET_DATA_PASSES, AUTO_MIN_TRAIN_STEPS, AUTO_MAX_TRAIN_STEPS,
        example_count=len(train_pairs),
    )
    _auto_steps_per_pass = int(_step_budget["steps_per_pass"])
    _auto_raw_steps = int(_step_budget["raw_steps"])
    _auto_steps = int(_step_budget["selected_steps"])
    _gpu_batch_target = int(_batch_plan["gpu_batch_ceiling"])
    _data_batch_target = int(_batch_plan["data_batch_ceiling"])
    _auto_previous_steps = TRAIN_STEPS
    TRAIN_STEPS = _auto_steps
    WARMUP_STEPS = min(max(1, int(round(TRAIN_STEPS * 0.05))), max(1, TRAIN_STEPS // 10))
    # Scale stage-1 work to the data as well; if no optional general corpus exists,
    # the stage still uses only the train split, not validation/test examples.
    if RUN_TWO_STAGE_TRAINING:
        _auto_pretrain_step_target = max(1, int(math.ceil(TRAIN_STEPS * 0.35)))
        PRETRAIN_MAX_STEPS = min(int(PRETRAIN_MAX_STEPS), _auto_pretrain_step_target) if int(PRETRAIN_MAX_STEPS) > 0 else _auto_pretrain_step_target
    AUTO_CONFIG_REPORT.update({
        "train_pairs": len(train_pairs), "validation_pairs": len(val_pairs), "test_pairs": len(test_pairs),
        "estimated_training_tokens_scanned": int(_auto_train_tokens),
        "target_data_passes": float(AUTO_TARGET_DATA_PASSES),
        "previous_effective_batch_target": int(_previous_effective_batch),
        "selected_effective_batch_target": int(TARGET_EFFECTIVE_BATCH),
        "selected_requested_microbatch_before_gpu_probe": int(REQUESTED_BATCH_SIZE),
        "gpu_batch_ceiling_from_available_vram": int(_gpu_batch_target),
        "data_batch_ceiling_from_pair_count": int(_data_batch_target),
        "estimated_steps_per_pass": int(_auto_steps_per_pass),
        "previous_train_steps": int(_auto_previous_steps), "selected_train_steps": int(TRAIN_STEPS),
        "selected_warmup_steps": int(WARMUP_STEPS), "selected_pretrain_max_steps": int(PRETRAIN_MAX_STEPS if RUN_TWO_STAGE_TRAINING else 0),
        "max_train_steps_safety_ceiling": int(_step_budget["max_steps_effective"]) if _step_budget["safety_ceiling_enabled"] else None,
        "explicit_safety_ceiling_enabled": bool(_step_budget["safety_ceiling_enabled"]),
        "min_train_steps_effective": int(_step_budget["min_steps_effective"]),
        "raw_unclamped_step_estimate": int(_auto_raw_steps),
        "step_budget_basis": _step_budget.get("step_basis"),
        "estimated_example_equivalent_passes": _step_budget.get("estimated_example_equivalent_passes"),
        "selection_note": "SFT steps are estimated from usable training-example count / effective batch (rather than token_count/context alone), then adjusted by requested example-equivalent passes; validation-based early stopping remains authoritative. Sampling is random with replacement, so coverage is expected rather than a strict epoch guarantee.",
    })
    print("\n================ AUTOPILOT CONFIG PLAN ================")
    print(f"Mode: autonomous | dataset pairs={len(TRAINING_PAIRS):,} | train tokens scanned={_auto_train_tokens:,}")
    print(f"Training budget: {_auto_steps_per_pass:,} example-based steps/pass x {AUTO_TARGET_DATA_PASSES:g} example-equivalent passes -> {TRAIN_STEPS:,} optimizer steps")
    _auto_ceiling_label = f"{_step_budget['max_steps_effective']:,}" if _step_budget["safety_ceiling_enabled"] else "none (data-pass estimate)"
    print(f"Warmup={WARMUP_STEPS:,} | stage-1 cap={PRETRAIN_MAX_STEPS if RUN_TWO_STAGE_TRAINING else 0:,} | explicit safety ceiling={_auto_ceiling_label}")
    print("This is a rule-based starting plan; live validation and overfit controls can stop/reduce training.")
    print("=======================================================\n")
else:
    # Resume fix: AutoPilot planning is skipped on resume, so restore the plan the
    # checkpoint was trained with. Without this the manual defaults above are used
    # and the resume-signature check rejects the checkpoint. Fresh runs never enter.
    if AUTO_PILOT_MODE and tokenizer_checkpoint is not None:
        _saved_plan = (tokenizer_checkpoint.get("resume_signature") or {}).get("training_settings", {})
        TRAIN_STEPS = int(_saved_plan.get("train_steps", TRAIN_STEPS))
        WARMUP_STEPS = int(_saved_plan.get("warmup_steps", WARMUP_STEPS))
        TARGET_EFFECTIVE_BATCH = int(_saved_plan.get("target_effective_batch", TARGET_EFFECTIVE_BATCH))
        REQUESTED_BATCH_SIZE = int(_saved_plan.get("requested_microbatch", REQUESTED_BATCH_SIZE))
        PRETRAIN_MAX_STEPS = int(_saved_plan.get("pretrain_max_steps", PRETRAIN_MAX_STEPS))
    AUTO_CONFIG_REPORT.update({"selection_note": "Manual configuration active or checkpoint resume locked; configured values preserved."})


# Choose the model dimensions before allocating weights. Resume preserves the
# checkpoint architecture exactly; otherwise data-aware sizing selects a profile.
_data_size_plan = _model_data_and_resource_plan(tokenizer)
_resume_config_obj = (tokenizer_checkpoint or {}).get("config", {}) if tokenizer_checkpoint else {}
if _resume_config_obj:
    applied_profile = {
        "name": "Checkpoint architecture (resume locked)",
        "d_model": int(_resume_config_obj.get("d_model", D_MODEL)),
        "n_heads": int(_resume_config_obj.get("n_heads", N_HEADS)),
        "n_kv_heads": int(_resume_config_obj.get("n_kv_heads", N_KV_HEADS)),
        "n_layers": int(_resume_config_obj.get("n_layers", N_LAYERS)),
        "block_size": int(_resume_config_obj.get("block_size", BLOCK_SIZE)),
    }
    print("Resume mode: preserving checkpoint architecture; data-aware sizing will not resize this run.")
elif AUTO_SIZE_MODEL_BY_DATA:
    applied_profile = dict(_data_size_plan["selected_profile"])
else:
    applied_profile = {
        "name": "Manual/default architecture (auto-sizing disabled)",
        "d_model": D_MODEL, "n_heads": N_HEADS, "n_kv_heads": N_KV_HEADS,
        "n_layers": N_LAYERS, "block_size": BLOCK_SIZE,
    }

_applied_profile_memory_gib = _estimate_profile_training_memory_gib(tokenizer.vocab_size, applied_profile)
if _applied_profile_memory_gib > _AUTO_GPU_MEMORY_BUDGET_GIB:
    raise RuntimeError(
        f"Selected/resumed architecture {applied_profile.get('name', '(unnamed)')} has an estimated "
        f"training-memory need of {_applied_profile_memory_gib:.2f} GiB, above the current GPU planning "
        f"budget of {_AUTO_GPU_MEMORY_BUDGET_GIB:.2f} GiB ({GPU_AVAILABLE_VRAM_GIB:.2f} GiB currently available). "
        "Free GPU memory, use a larger GPU, reduce the manual architecture/context, or start a fresh auto-sized run."
    )

# Set globals used by packing, generation, reporting and the standalone export.
D_MODEL = int(applied_profile["d_model"])
N_HEADS = int(applied_profile["n_heads"])
N_KV_HEADS = int(applied_profile["n_kv_heads"])
N_LAYERS = int(applied_profile["n_layers"])
BLOCK_SIZE = int(applied_profile["block_size"])
_model_size_parameters = _estimate_profile_parameters(
    tokenizer.vocab_size, D_MODEL, N_HEADS, N_KV_HEADS, N_LAYERS)
_data_size_plan["applied_profile"] = dict(applied_profile)
_data_size_plan["applied_profile"]["estimated_parameters"] = int(_model_size_parameters)
_data_size_plan["applied_profile"]["effective_tokens_per_parameter"] = round(
    _data_size_plan["effective_data_tokens_for_sizing"] / max(1, int(_model_size_parameters)), 4)
_data_size_plan["data_profile"]["estimated_parameters"] = _estimate_profile_parameters(
    tokenizer.vocab_size, _data_size_plan["data_profile"]["d_model"],
    _data_size_plan["data_profile"]["n_heads"], _data_size_plan["data_profile"]["n_kv_heads"],
    _data_size_plan["data_profile"]["n_layers"])
_data_size_plan["selected_profile"]["estimated_parameters"] = _estimate_profile_parameters(
    tokenizer.vocab_size, _data_size_plan["selected_profile"]["d_model"],
    _data_size_plan["selected_profile"]["n_heads"], _data_size_plan["selected_profile"]["n_kv_heads"],
    _data_size_plan["selected_profile"]["n_layers"])
_data_size_plan["auto_size_model_by_data_enabled"] = bool(AUTO_SIZE_MODEL_BY_DATA)
_data_size_plan["auto_adapt_bpe_vocab_enabled"] = bool(AUTO_ADAPT_BPE_VOCAB_BY_DATA)
model_size_recommendation = dict(_data_size_plan)

if IS_MAIN_PROCESS:
    print("\n================ DATA-AWARE MODEL SIZING ================")
    print(f"Training split: {len(train_pairs):,} pairs | {model_size_recommendation['unique_training_prompts']:,} unique prompts | {model_size_recommendation['unique_training_answers']:,} unique answers")
    print(f"Estimated effective data tokens: {model_size_recommendation['effective_data_tokens_for_sizing']:,}")
    print(f"Data-supported profile: {model_size_recommendation['data_profile']['name']} ({model_size_recommendation['data_profile']['estimated_parameters']:,} estimated parameters)")
    print(f"GPU cap: {model_size_recommendation['gpu_limit']} | final applied profile: {applied_profile['name']}")
    print(f"Architecture applied: d_model={D_MODEL}, heads={N_HEADS}/{N_KV_HEADS} KV, layers={N_LAYERS}, context={BLOCK_SIZE}")
    if model_size_recommendation['effective_data_tokens_for_sizing'] < 100_000:
        print("DATA WARNING: the usable/diverse token budget is small; selecting a smaller model reduces—but does not eliminate—overfitting risk.")
    print("Sizing is a transparent heuristic, not a guarantee of quality; GPU memory is a hard cap, data breadth/diversity determines the data-side cap.")
    print("========================================================\n")

train_examples, train_encode_report = encode_pairs(train_pairs, tokenizer, BLOCK_SIZE)
val_examples, val_encode_report = encode_pairs(val_pairs, tokenizer, BLOCK_SIZE)
test_examples, test_encode_report = encode_pairs(test_pairs, tokenizer, BLOCK_SIZE) if test_pairs else ([], {"clipped_long_examples": 0, "dropped_empty_targets": 0})


def count_supervised_next_tokens(examples):
    """Count labels that actually survive the causal shift in collate()."""
    return int(sum(sum(label != -100 for label in labels[1:]) for _ids, labels in examples))


SUPERVISED_TARGET_TOKENS = {
    "train": count_supervised_next_tokens(train_examples),
    "validation": count_supervised_next_tokens(val_examples),
    "test": count_supervised_next_tokens(test_examples),
}
for _split_name, _count in SUPERVISED_TARGET_TOKENS.items():
    if (_split_name == "train" or _split_name == "validation") and _count <= 0:
        raise ValueError(f"{_split_name} split has no supervised next-token targets after masking/shift.")
print("Supervised next-token targets after prompt masking + causal shift: "
      + " | ".join(f"{name}={count:,}" for name, count in SUPERVISED_TARGET_TOKENS.items()))
pretrain_train_examples, pretrain_train_report = pack_causal_lm_texts(PRETRAIN_TRAIN_TEXTS, tokenizer, BLOCK_SIZE)
pretrain_val_examples, pretrain_val_report = pack_causal_lm_texts(PRETRAIN_VAL_TEXTS, tokenizer, BLOCK_SIZE)
print(f"Encoded instruction examples: {len(train_examples):,} train | {len(val_examples):,} validation | {len(test_examples):,} untouched test")
print(f"Packed stage-1 LM data: {pretrain_train_report['tokens']:,} train tokens / {len(pretrain_train_examples):,} chunks | {pretrain_val_report['tokens']:,} validation tokens / {len(pretrain_val_examples):,} chunks")
if train_encode_report["clipped_long_examples"] or val_encode_report["clipped_long_examples"]:
    print(f"Long examples clipped to context: train={train_encode_report['clipped_long_examples']}, validation={val_encode_report['clipped_long_examples']}")

# Fresh runs use the selected data-aware architecture. Resume runs reconstruct
# the exact saved architecture so a different GPU cannot silently resize it.
if tokenizer_checkpoint is not None and tokenizer_checkpoint.get("config"):
    saved_cfg = dict(tokenizer_checkpoint["config"])
    allowed_cfg_keys = set(Config.__dataclass_fields__.keys())
    cfg = Config(**{k: v for k, v in saved_cfg.items() if k in allowed_cfg_keys})
    if cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError("Resume checkpoint tokenizer/model vocabulary mismatch; disable resume or use its matching files.")
else:
    cfg = Config(
        vocab_size=tokenizer.vocab_size, block_size=BLOCK_SIZE, d_model=D_MODEL,
        n_heads=N_HEADS, n_kv_heads=N_KV_HEADS, n_layers=N_LAYERS, dropout=DROPOUT,
    )
cfg.validate()
# Execution-only checkpointing policy may safely follow the current GPU; it has no
# learned parameters and does not alter state-dict shapes.
cfg.activation_checkpointing = bool(AUTO_ACTIVATION_CHECKPOINTING and DEVICE == "cuda" and GPU_AVAILABLE_VRAM_GIB <= 20.0)
model = HyperArcV1(cfg).to(DEVICE)
training_model = model

# DistributedDataParallel is opt-in via torchrun/WORLD_SIZE>1. Keep `model` as the
# unwrapped module for stable checkpoint keys, inference, and export.
if DISTRIBUTED:
    from torch.nn.parallel import DistributedDataParallel
    training_model = DistributedDataParallel(
        model, device_ids=[LOCAL_RANK], output_device=LOCAL_RANK, broadcast_buffers=False,
        find_unused_parameters=False,
    )
elif USE_TORCH_COMPILE:
    try:
        training_model = torch.compile(model)
        if IS_MAIN_PROCESS:
            print("torch.compile enabled for training forwards; checkpoint/inference model remains unwrapped.")
    except Exception as exc:
        training_model = model
        if IS_MAIN_PROCESS:
            print(f"WARNING: torch.compile unavailable; continuing eager mode ({type(exc).__name__}: {exc}).")

# Architecture/tokenizer compatibility: strict for real architecture fields, but
# activation-checkpointing is deliberately excluded because it is runtime-only.
_ARCH_KEYS = ("vocab_size", "block_size", "d_model", "n_heads", "n_kv_heads", "n_layers", "dropout", "rope_base", "rope_scale", "qk_norm", "residual_scale", "sliding_window", "use_moe", "num_experts", "moe_every")
def tokenizer_fingerprint(tokenizer_obj):
    payload = json.dumps(tokenizer_obj.state_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def build_resume_signature(config_obj, tokenizer_obj):
    return {
        "architecture": {k: getattr(config_obj, k) for k in _ARCH_KEYS},
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer_obj),
        "dataset_fingerprint": DATASET_FINGERPRINT,
        "training_settings": {
            "train_steps": int(TRAIN_STEPS), "learning_rate": float(LEARNING_RATE),
            "min_learning_rate": float(MIN_LEARNING_RATE), "warmup_steps": int(WARMUP_STEPS),
            "weight_decay": float(WEIGHT_DECAY), "grad_clip_norm": float(GRAD_CLIP_NORM),
            "target_effective_batch": int(TARGET_EFFECTIVE_BATCH), "requested_microbatch": int(REQUESTED_BATCH_SIZE),
            "block_size": int(BLOCK_SIZE), "seed": int(SEED),
            "validation_fraction": float(VALIDATION_FRACTION), "test_fraction": float(TEST_FRACTION),
            "max_eval_batches": int(MAX_EVAL_BATCHES), "log_every": int(LOG_EVERY),
            "run_two_stage_training": bool(RUN_TWO_STAGE_TRAINING),
            "pretraining_data_fingerprint": PRETRAIN_DATA_FINGERPRINT,
            "pretrain_max_steps": int(PRETRAIN_MAX_STEPS), "pretrain_epochs": int(PRETRAIN_EPOCHS),
            "pretrain_learning_rate": float(PRETRAIN_LEARNING_RATE), "pretrain_min_learning_rate": float(PRETRAIN_MIN_LEARNING_RATE),
            "run_hparam_search": bool(RUN_HPARAM_SEARCH), "hparam_sweep_trials": HPARAM_SWEEP_TRIALS,
            "hparam_sweep_steps": int(HPARAM_SWEEP_STEPS),
            "run_preference_optimization": bool(RUN_PREFERENCE_OPTIMIZATION),
            "promote_preference_candidate_if_heldout_improves": bool(PROMOTE_PREFERENCE_CANDIDATE_IF_HELDOUT_IMPROVES),
            "preference_promotion_max_validation_ce_regression": float(PREFERENCE_PROMOTION_MAX_VALIDATION_CE_REGRESSION),
            "auto_train_controller": bool(AUTO_TRAIN_CONTROLLER),
            "auto_lr_reduce_after": int(AUTO_LR_REDUCE_AFTER), "auto_stop_after": int(AUTO_STOP_AFTER),
            "auto_lr_factor": float(AUTO_LR_FACTOR), "max_auto_lr_reductions": int(MAX_AUTO_LR_REDUCTIONS),
            "checkpoint_every": int(CHECKPOINT_EVERY), "auto_tune_microbatch": bool(AUTO_TUNE_MICROBATCH),
        },
    }

CURRENT_RESUME_SIGNATURE = build_resume_signature(cfg, tokenizer)
for _obj, _label in ((resume_obj, "instruction"), (pretrain_resume_obj, "stage-1")):
    if _obj is None:
        continue
    _saved_cfg = _obj.get("config", {})
    _saved_arch = {k: _saved_cfg.get(k) for k in _ARCH_KEYS if k in _saved_cfg}
    _current_arch = {k: getattr(cfg, k) for k in _ARCH_KEYS}
    if _saved_arch and _saved_arch != _current_arch:
        raise ValueError(f"{_label} resume checkpoint architecture mismatch. Disable resume or restore the original model settings.")
    _saved_sig = _obj.get("resume_signature")
    if _saved_sig and _saved_sig != CURRENT_RESUME_SIGNATURE:
        raise ValueError(f"{_label} resume checkpoint training/tokenizer settings differ from this run. Keep settings unchanged or disable resume explicitly.")
    if not _saved_sig and IS_MAIN_PROCESS:
        print(f"WARNING: legacy {_label} checkpoint has no resume signature; only dataset/model checks can be performed.")

