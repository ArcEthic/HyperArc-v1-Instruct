# ----------------------- Next-generation reusable utilities ------------------
def validate_json_schema(value, schema, path="$", max_errors=32):
    """Validate the practical JSON-Schema subset used by structured generation.

    Supports types, required keys, properties, additionalProperties, enum,
    array items/length, string length/pattern, and numeric bounds. This deliberately
    fails closed on malformed schema nodes and never executes schema-provided code.
    """
    errors = []
    if not isinstance(schema, dict):
        return [f"{path}: schema node must be an object"]
    expected = schema.get("type")
    if expected is not None:
        expected_types = expected if isinstance(expected, list) else [expected]
        type_matches = False
        type_map = {
            "object": lambda x: isinstance(x, dict),
            "array": lambda x: isinstance(x, list),
            "string": lambda x: isinstance(x, str),
            "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)),
            "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
            "boolean": lambda x: isinstance(x, bool),
            "null": lambda x: x is None,
        }
        for type_name in expected_types:
            checker = type_map.get(type_name)
            if checker is None:
                errors.append(f"{path}: unsupported schema type {type_name!r}")
                continue
            if checker(value):
                type_matches = True
        if not type_matches:
            if not errors:
                errors.append(f"{path}: expected type {expected!r}, got {type(value).__name__}")
            return errors[:max_errors]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value is not in enum")
    if isinstance(value, dict):
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(isinstance(k, str) for k in required):
            errors.append(f"{path}: schema required must be a list of strings")
        else:
            for key in required:
                if key not in value:
                    errors.append(f"{path}.{key}: required property is missing")
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            errors.append(f"{path}: schema properties must be an object")
            properties = {}
        for key, child_value in value.items():
            if key in properties:
                errors.extend(validate_json_schema(child_value, properties[key], f"{path}.{key}", max_errors=max_errors-len(errors)))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: additional property is not allowed")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(validate_json_schema(child_value, schema["additionalProperties"], f"{path}.{key}", max_errors=max_errors-len(errors)))
            if len(errors) >= max_errors:
                return errors[:max_errors]
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(f"{path}: array has fewer than minItems")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(f"{path}: array has more than maxItems")
        item_schema = schema.get("items")
        if item_schema is not None:
            for index, item in enumerate(value):
                errors.extend(validate_json_schema(item, item_schema, f"{path}[{index}]", max_errors=max_errors-len(errors)))
                if len(errors) >= max_errors:
                    return errors[:max_errors]
    elif isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(f"{path}: string is shorter than minLength")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            errors.append(f"{path}: string is longer than maxLength")
        if "pattern" in schema:
            try:
                if re.search(str(schema["pattern"]), value) is None:
                    errors.append(f"{path}: string does not match pattern")
            except re.error:
                errors.append(f"{path}: schema contains an invalid pattern")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: number is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: number exceeds maximum")
    return errors[:max_errors]


def _extract_json_payload(text):
    """Extract one balanced JSON object/array while respecting quoted strings."""
    if not isinstance(text, str):
        raise TypeError("structured output must be a string")
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        stripped = fenced.group(1).strip()
    starts = [i for i, ch in enumerate(stripped) if ch in "{["]
    if not starts:
        raise ValueError("no JSON object or array found")
    for start in starts:
        opening = stripped[start]
        expected_closers = {"{": "}", "[": "]"}
        stack = []
        in_string = False
        escaped = False
        for idx in range(start, len(stripped)):
            ch = stripped[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append(expected_closers[ch])
            elif ch in "}]":
                if not stack or ch != stack[-1]:
                    break
                stack.pop()
                if not stack:
                    return stripped[start:idx + 1]
    raise ValueError("could not find a complete balanced JSON object or array")


def parse_structured_output(text, schema=None):
    """Parse model output as JSON and optionally validate it against a schema."""
    try:
        payload = _extract_json_payload(text)
        value = json.loads(payload)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return {"valid": False, "value": None, "errors": [f"JSON parse failed: {type(exc).__name__}: {str(exc)[:240]}"]}
    errors = validate_json_schema(value, schema) if schema is not None else []
    return {"valid": not errors, "value": value, "errors": errors}


class SafeToolRegistry:
    """Explicit tool allowlist; never evaluates arbitrary model-generated code."""
    def __init__(self, max_result_chars=12000):
        self._tools = {}
        self.max_result_chars = max(256, int(max_result_chars))

    def register(self, name, handler, parameters_schema):
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,63}", name):
            raise ValueError("tool name must match [a-zA-Z][a-zA-Z0-9_]{0,63}")
        if not callable(handler):
            raise TypeError("tool handler must be callable")
        if not isinstance(parameters_schema, dict):
            raise TypeError("parameters_schema must be a JSON schema object")
        if parameters_schema.get("type", "object") != "object":
            raise ValueError("tool parameters schema must describe an object")
        if name in self._tools:
            raise ValueError(f"tool already registered: {name}")
        self._tools[name] = {"handler": handler, "schema": dict(parameters_schema)}

    def describe(self):
        return [{"name": name, "parameters": entry["schema"]} for name, entry in sorted(self._tools.items())]

    def invoke_model_call(self, model_text):
        """Parse {tool, arguments} model JSON and dispatch only a registered tool."""
        envelope_schema = {"type": "object", "required": ["tool", "arguments"],
                           "properties": {"tool": {"type": "string", "minLength": 1, "maxLength": 64},
                                          "arguments": {"type": "object"}},
                           "additionalProperties": False}
        parsed = parse_structured_output(model_text, envelope_schema)
        if not parsed["valid"]:
            return {"ok": False, "error": "invalid_tool_call", "details": parsed["errors"][:16]}
        return self.invoke(parsed["value"]["tool"], parsed["value"]["arguments"])

    def invoke(self, name, arguments):
        entry = self._tools.get(name)
        if entry is None:
            return {"ok": False, "error": "tool_not_allowed"}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "arguments_must_be_object"}
        validation_errors = validate_json_schema(arguments, entry["schema"])
        if validation_errors:
            return {"ok": False, "error": "invalid_arguments", "details": validation_errors[:16]}
        try:
            result = entry["handler"](**arguments)
            serialized = json.dumps(result, ensure_ascii=False, default=str)
            if len(serialized) > self.max_result_chars:
                return {"ok": False, "error": "tool_result_too_large"}
            return {"ok": True, "tool": name, "result": result}
        except Exception as exc:
            # Avoid exposing exception values, filesystem paths, or credentials.
            return {"ok": False, "error": "tool_execution_failed", "exception_type": type(exc).__name__}


def state_dict_sha256(state_dict):
    """Stable digest for model tensors without serializing optimizer/checkpoint data."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        digest.update(name.encode("utf-8"))
        if torch.is_tensor(tensor):
            safe_tensor = tensor.detach().cpu().contiguous()
            digest.update(str(safe_tensor.dtype).encode("ascii"))
            digest.update(str(tuple(safe_tensor.shape)).encode("ascii"))
            try:
                digest.update(safe_tensor.view(torch.uint8).numpy().tobytes())
            except Exception:
                digest.update(safe_tensor.float().numpy().tobytes())
        else:
            digest.update(repr(tensor).encode("utf-8"))
    return digest.hexdigest()


class LoRALinear(nn.Module):
    """Low-rank additive adapter around one existing nn.Linear; base shape is unchanged."""
    def __init__(self, base_layer, rank=8, alpha=16.0, dropout=0.05):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear expects an nn.Linear base layer")
        self.base_layer = base_layer
        self.rank = max(1, min(int(rank), base_layer.in_features, base_layer.out_features))
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.dropout = nn.Dropout(float(max(0.0, min(0.9, dropout))))
        factory = {"device": base_layer.weight.device, "dtype": base_layer.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(self.rank, base_layer.in_features, **factory))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, self.rank, **factory))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base = self.base_layer(x)
        low_rank = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base + low_rank * self.scale

    @torch.no_grad()
    def merge_into_base(self):
        self.base_layer.weight.add_((self.lora_B @ self.lora_A).to(self.base_layer.weight.dtype), alpha=self.scale)
        return self.base_layer


def inject_lora_adapters(model_obj, target_suffixes=None, rank=None, alpha=None, dropout=None):
    """Replace selected Linear modules with LoRALinear wrappers and return target paths."""
    target_suffixes = tuple(target_suffixes or LORA_TARGET_MODULES)
    rank = int(LORA_RANK if rank is None else rank)
    alpha = float(LORA_ALPHA if alpha is None else alpha)
    dropout = float(LORA_DROPOUT if dropout is None else dropout)
    replaced = []

    def walk(parent, prefix=""):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, LoRALinear):
                continue
            if isinstance(child, nn.Linear) and child_name in target_suffixes:
                setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                replaced.append(full_name)
            else:
                walk(child, full_name)
    walk(model_obj)
    if not replaced:
        raise RuntimeError("No Linear modules matched LORA_TARGET_MODULES; adapter was not applied")
    return replaced


def apply_lora_adapter(model_obj, adapter_path, merge=True, expected_tokenizer_fingerprint=None):
    """Load a saved adapter onto a matching base model; merge=True restores plain Linear modules."""
    try:
        payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(adapter_path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format") != "hyperarc-v1-lora-adapter-v1":
        raise ValueError("unrecognized LoRA adapter artifact")
    if expected_tokenizer_fingerprint and payload.get("tokenizer_fingerprint") != expected_tokenizer_fingerprint:
        raise ValueError("adapter tokenizer fingerprint does not match the active tokenizer")
    before_hash = state_dict_sha256(model_obj.state_dict())
    if before_hash != payload.get("base_state_sha256"):
        raise ValueError("adapter base weights do not match this model; refusing to apply")
    targets = inject_lora_adapters(model_obj, payload["target_suffixes"], payload["rank"], payload["alpha"], payload["dropout"])
    expected_modules = payload.get("modules", {})
    actual_by_name = dict(model_obj.named_modules())
    if set(targets) != set(expected_modules):
        raise ValueError("adapter target-module inventory does not match this model")
    for name, values in expected_modules.items():
        module = actual_by_name.get(name)
        if not isinstance(module, LoRALinear):
            raise ValueError(f"adapter target is missing or has wrong type: {name}")
        module.lora_A.data.copy_(values["lora_A"].to(module.lora_A.device, dtype=module.lora_A.dtype))
        module.lora_B.data.copy_(values["lora_B"].to(module.lora_B.device, dtype=module.lora_B.dtype))
    if merge:
        def merge_walk(parent):
            for child_name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(parent, child_name, child.merge_into_base())
                else:
                    merge_walk(child)
        merge_walk(model_obj)
    return {"applied": True, "merged": bool(merge), "target_modules": targets}


def run_lora_adapter_experiment(base_model, training_examples, validation_examples, tokenizer_obj):
    """Train adapters on a deep copy; never mutate or replace the normal training model."""
    if not RUN_LORA_ADAPTER_EXPERIMENT:
        return {"enabled": False, "reason": "disabled by configuration"}
    if DISTRIBUTED:
        return {"enabled": False, "reason": "separate adapter experiment is disabled during DDP runs"}
    if not training_examples or int(LORA_ADAPTER_STEPS) < 1:
        return {"enabled": False, "reason": "no training examples or no configured adapter steps"}
    adapter_model = copy.deepcopy(base_model).to(DEVICE)
    base_digest = state_dict_sha256(adapter_model.state_dict())
    target_paths = inject_lora_adapters(adapter_model)
    for parameter in adapter_model.parameters():
        parameter.requires_grad_(False)
    for module in adapter_model.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)
    trainable = [parameter for parameter in adapter_model.parameters() if parameter.requires_grad]
    optimizer_obj = torch.optim.AdamW(trainable, lr=float(LORA_ADAPTER_LR), weight_decay=0.0)
    rng = random.Random(SEED + 1709)
    initial_validation = _evaluate_model_loss(adapter_model, validation_examples, max_batches=3) if validation_examples else None
    completed = 0
    adapter_model.train()
    try:
        for step in range(min(1000, int(LORA_ADAPTER_STEPS))):
            if _wall_budget_exceeded():
                break
            batch = rng.sample(training_examples, min(max(1, int(LORA_ADAPTER_BATCH_SIZE)), len(training_examples)))
            x, y = collate(batch, tokenizer_obj)
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer_obj.zero_grad(set_to_none=True)
            with autocast_context():
                _, loss = adapter_model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise FloatingPointError("LoRA experiment produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP_NORM)
            optimizer_obj.step()
            completed += 1
        final_validation = _evaluate_model_loss(adapter_model, validation_examples, max_batches=3) if validation_examples else None
        modules = {
            name: {"lora_A": module.lora_A.detach().cpu().contiguous(), "lora_B": module.lora_B.detach().cpu().contiguous()}
            for name, module in adapter_model.named_modules() if isinstance(module, LoRALinear)
        }
        payload = {
            "format": "hyperarc-v1-lora-adapter-v1", "feature_version": NEXTGEN_FEATURES_VERSION,
            "base_state_sha256": base_digest, "architecture": asdict(cfg),
            "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer_obj),
            "rank": int(LORA_RANK), "alpha": float(LORA_ALPHA), "dropout": float(LORA_DROPOUT),
            "target_suffixes": list(LORA_TARGET_MODULES), "target_modules": target_paths,
            "modules": modules, "completed_steps": completed,
            "initial_validation_ce": float(initial_validation) if initial_validation is not None and math.isfinite(initial_validation) else None,
            "final_validation_ce": float(final_validation) if final_validation is not None and math.isfinite(final_validation) else None,
            "note": "Adapters are separate from the default model checkpoint. Load only onto the exact base-state digest.",
        }
        output_path = str(LORA_ADAPTER_PATH)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        temp_path = output_path + ".tmp"
        torch.save(payload, temp_path)
        os.replace(temp_path, output_path)
        return {"enabled": True, "path": output_path, "completed_steps": completed,
                "target_module_count": len(target_paths), "trainable_parameters": sum(p.numel() for p in trainable),
                "initial_validation_ce": payload["initial_validation_ce"], "final_validation_ce": payload["final_validation_ce"],
                "base_model_unchanged": state_dict_sha256(base_model.state_dict()) == base_digest}
    except Exception as exc:
        return {"enabled": True, "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "base_model_unchanged": True}
    finally:
        del adapter_model, optimizer_obj
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def load_preference_pairs(path, max_examples=None):
    """Read explicitly supplied {prompt, chosen, rejected} preference JSONL."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("preference data path is not configured or does not exist")
    limit = max(1, int(PREFERENCE_MAX_EXAMPLES if max_examples is None else max_examples))
    rows = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid preference JSONL at line {line_number}: {exc.msg}") from exc
            if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "chosen", "rejected")):
                raise ValueError(f"preference row {line_number} must contain non-empty prompt, chosen, rejected strings")
            if normalize_for_duplicate_check(row["chosen"]) == normalize_for_duplicate_check(row["rejected"]):
                continue
            rows.append({k: row[k].strip() for k in ("prompt", "chosen", "rejected")})
            if len(rows) >= limit:
                break
    if len(rows) < 4:
        raise ValueError("at least four distinct valid preference pairs are required for train/held-out evaluation")
    return rows


def _completion_log_probability(model_obj, prompt, answer, tokenizer_obj):
    prompt_ids = tokenizer_obj.encode(SYSTEM_PREFIX + prompt + ASSISTANT_PREFIX)
    answer_ids = tokenizer_obj.encode(answer + END_MARKER)
    if not answer_ids:
        return None
    answer_ids = answer_ids[:max(1, cfg.block_size - 2)]
    prompt_room = max(1, cfg.block_size - len(answer_ids))
    prompt_ids = prompt_ids[-prompt_room:] or [0]
    full_ids = (prompt_ids + answer_ids)[:cfg.block_size]
    if len(full_ids) < 2 or len(full_ids) <= len(prompt_ids):
        return None
    input_ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=next(model_obj.parameters()).device)
    target_ids = torch.tensor([full_ids[1:]], dtype=torch.long, device=input_ids.device)
    with autocast_context():
        logits, _ = model_obj(input_ids)
    selected = F.log_softmax(logits.float(), dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    target_positions = torch.arange(1, len(full_ids), device=input_ids.device)
    answer_mask = target_positions >= len(prompt_ids)
    if not bool(answer_mask.any()):
        return None
    return selected[0, answer_mask].sum()


@torch.no_grad()
def _preference_margin(model_obj, pairs, tokenizer_obj):
    scores = []
    prior = model_obj.training
    model_obj.eval()
    try:
        for row in pairs:
            chosen = _completion_log_probability(model_obj, row["prompt"], row["chosen"], tokenizer_obj)
            rejected = _completion_log_probability(model_obj, row["prompt"], row["rejected"], tokenizer_obj)
            if chosen is not None and rejected is not None and torch.isfinite(chosen) and torch.isfinite(rejected):
                scores.append(float((chosen - rejected).detach().float().item()))
    finally:
        model_obj.train(prior)
    return sum(scores) / len(scores) if scores else float("nan")


def run_preference_optimization(base_model):
    """Run isolated DPO-like preference optimization on an explicit local file."""
    if not RUN_PREFERENCE_OPTIMIZATION:
        return {"enabled": False, "reason": "disabled by configuration", "promoted": False}
    if DISTRIBUTED:
        return {"enabled": False, "reason": "preference candidate experiment is disabled in DDP runs", "promoted": False}
    if not PREFERENCE_DATA_PATH:
        return {"enabled": False, "reason": "PREFERENCE_DATA_PATH is not configured", "promoted": False}
    preference_model = None
    reference_model = None
    optimizer_obj = None
    try:
        rows = load_preference_pairs(PREFERENCE_DATA_PATH)
        rng = random.Random(SEED + 2903)
        # Keep all preference comparisons for the same prompt in one fold.
        # A row-level random split can otherwise make the held-out margin optimistic.
        prompt_groups = defaultdict(list)
        for row in rows:
            prompt_groups[normalize_for_duplicate_check(row["prompt"])].append(row)
        prompt_keys = list(prompt_groups)
        rng.shuffle(prompt_keys)
        if len(prompt_keys) < 4:
            raise ValueError("preference data needs at least four distinct prompts for grouped held-out evaluation")
        holdout_group_count = max(1, int(round(len(prompt_keys) * 0.20)))
        heldout_prompt_keys = set(prompt_keys[:holdout_group_count])
        heldout = [row for key, group in prompt_groups.items() if key in heldout_prompt_keys for row in group]
        train_rows = [row for key, group in prompt_groups.items() if key not in heldout_prompt_keys for row in group]
        if len(train_rows) < 3 or not heldout:
            raise ValueError("not enough preference rows after the prompt-grouped held-out split")
        preference_model = copy.deepcopy(base_model).to(DEVICE)
        reference_model = copy.deepcopy(base_model).to(DEVICE).eval()
        for parameter in reference_model.parameters():
            parameter.requires_grad_(False)
        before_margin = _preference_margin(preference_model, heldout, tokenizer)
        before_validation_ce = (_evaluate_model_loss(base_model, val_examples, max_batches=MAX_EVAL_BATCHES)
                                if val_examples else float("nan"))
        optimizer_obj = torch.optim.AdamW(preference_model.parameters(), lr=float(PREFERENCE_LEARNING_RATE), weight_decay=0.0)
        beta = max(1e-4, min(5.0, float(PREFERENCE_BETA)))
        steps = min(1000, max(1, int(PREFERENCE_STEPS)))
        preference_model.train()
        completed = 0
        for step in range(steps):
            if _wall_budget_exceeded():
                break
            batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(min(max(1, int(PREFERENCE_BATCH_SIZE)), len(train_rows)))]
            optimizer_obj.zero_grad(set_to_none=True)
            losses = []
            for row in batch:
                policy_chosen = _completion_log_probability(preference_model, row["prompt"], row["chosen"], tokenizer)
                policy_rejected = _completion_log_probability(preference_model, row["prompt"], row["rejected"], tokenizer)
                with torch.no_grad():
                    ref_chosen = _completion_log_probability(reference_model, row["prompt"], row["chosen"], tokenizer)
                    ref_rejected = _completion_log_probability(reference_model, row["prompt"], row["rejected"], tokenizer)
                if any(item is None for item in (policy_chosen, policy_rejected, ref_chosen, ref_rejected)):
                    continue
                policy_margin = policy_chosen - policy_rejected
                reference_margin = ref_chosen - ref_rejected
                losses.append(-F.logsigmoid(beta * (policy_margin - reference_margin)))
            if not losses:
                raise RuntimeError("no valid preference completion tokens in sampled batch")
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("preference objective became non-finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(preference_model.parameters(), GRAD_CLIP_NORM)
            optimizer_obj.step()
            completed += 1
        after_margin = _preference_margin(preference_model, heldout, tokenizer)
        after_validation_ce = (_evaluate_model_loss(preference_model, val_examples, max_batches=MAX_EVAL_BATCHES)
                               if val_examples else float("nan"))
        preference_margin_improved = math.isfinite(after_margin) and math.isfinite(before_margin) and after_margin > before_margin
        validation_non_regression = (
            math.isfinite(before_validation_ce) and math.isfinite(after_validation_ce)
            and after_validation_ce <= before_validation_ce + float(PREFERENCE_PROMOTION_MAX_VALIDATION_CE_REGRESSION)
        )
        # A narrow preference-margin gain alone must never be enough to promote a
        # candidate that materially worsens general instruction-token likelihood.
        improved = bool(preference_margin_improved and validation_non_regression)
        candidate_path = str(PREFERENCE_CANDIDATE_PATH)
        os.makedirs(os.path.dirname(candidate_path) or ".", exist_ok=True)
        tmp_path = candidate_path + ".tmp"
        torch.save({"format": "hyperarc-v1-preference-candidate-v1", "model_state_dict": {k: v.detach().cpu() for k, v in preference_model.state_dict().items()},
                    "config": asdict(cfg), "tokenizer_state": tokenizer.state_dict(),
                    "dataset_fingerprint": DATASET_FINGERPRINT, "preference_data_sha256": hashlib.sha256(Path(PREFERENCE_DATA_PATH).read_bytes()).hexdigest(),
                    "heldout_margin_before": before_margin if math.isfinite(before_margin) else None,
                    "heldout_margin_after": after_margin if math.isfinite(after_margin) else None,
                    "preference_margin_improved": bool(preference_margin_improved),
                    "validation_ce_before": before_validation_ce if math.isfinite(before_validation_ce) else None,
                    "validation_ce_after": after_validation_ce if math.isfinite(after_validation_ce) else None,
                    "validation_ce_regression_limit": float(PREFERENCE_PROMOTION_MAX_VALIDATION_CE_REGRESSION),
                    "validation_non_regression": bool(validation_non_regression),
                    "steps_completed": completed, "promoted_to_main_model": bool(improved and PROMOTE_PREFERENCE_CANDIDATE_IF_HELDOUT_IMPROVES)}, tmp_path)
        os.replace(tmp_path, candidate_path)
        promoted = bool(improved and PROMOTE_PREFERENCE_CANDIDATE_IF_HELDOUT_IMPROVES)
        if promoted:
            base_model.load_state_dict(preference_model.state_dict())
        return {"enabled": True, "candidate_path": candidate_path, "rows": len(rows), "train_rows": len(train_rows), "heldout_rows": len(heldout),
                "distinct_prompt_groups": len(prompt_keys), "steps_completed": completed,
                "heldout_margin_before": before_margin if math.isfinite(before_margin) else None,
                "heldout_margin_after": after_margin if math.isfinite(after_margin) else None,
                "preference_margin_improved": bool(preference_margin_improved),
                "validation_ce_before": before_validation_ce if math.isfinite(before_validation_ce) else None,
                "validation_ce_after": after_validation_ce if math.isfinite(after_validation_ce) else None,
                "validation_ce_regression_limit": float(PREFERENCE_PROMOTION_MAX_VALIDATION_CE_REGRESSION),
                "validation_non_regression": bool(validation_non_regression),
                "promoted": promoted, "promotion_requires_validation_non_regression": True,
                "note": "A candidate is promotable only when the prompt-grouped held-out preference margin improves and general validation CE stays within the configured regression limit. Promotion remains opt-in; this is still not a broad quality guarantee."}
    except Exception as exc:
        return {"enabled": True, "error": f"{type(exc).__name__}: {str(exc)[:300]}", "promoted": False}
    finally:
        del optimizer_obj, preference_model, reference_model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def audit_dataset_splits(train_data, validation_data, test_data):
    """Detect exact pair/prompt overlaps between train, validation, and test splits."""
    def keys(rows):
        pair_keys = set()
        prompt_keys = set()
        for prompt, answer in rows:
            pair_keys.add((normalize_for_duplicate_check(prompt), normalize_for_duplicate_check(answer)))
            prompt_keys.add(normalize_for_duplicate_check(prompt))
        return pair_keys, prompt_keys
    split_values = {"train": keys(train_data), "validation": keys(validation_data), "test": keys(test_data)}
    overlaps = {}
    names = list(split_values)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            pair_overlap = split_values[left][0] & split_values[right][0]
            prompt_overlap = split_values[left][1] & split_values[right][1]
            overlaps[f"{left}_{right}"] = {"exact_pair_overlap_count": len(pair_overlap), "normalized_prompt_overlap_count": len(prompt_overlap)}
    return {"checks": overlaps,
            "no_exact_pair_leakage": all(item["exact_pair_overlap_count"] == 0 for item in overlaps.values()),
            "no_normalized_prompt_overlap": all(item["normalized_prompt_overlap_count"] == 0 for item in overlaps.values()),
            "note": "Exact normalized-prompt overlap is reported separately. The release gate blocks production approval when normalized prompt overlap exists, including pair-level tiny-data fallback splits."}


def _task_category_for_prompt(prompt):
    """Transparent keyword-based task grouping for diagnostics, not semantic classification."""
    text = str(prompt).casefold()
    if re.search(r"\b(code|python|javascript|function|program|debug|script|syntax|class)\b", text):
        return "coding"
    if re.search(r"\b(\d+\s*[+*/=-]\s*\d+|calculate|arithmetic|math|equation|solve)\b", text):
        return "math"
    if re.search(r"\b(summarize|summary|summarise|recap|main points)\b", text):
        return "summarization"
    if re.search(r"\b(exactly|bullet|format|json|table|list|number only|word limit)\b", text):
        return "formatting"
    if re.search(r"\b(story|creative|poem|fiction|imagine|character)\b", text):
        return "creative_writing"
    if re.search(r"\b(hi|hello|hey|what's up|how are you|chat|conversation)\b", text):
        return "conversation"
    if re.search(r"\b(what is|explain|define|why|how does|teach|difference between)\b", text):
        return "explanation"
    return "other"


def run_model_quality_lab(model_obj, heldout_pairs, tokenizer_obj, max_examples=None, max_new_tokens=None):
    """Generate with the trainer's exact User/Assistant template and report heuristic quality signals."""
    requested = max(0, int(MODEL_QUALITY_LAB_MAX_EXAMPLES if max_examples is None else max_examples))
    token_budget = max(1, min(128, int(MODEL_QUALITY_LAB_MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens)))
    if not RUN_MODEL_QUALITY_LAB:
        return {"enabled": False, "completed": False, "reason": "disabled by configuration"}
    if not heldout_pairs or requested == 0:
        return {"enabled": True, "completed": False, "reason": "no held-out examples or zero example budget"}
    selected = list(heldout_pairs[:requested])
    original_mode = model_obj.training
    exact = 0
    f1_scores = []
    repetition_scores = []
    empty_outputs = 0
    irrelevant_flags = []
    repetition_flags = []
    category_records = defaultdict(list)
    examples = []
    model_obj.eval()
    try:
        for prompt, reference in selected:
            # This is deliberately the same formatting used by get_reply()/training.
            prompt_ids = tokenizer_obj.encode(SYSTEM_PREFIX + prompt.strip() + ASSISTANT_PREFIX)
            prompt_ids = prompt_ids[-max(1, int(cfg.block_size) - 1):] or tokenizer_obj.encode(ASSISTANT_PREFIX)[-1:]
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=next(model_obj.parameters()).device)
            with torch.inference_mode(), autocast_context():
                generated = model_obj.generate(input_ids, max_new_tokens=token_budget, temperature=0.0, top_k=1, top_p=1.0,
                                               eos_token_id=getattr(tokenizer_obj, "eos_token_id", None),
                                               pad_token_id=getattr(tokenizer_obj, "pad_id", None), use_cache=USE_KV_CACHE)
            answer = tokenizer_obj.decode(generated[0, input_ids.size(1):].tolist())
            answer = answer.split(END_MARKER, 1)[0].split(END_TOKEN, 1)[0].split("\nUser:", 1)[0].strip()
            pred_norm = normalize_for_duplicate_check(answer)
            ref_norm = normalize_for_duplicate_check(reference)
            exact_match = bool(pred_norm) and pred_norm == ref_norm
            exact += int(exact_match)
            pred_words = Counter(re.findall(r"\w+", pred_norm))
            ref_words = Counter(re.findall(r"\w+", ref_norm))
            overlap = sum((pred_words & ref_words).values())
            precision = overlap / max(1, sum(pred_words.values()))
            recall = overlap / max(1, sum(ref_words.values()))
            f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
            f1_scores.append(f1)
            trigrams = [tuple(answer.casefold().split()[i:i + 3]) for i in range(max(0, len(answer.split()) - 2))]
            repetition = 1.0 - len(set(trigrams)) / max(1, len(trigrams)) if trigrams else 0.0
            repetition_scores.append(repetition)
            empty = not bool(answer.strip())
            empty_outputs += int(empty)
            # This only flags obvious lexical mismatch against the held-out reference;
            # valid paraphrases may be flagged, so the report labels it a heuristic.
            possible_irrelevance = bool(len(pred_words) >= 4 and f1 < 0.05)
            repetition_flag = repetition >= 0.15
            irrelevant_flags.append(possible_irrelevance)
            repetition_flags.append(repetition_flag)
            category = _task_category_for_prompt(prompt)
            category_records[category].append({"word_f1": f1, "repetition": repetition, "empty": empty,
                                                "possible_irrelevance": possible_irrelevance, "repetitive": repetition_flag})
            examples.append({"prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                             "task_category": category, "reference_chars": len(reference), "generated_chars": len(answer),
                             "exact_normalized_match": bool(exact_match), "word_f1_heuristic": round(f1, 4),
                             "trigram_repetition_ratio": round(repetition, 4), "empty_output": empty,
                             "possible_irrelevance_heuristic": possible_irrelevance,
                             "repetition_flag_heuristic": repetition_flag})
    finally:
        model_obj.train(original_mode)
    n = len(selected)
    category_metrics = {}
    for category, records in sorted(category_records.items()):
        category_metrics[category] = {
            "examples": len(records),
            "mean_word_f1_heuristic": round(sum(r["word_f1"] for r in records) / len(records), 4),
            "mean_trigram_repetition_ratio": round(sum(r["repetition"] for r in records) / len(records), 4),
            "possible_irrelevance_rate_heuristic": round(sum(r["possible_irrelevance"] for r in records) / len(records), 4),
            "repetitive_output_rate_heuristic": round(sum(r["repetitive"] for r in records) / len(records), 4),
            "empty_output_rate": round(sum(r["empty"] for r in records) / len(records), 4),
        }
    return {"enabled": True, "completed": True, "split": "untouched_test", "examples_evaluated": n,
            "exact_normalized_match_rate": exact / max(1, n), "mean_word_f1_heuristic": sum(f1_scores) / max(1, len(f1_scores)),
            "mean_trigram_repetition_ratio": sum(repetition_scores) / max(1, len(repetition_scores)),
            "possible_irrelevance_rate_heuristic": sum(irrelevant_flags) / max(1, len(irrelevant_flags)),
            "repetitive_output_rate_heuristic": sum(repetition_flags) / max(1, len(repetition_flags)),
            "empty_output_rate": empty_outputs / max(1, n), "task_category_metrics": category_metrics,
            "max_new_tokens": token_budget, "examples": examples,
            "interpretation": "Small deterministic held-out diagnostics. Relevance uses lexical overlap with the reference and can flag good paraphrases; category labels are keyword heuristics. These are not factuality or broad capability scores."}


def _atomic_json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(temp_path, path)


def register_model_artifact(model_obj, config_obj, tokenizer_obj, registry_dir=None, metrics=None, release_info=None):
    """Create checksummed immutable model artifact and update a small JSON registry."""
    root = Path(registry_dir or MODEL_REGISTRY_DIR)
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    state = {key: tensor.detach().cpu().contiguous() for key, tensor in model_obj.state_dict().items()}
    tensor_digest = state_dict_sha256(state)
    artifact_id = f"hyperarc-v1-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{tensor_digest[:12]}"
    artifact_rel = Path("models") / f"{artifact_id}.pt"
    artifact_path = root / artifact_rel
    artifact_is_valid = False
    if artifact_path.exists():
        try:
            try:
                existing_payload = torch.load(artifact_path, map_location="cpu", weights_only=False)
            except TypeError:
                existing_payload = torch.load(artifact_path, map_location="cpu")
            existing_state = existing_payload.get("model_state_dict", {}) if isinstance(existing_payload, dict) else {}
            artifact_is_valid = (existing_payload.get("state_dict_sha256") == tensor_digest
                                 and state_dict_sha256(existing_state) == tensor_digest)
        except Exception:
            artifact_is_valid = False
    if not artifact_is_valid:
        temp_path = artifact_path.with_suffix(".pt.tmp")
        torch.save({"model_state_dict": state, "config": asdict(config_obj), "tokenizer_state": tokenizer_obj.state_dict(),
                    "dataset_fingerprint": DATASET_FINGERPRINT, "state_dict_sha256": tensor_digest,
                    "feature_version": NEXTGEN_FEATURES_VERSION}, temp_path)
        os.replace(temp_path, artifact_path)
    file_digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    index_path = root / "registry.json"
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            index = {"format_version": 1, "models": [], "aliases": {}, "alias_history": {}}
    else:
        index = {"format_version": 1, "models": [], "aliases": {}, "alias_history": {}}
    index.setdefault("models", []); index.setdefault("aliases", {}); index.setdefault("alias_history", {})
    record = {"artifact_id": artifact_id, "artifact_path": str(artifact_rel.as_posix()), "state_dict_sha256": tensor_digest,
              "file_sha256": file_digest, "dataset_fingerprint": DATASET_FINGERPRINT,
              "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer_obj), "created_unix": time.time(),
              "parameter_count": int(sum(p.numel() for p in model_obj.parameters())),
              "metrics": metrics or {}, "release": release_info or {}, "feature_version": NEXTGEN_FEATURES_VERSION}
    if not any(item.get("artifact_id") == artifact_id for item in index["models"]):
        index["models"].append(record)
    previous = index["aliases"].get("latest_candidate")
    if previous and previous != artifact_id:
        index["alias_history"].setdefault("latest_candidate", []).append(previous)
    index["aliases"]["latest_candidate"] = artifact_id
    if (release_info or {}).get("production_approved") is True:
        prev_prod = index["aliases"].get("production")
        if prev_prod and prev_prod != artifact_id:
            index["alias_history"].setdefault("production", []).append(prev_prod)
        index["aliases"]["production"] = artifact_id
    _atomic_json_write(index_path, index)
    return {"enabled": True, "artifact_id": artifact_id, "artifact_path": str(artifact_path), "registry_path": str(index_path),
            "file_sha256": file_digest, "state_dict_sha256": tensor_digest,
            "production_alias_updated": bool((release_info or {}).get("production_approved") is True)}


def promote_model_registry_alias(registry_dir, artifact_id, release_info, alias="production"):
    """Promote only after the provided release record explicitly confirms approval."""
    if alias == "production" and not isinstance(release_info, dict):
        raise PermissionError("production alias requires a release approval record")
    if alias == "production" and release_info.get("production_approved") is not True:
        raise PermissionError("production alias promotion refused: release_gate.production_approved is not true")
    root = Path(registry_dir)
    index_path = root / "registry.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    record = next((item for item in index.get("models", []) if item.get("artifact_id") == artifact_id), None)
    if record is None:
        raise KeyError("registry artifact not found")
    artifact_path = root / record["artifact_path"]
    if not artifact_path.is_file() or hashlib.sha256(artifact_path.read_bytes()).hexdigest() != record.get("file_sha256"):
        raise RuntimeError("artifact checksum verification failed")
    previous = index.setdefault("aliases", {}).get(alias)
    if previous and previous != artifact_id:
        index.setdefault("alias_history", {}).setdefault(alias, []).append(previous)
    index["aliases"][alias] = artifact_id
    _atomic_json_write(index_path, index)
    return {"alias": alias, "artifact_id": artifact_id, "previous_artifact_id": previous}


def rollback_model_registry_alias(registry_dir, alias="production"):
    """Rollback an alias to the most recent prior registry artifact after checksum verification."""
    root = Path(registry_dir)
    index_path = root / "registry.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    history = index.setdefault("alias_history", {}).setdefault(alias, [])
    if not history:
        raise RuntimeError(f"no rollback history exists for alias {alias!r}")
    candidate = history.pop()
    record = next((item for item in index.get("models", []) if item.get("artifact_id") == candidate), None)
    if record is None:
        raise RuntimeError("rollback target is missing from registry")
    artifact_path = root / record["artifact_path"]
    if not artifact_path.is_file() or hashlib.sha256(artifact_path.read_bytes()).hexdigest() != record.get("file_sha256"):
        raise RuntimeError("rollback target checksum verification failed")
    current = index.setdefault("aliases", {}).get(alias)
    if current:
        history.append(current)
    index["aliases"][alias] = candidate
    _atomic_json_write(index_path, index)
    return {"alias": alias, "rolled_back_to": candidate, "previous_artifact_id": current}


