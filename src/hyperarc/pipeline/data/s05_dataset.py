# ----------------------------- Dataset --------------------------------------
def _repair_jsonl_record(raw_line):
    """Parse valid JSON or cautiously repair common JSONL formatting mistakes."""
    line = raw_line.strip().lstrip("\ufeff")
    try:
        return json.loads(line), False
    except json.JSONDecodeError:
        pass

    normalized = []
    i = 0
    while i < len(line):
        if line[i] != "\\":
            normalized.append(line[i])
            i += 1
            continue
        if i + 1 < len(line):
            nxt = line[i + 1]
            if nxt in '"\\/bfnrt':
                normalized.extend(("\\", nxt))
                i += 2
                continue
            if nxt == "u" and i + 6 <= len(line):
                candidate = line[i:i + 6]
                if re.fullmatch(r"\\u[0-9a-fA-F]{4}", candidate):
                    normalized.append(candidate)
                    i += 6
                    continue
        normalized.append("\\\\")
        i += 1
    line = "".join(normalized)

    out = []
    in_string = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and in_string:
            out.append(ch)
            if i + 1 < len(line):
                out.append(line[i + 1])
                i += 2
            else:
                i += 1
            continue
        if ch == '"':
            if not in_string:
                in_string = True
                out.append(ch)
            else:
                j = i + 1
                while j < len(line) and line[j].isspace():
                    j += 1
                if j == len(line) or line[j] in ',:}]':
                    in_string = False
                    out.append(ch)
                else:
                    out.append('\\"')
            i += 1
            continue
        out.append(ch)
        i += 1

    repaired = re.sub(r",\s*([}\]])", r"\1", "".join(out))
    return json.loads(repaired), True


def _first_nonempty_string(row, field_names):
    """Return the first non-empty string among aliases, tolerating null/blank aliases."""
    for field_name in field_names:
        value = row.get(field_name)
        if isinstance(value, str) and value.strip():
            return value.strip(), field_name
    return None, None


DATASET_INGEST_MANIFEST = []


def load_training_pairs(path):
    """Read JSONL chat pairs, including the user's exact {prompt, response} schema.

    Accepted input field aliases:
      prompt side: prompt, user, instruction, input
      answer side: response, assistant, output, completion

    Each physical line must be one JSON object. Invalid rows are logged separately;
    the original dataset is never modified.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Training file not found: {path}\n"
            "Place a JSONL file at the configured DATA_PATH or set HYPERARC_HF_DATASET_ID. "
            "Expected one JSON object per line, for example: "
            '{"prompt": "What is Python?", "response": "Python is a programming language."}. '
            "Supported aliases are prompt/user/instruction/input and "
            "response/assistant/output/completion."
        )

    global DATASET_INGEST_MANIFEST
    DATASET_INGEST_MANIFEST = []
    pairs = []
    repaired_count = skipped_count = empty_count = schema_count = too_long_count = 0
    schema_counts = {"prompt/response": 0, "user/assistant": 0, "instruction/output": 0, "other supported aliases": 0}
    bad_path = path + ".bad_lines.jsonl"
    with open(path, "r", encoding="utf-8-sig") as f, open(bad_path, "w", encoding="utf-8") as bad_file:
        for line_number, raw_line in enumerate(f, start=1):
            if not raw_line.strip():
                continue
            try:
                row, was_repaired = _repair_jsonl_record(raw_line)
            except (json.JSONDecodeError, ValueError) as exc:
                skipped_count += 1
                bad_file.write(json.dumps({"line": line_number, "error": str(exc), "raw": raw_line.rstrip("\r\n")}, ensure_ascii=False) + "\n")
                continue

            if not isinstance(row, dict):
                skipped_count += 1
                bad_file.write(json.dumps({"line": line_number, "error": "JSON record is not an object", "raw": raw_line.rstrip("\r\n")}, ensure_ascii=False) + "\n")
                continue

            # Prefer the exact prompt/response schema shown in the user's dataset.
            # Choosing the first non-empty string also avoids a null/blank primary
            # alias masking a valid value in another supported field.
            user_text, user_field = _first_nonempty_string(
                row, ("prompt", "user", "instruction", "input")
            )
            assistant_text, assistant_field = _first_nonempty_string(
                row, ("response", "assistant", "output", "completion")
            )
            if user_text is None or assistant_text is None:
                user_aliases = ("prompt", "user", "instruction", "input")
                answer_aliases = ("response", "assistant", "output", "completion")
                has_blank_field = any(isinstance(row.get(key), str) and not row.get(key).strip() for key in user_aliases + answer_aliases)
                if has_blank_field:
                    empty_count += 1
                else:
                    schema_count += 1
                skipped_count += 1
                bad_file.write(json.dumps({"line": line_number, "error": "Missing non-empty string prompt/response fields or supported aliases", "raw": raw_line.rstrip("\r\n")}, ensure_ascii=False) + "\n")
                continue

            if user_field == "prompt" and assistant_field == "response":
                schema_counts["prompt/response"] += 1
            elif user_field == "user" and assistant_field == "assistant":
                schema_counts["user/assistant"] += 1
            elif user_field == "instruction" and assistant_field == "output":
                schema_counts["instruction/output"] += 1
            else:
                schema_counts["other supported aliases"] += 1
            if len(user_text) + len(assistant_text) > MAX_EXAMPLE_CHARS:
                too_long_count += 1
                skipped_count += 1
                bad_file.write(json.dumps({"line": line_number, "error": f"Record exceeds MAX_EXAMPLE_CHARS={MAX_EXAMPLE_CHARS}", "raw": raw_line[:1000]}, ensure_ascii=False) + "\n")
                continue

            pairs.append((user_text, assistant_text))
            DATASET_INGEST_MANIFEST.append({
                "line_number": int(line_number),
                "prompt_field": user_field,
                "response_field": assistant_field,
                "record_sha256": hashlib.sha256((user_text + "\0" + assistant_text).encode("utf-8")).hexdigest(),
                "normalized_pair_sha256": hashlib.sha256((normalize_for_duplicate_check(user_text) + "\0" + normalize_for_duplicate_check(assistant_text)).encode("utf-8")).hexdigest(),
                "was_repaired": bool(was_repaired),
            })
            if was_repaired:
                repaired_count += 1

    print("\n========== DATASET INGEST REPORT ==========")
    print(f"Valid records before de-duplication: {len(pairs):,}")
    print(f"Repaired JSON records:               {repaired_count:,}")
    print(f"Skipped records:                     {skipped_count:,}")
    print(f"  Schema errors:                     {schema_count:,}")
    print(f"  Empty text:                        {empty_count:,}")
    print(f"  Overlong records:                  {too_long_count:,}")
    print("  Schema counts:")
    for schema_name, schema_count_value in schema_counts.items():
        if schema_count_value:
            print(f"    {schema_name:<25} {schema_count_value:,}")
    print(f"Skipped-row log: {bad_path}")
    print("==========================================\n")
    if len(pairs) < 2:
        raise ValueError(f"Need at least 2 valid examples; found {len(pairs)}. See {bad_path}.")
    return pairs


def normalize_for_duplicate_check(text):
    return " ".join(text.casefold().split())


def load_huggingface_training_pairs(dataset_id):
    """Load a user-selected Hugging Face dataset and normalize common chat schemas."""
    if not dataset_id:
        raise ValueError("No local dataset was found and HYPERARC_HF_DATASET_ID is empty. Set a Hugging Face dataset ID or provide DATA_PATH.")
    try:
        from datasets import load_dataset
    except Exception:
        if _best_effort_install("datasets"):
            from datasets import load_dataset
        else:
            raise RuntimeError("Hugging Face dataset support needs the optional 'datasets' package. Install it or use a local JSONL file.")
    kwargs = {"split": HF_DATASET_SPLIT, "streaming": HF_DATASET_STREAMING}
    if HF_DATASET_CONFIG:
        kwargs["name"] = HF_DATASET_CONFIG
    if HF_DATASET_TOKEN:
        kwargs["token"] = HF_DATASET_TOKEN
    print(f"Loading Hugging Face dataset: {dataset_id} | config={HF_DATASET_CONFIG or '(default)'} | split={HF_DATASET_SPLIT} | streaming={HF_DATASET_STREAMING}")
    dataset = load_dataset(dataset_id, **kwargs)
    if HF_DATASET_STREAMING:
        print("NOTE: Hugging Face streaming avoids materializing the remote dataset cache up front, but this trainer currently retains normalized pairs in RAM for deduplication, split auditing, tokenization, and fingerprints. This is not yet a bounded-memory end-to-end streaming trainer.")
    pairs = []
    ingest = []
    user_keys = ("prompt", "user", "instruction", "input", "question")
    answer_keys = ("response", "assistant", "output", "completion", "answer")
    for index, row in enumerate(dataset):
        if HF_DATASET_MAX_RECORDS > 0 and index >= HF_DATASET_MAX_RECORDS:
            print(f"Hugging Face record cap reached: {HF_DATASET_MAX_RECORDS:,}")
            break
        if not isinstance(row, dict):
            continue
        user_text, user_field = _first_nonempty_string(row, user_keys)
        assistant_text, assistant_field = _first_nonempty_string(row, answer_keys)
        # Common chat-conversation schema: [{role: user, content: ...}, ...].
        if (user_text is None or assistant_text is None) and isinstance(row.get("messages"), list):
            messages = row["messages"]
            user_messages = [m.get("content", "") for m in messages if isinstance(m, dict) and str(m.get("role", "")).lower() in {"user", "human"} and isinstance(m.get("content"), str) and m.get("content", "").strip()]
            assistant_messages = [m.get("content", "") for m in messages if isinstance(m, dict) and str(m.get("role", "")).lower() in {"assistant", "bot"} and isinstance(m.get("content"), str) and m.get("content", "").strip()]
            if user_messages and assistant_messages:
                user_text, assistant_text = user_messages[-1].strip(), assistant_messages[-1].strip()
                user_field, assistant_field = "messages[user]", "messages[assistant]"
        # Some datasets use a conversation array under "conversations".
        if (user_text is None or assistant_text is None) and isinstance(row.get("conversations"), list):
            messages = row["conversations"]
            user_messages = [m.get("value", m.get("content", "")) for m in messages if isinstance(m, dict) and str(m.get("from", m.get("role", ""))).lower() in {"human", "user"}]
            assistant_messages = [m.get("value", m.get("content", "")) for m in messages if isinstance(m, dict) and str(m.get("from", m.get("role", ""))).lower() in {"gpt", "assistant", "bot"}]
            user_messages = [x.strip() for x in user_messages if isinstance(x, str) and x.strip()]
            assistant_messages = [x.strip() for x in assistant_messages if isinstance(x, str) and x.strip()]
            if user_messages and assistant_messages:
                user_text, assistant_text = user_messages[-1], assistant_messages[-1]
                user_field, assistant_field = "conversations[user]", "conversations[assistant]"
        if not user_text or not assistant_text:
            continue
        user_text, assistant_text = user_text.strip(), assistant_text.strip()
        if len(user_text) + len(assistant_text) > MAX_EXAMPLE_CHARS:
            continue
        pairs.append((user_text, assistant_text))
        ingest.append({
            "source": "huggingface", "row_number": index + 1,
            "prompt_field": user_field, "response_field": assistant_field,
            "record_sha256": hashlib.sha256((user_text + "\0" + assistant_text).encode("utf-8")).hexdigest(),
            "normalized_pair_sha256": hashlib.sha256((normalize_for_duplicate_check(user_text) + "\0" + normalize_for_duplicate_check(assistant_text)).encode("utf-8")).hexdigest(),
            "was_repaired": False,
        })
    global DATASET_INGEST_MANIFEST
    DATASET_INGEST_MANIFEST = ingest
    print(f"Hugging Face rows inspected: {index + 1 if 'index' in locals() else 0:,} | usable prompt/answer pairs: {len(pairs):,}")
    if len(pairs) < 2:
        raise ValueError("The selected Hugging Face split produced fewer than 2 usable prompt/answer pairs. Check its columns, split, and schema.")
    return pairs


def load_configured_dataset_pairs():
    global ACTIVE_DATASET_SOURCE
    mode = DATA_SOURCE_MODE
    if mode not in {"auto", "local", "huggingface"}:
        raise ValueError("HYPERARC_DATA_SOURCE must be one of: auto, local, huggingface")
    local_exists = os.path.isfile(DATA_PATH)
    if mode == "local" or (mode == "auto" and local_exists):
        if not local_exists:
            raise FileNotFoundError(f"DATA_SOURCE_MODE='local' but DATA_PATH does not exist: {DATA_PATH}")
        ACTIVE_DATASET_SOURCE = "local"
        print(f"Dataset source selected: local file ({DATA_PATH})")
        return load_training_pairs(DATA_PATH)
    if mode == "huggingface" or (mode == "auto" and HF_DATASET_ID):
        ACTIVE_DATASET_SOURCE = "huggingface"
        return load_huggingface_training_pairs(HF_DATASET_ID)
    raise FileNotFoundError(
        f"No dataset source available. Local file not found at {DATA_PATH!r}, and no Hugging Face dataset ID configured. "
        "Upload a JSONL file, set HYPERARC_HF_DATASET_ID='owner/dataset', or set DATA_PATH in the settings block."
    )

ACTIVE_DATASET_SOURCE = None
RAW_PAIRS = load_configured_dataset_pairs()
seen = set()
TRAINING_PAIRS = []
for user, assistant in RAW_PAIRS:
    key = (normalize_for_duplicate_check(user), normalize_for_duplicate_check(assistant))
    if key not in seen:
        seen.add(key)
        TRAINING_PAIRS.append((user, assistant))
duplicates_removed = len(RAW_PAIRS) - len(TRAINING_PAIRS)
if duplicates_removed:
    print(f"Removed {duplicates_removed:,} exact/whitespace/case-normalized duplicate pair(s).")
if len(TRAINING_PAIRS) < 2:
    raise ValueError("Fewer than two unique examples remain after de-duplication; add more distinct data.")
if len(TRAINING_PAIRS) < 30:
    print("WARNING: fewer than 30 unique pairs; validation metrics will be noisy and overfitting is likely.")

# Show target diversity honestly. Multiple differently phrased prompts with the
# same response are valid training records, but they do not add much answer diversity.
_normalized_targets = [normalize_for_duplicate_check(a) for _, a in TRAINING_PAIRS]
_unique_target_count = len(set(_normalized_targets))
_most_common_target_share = max(Counter(_normalized_targets).values(), default=0) / max(1, len(_normalized_targets))
print(f"Unique normalized answers: {_unique_target_count:,} / {len(TRAINING_PAIRS):,} examples")
print(f"Largest single-answer share: {_most_common_target_share:.1%}")
if _unique_target_count <= 5 or _most_common_target_share >= 0.50:
    print("DATA QUALITY WARNING: answer diversity is low. The trainer supports this data format, but repeated target text limits what the model can learn and generalize.")

# Stable dataset fingerprint prevents accidental resume with a different dataset.
_dataset_canonical = "\n".join(sorted(u + "\0" + a for u, a in TRAINING_PAIRS))
DATASET_FINGERPRINT = hashlib.sha256(_dataset_canonical.encode("utf-8")).hexdigest()

def _prompt_topic_terms(prompt):
    """Conservative local topic-key heuristic; no external embeddings/models used."""
    ignored = {
        "what", "explain", "can", "give", "describe", "tell", "how", "could", "please",
        "in", "the", "a", "an", "it", "i", "im", "is", "should", "when", "where",
        "why", "help", "basic", "main", "simple", "beginner", "friendly", "one", "sentence",
        "define", "summarize", "introduce", "learning", "about", "term", "idea", "key", "clear",
    }
    # Identify likely named concepts (e.g. Python, JavaScript) while ignoring common
    # sentence-initial capitalized words that are not topics.
    terms = re.findall(r"\b[A-Z][A-Za-z0-9_+#.-]{2,}\b", prompt)
    return {term.casefold() for term in terms if term.casefold() not in ignored}


def _prompt_word_set(prompt):
    stop = {
        "what", "is", "a", "an", "the", "to", "of", "and", "or", "in", "on", "for", "with",
        "can", "you", "me", "it", "this", "that", "how", "would", "could", "should", "i", "im",
        "please", "explain", "tell", "give", "describe", "define", "simple", "simply", "basic",
        "main", "idea", "about", "beginner", "friendly", "one", "sentence", "what", "does", "mean",
        "help", "understand", "learning", "know", "term", "refer", "think", "way", "key", "concept",
    }
    return {w for w in re.findall(r"[a-z0-9+#.-]+", normalize_for_duplicate_check(prompt)) if len(w) > 2 and w not in stop}


def build_dataset_quality_report(pairs):
    prompts = [p for p, _ in pairs]
    answers = [a for _, a in pairs]
    prompt_to_answers = defaultdict(set)
    for prompt, answer in pairs:
        prompt_to_answers[normalize_for_duplicate_check(prompt)].add(normalize_for_duplicate_check(answer))
    contradictory_prompt_groups = sum(1 for val in prompt_to_answers.values() if len(val) > 1)
    normalized_answers = [normalize_for_duplicate_check(a) for a in answers]
    answer_counts = Counter(normalized_answers)
    lengths_prompt = sorted(len(x) for x in prompts)
    lengths_answer = sorted(len(x) for x in answers)

    # Bounded lexical near-duplicate scan: indexed by shared non-stopword tokens,
    # then compared by Jaccard. This is a cheap proxy, not semantic similarity.
    word_sets = [_prompt_word_set(p) for p in prompts]
    inverted = defaultdict(set)
    for idx, word_set in enumerate(word_sets):
        for word in word_set:
            inverted[word].add(idx)
    scanned = 0
    near_pairs = []
    seen_pairs = set()
    for idx, word_set in enumerate(word_sets):
        candidates = set()
        for word in word_set:
            candidates.update(inverted[word])
        for j in sorted(candidates):
            if j <= idx:
                continue
            pair_key = (idx, j)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            scanned += 1
            if scanned > MAX_NEAR_DUPLICATE_PAIRS:
                break
            other = word_sets[j]
            union = len(word_set | other)
            similarity = len(word_set & other) / union if union else 0.0
            if similarity >= NEAR_DUPLICATE_JACCARD:
                near_pairs.append({"index_a": idx, "index_b": j, "jaccard": round(similarity, 4)})
        if scanned > MAX_NEAR_DUPLICATE_PAIRS:
            break

    def quantile(values, q):
        if not values:
            return 0
        return int(values[min(len(values) - 1, round((len(values) - 1) * q))])

    unique_answer_count = len(answer_counts)
    common_share = max(answer_counts.values(), default=0) / max(1, len(pairs))
    # A transparent heuristic score; never presented as a probability of correctness.
    size_score = min(1.0, len(pairs) / 500.0)
    diversity_score = unique_answer_count / max(1, len(pairs))
    conflict_penalty = min(0.5, 0.1 * contradictory_prompt_groups)
    quality_score = max(0.0, min(100.0, 100.0 * (0.55 * size_score + 0.45 * diversity_score) - 100.0 * conflict_penalty))
    return {
        "example_count": len(pairs),
        "unique_normalized_prompt_count": len(set(normalize_for_duplicate_check(x) for x in prompts)),
        "unique_normalized_answer_count": unique_answer_count,
        "largest_single_answer_share": round(common_share, 4),
        "conflicting_answers_for_same_normalized_prompt": contradictory_prompt_groups,
        "lexical_near_duplicate_prompt_pairs": near_pairs[:200],
        "lexical_near_duplicate_pairs_detected": len(near_pairs),
        "near_duplicate_similarity_metric": "word-set Jaccard; heuristic only, not semantic embeddings",
        "near_duplicate_pairs_scanned": min(scanned, MAX_NEAR_DUPLICATE_PAIRS),
        "prompt_character_length": {"min": min(lengths_prompt, default=0), "median": quantile(lengths_prompt, 0.5), "p90": quantile(lengths_prompt, 0.9), "max": max(lengths_prompt, default=0)},
        "answer_character_length": {"min": min(lengths_answer, default=0), "median": quantile(lengths_answer, 0.5), "p90": quantile(lengths_answer, 0.9), "max": max(lengths_answer, default=0)},
        "heuristic_data_quality_score_0_to_100": round(quality_score, 2),
        "heuristic_score_definition": "55% capped dataset-size score + 45% normalized answer diversity minus conflicts penalty; not a statistical quality estimate",
    }


split_rng = random.Random(SEED)
# Group by likely named topic only if there are enough distinct topics for a meaningful
# 3-way split. Otherwise, keep exact-prompt groups intact and explicitly report that
# topic generalization cannot be established from the available number of topics.
prompt_groups = defaultdict(list)
for user, assistant in TRAINING_PAIRS:
    prompt_groups[normalize_for_duplicate_check(user)].append((user, assistant))
all_topic_terms = [_prompt_topic_terms(user) for user, _ in TRAINING_PAIRS]
topic_doc_freq = Counter(term for terms in all_topic_terms for term in terms)
topic_groups = defaultdict(list)
for pair, terms in zip(TRAINING_PAIRS, all_topic_terms):
    usable_terms = sorted(term for term in terms if topic_doc_freq[term] >= 2)
    group_key = "topic:" + usable_terms[0] if usable_terms else "prompt:" + normalize_for_duplicate_check(pair[0])
    topic_groups[group_key].append(pair)
# Do not pretend lexical co-occurrence is topic metadata: grouping by an arbitrary
# token can create pathological folds (e.g., all "what" questions in one split).
# Without explicit topic/domain metadata, split by normalized prompt identity and
# report that genuinely topic-independent generalization has not been established.
use_topic_split = False
split_groups = {"prompt:" + key: value for key, value in prompt_groups.items()}
group_keys = list(split_groups)
split_rng.shuffle(group_keys)
if len(group_keys) >= 3:
    n_test_groups = max(1, int(round(len(group_keys) * TEST_FRACTION)))
    n_val_groups = max(1, int(round(len(group_keys) * VALIDATION_FRACTION)))
    if n_test_groups + n_val_groups >= len(group_keys):
        n_test_groups = 1
        n_val_groups = 1
    test_group_keys = set(group_keys[:n_test_groups])
    val_group_keys = set(group_keys[n_test_groups:n_test_groups + n_val_groups])
    train_group_keys = set(group_keys[n_test_groups + n_val_groups:])
    test_pairs = [pair for key, group in split_groups.items() for pair in group if key in test_group_keys]
    val_pairs = [pair for key, group in split_groups.items() for pair in group if key in val_group_keys]
    train_pairs = [pair for key, group in split_groups.items() for pair in group if key in train_group_keys]
    split_method = "named-topic groups" if use_topic_split else "normalized-prompt groups"
else:
    shuffled_pairs = list(TRAINING_PAIRS)
    split_rng.shuffle(shuffled_pairs)
    if len(shuffled_pairs) >= 3:
        test_pairs = shuffled_pairs[:1]
        val_pairs = shuffled_pairs[1:2]
        train_pairs = shuffled_pairs[2:]
        split_method = "pair-level fallback (too few groups)"
    else:
        test_pairs, val_pairs, train_pairs = [], shuffled_pairs[:1], shuffled_pairs[1:]
        split_method = "tiny-data fallback (no independent test set possible)"
        print("WARNING: fewer than three examples/groups; a separate untouched test set cannot be created.")
split_rng.shuffle(train_pairs)
split_rng.shuffle(val_pairs)
split_rng.shuffle(test_pairs)
DATA_QUALITY_REPORT = build_dataset_quality_report(TRAINING_PAIRS)
def _normalized_answer_set(pairs):
    return {normalize_for_duplicate_check(a) for _, a in pairs}
_train_answers = _normalized_answer_set(train_pairs)
_val_answers = _normalized_answer_set(val_pairs)
_test_answers = _normalized_answer_set(test_pairs)
DATA_QUALITY_REPORT["split_answer_overlap"] = {
    "train_validation_shared_normalized_answers": len(_train_answers & _val_answers),
    "train_test_shared_normalized_answers": len(_train_answers & _test_answers),
    "validation_test_shared_normalized_answers": len(_val_answers & _test_answers),
    "warning": "Repeated target answers across splits can make evaluation optimistic even when prompts differ.",
}
_split_pair_hashes = {}
for _split_name, _split_pairs in (("train", train_pairs), ("validation", val_pairs), ("test", test_pairs)):
    for _prompt, _answer in _split_pairs:
        _pair_hash = hashlib.sha256((normalize_for_duplicate_check(_prompt) + "\0" + normalize_for_duplicate_check(_answer)).encode("utf-8")).hexdigest()
        _split_pair_hashes[_pair_hash] = _split_name
_seen_manifest_pair_hashes = set()
for _record in DATASET_INGEST_MANIFEST:
    _normalized_hash = _record.get("normalized_pair_sha256")
    _record["pair_duplicate_removed"] = bool(_normalized_hash in _seen_manifest_pair_hashes)
    _seen_manifest_pair_hashes.add(_normalized_hash)
    _record["split"] = _split_pair_hashes.get(_normalized_hash, "duplicate_or_excluded")
print(f"Split: {len(train_pairs):,} train | {len(val_pairs):,} validation | {len(test_pairs):,} test pairs | method={split_method}")
print(f"Duplicate pairs removed: {duplicates_removed:,}")
print(f"Dataset quality heuristic: {DATA_QUALITY_REPORT['heuristic_data_quality_score_0_to_100']:.1f}/100 (diagnostic only)")
if not use_topic_split:
    print("DATA SPLIT WARNING: topic-independent split was not possible with the detected topics; target/subject leakage may remain.")
if DATA_QUALITY_REPORT["conflicting_answers_for_same_normalized_prompt"]:
    print(f"DATA WARNING: {DATA_QUALITY_REPORT['conflicting_answers_for_same_normalized_prompt']} normalized prompt(s) have conflicting answers; review the dataset.")

