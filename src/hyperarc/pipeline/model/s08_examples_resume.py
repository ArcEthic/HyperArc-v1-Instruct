# ----------------------------- Tokenized examples ---------------------------
def encode_pairs(pairs, tokenizer, block_size):
    """Encode prompt/target separately so prompt masking stays aligned for BPE."""
    examples = []
    dropped_empty_target = 0
    clipped = 0
    min_prompt_context = min(8, max(1, block_size // 8))
    end_ids = tokenizer.encode(END_MARKER)
    if not end_ids:
        end_ids = tokenizer.encode("<END>")

    for user, assistant in pairs:
        prompt = SYSTEM_PREFIX + user + ASSISTANT_PREFIX
        prompt_ids = tokenizer.encode(prompt)
        answer_ids = tokenizer.encode(assistant + END_MARKER)
        if not answer_ids:
            dropped_empty_target += 1
            continue

        max_answer_len = max(1, block_size - min_prompt_context)
        if len(answer_ids) > max_answer_len:
            clipped += 1
            if len(end_ids) < max_answer_len:
                answer_ids = answer_ids[:max_answer_len - len(end_ids)] + end_ids
            else:
                answer_ids = answer_ids[:max_answer_len]

        max_prompt_len = max(1, block_size - len(answer_ids))
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]
        ids = prompt_ids + answer_ids
        labels = ([-100] * len(prompt_ids)) + answer_ids[:]
        if len(ids) > block_size:
            ids = ids[-block_size:]
            labels = labels[-block_size:]
        # Keep all labels for prompt tokens masked even after defensive truncation.
        first_target = min(len(prompt_ids), len(labels))
        labels[:first_target] = [-100] * first_target
        if not any(label != -100 for label in labels):
            dropped_empty_target += 1
            continue
        examples.append((ids, labels))

    if not examples:
        raise ValueError("No usable examples after tokenization/truncation. Increase BLOCK_SIZE or inspect data.")
    return examples, {"clipped_long_examples": clipped, "dropped_empty_targets": dropped_empty_target}


def _token_weighted_loss_component(loss, valid_tokens, total_valid_tokens, distributed_world_size=1):
    """Scale mean-reduced microbatch CE into a token mean, including DDP averaging."""
    valid_tokens = int(valid_tokens)
    total_valid_tokens = int(total_valid_tokens)
    world_size = max(1, int(distributed_world_size))
    if total_valid_tokens <= 0:
        raise ValueError("total_valid_tokens must be positive")
    if valid_tokens < 0 or valid_tokens > total_valid_tokens:
        raise ValueError("valid_tokens must be between zero and total_valid_tokens")
    # DDP averages gradients across ranks; compensate so unequal target-token
    # counts across ranks still yield a global token-weighted objective.
    return loss * (valid_tokens * world_size / total_valid_tokens)


def collate(batch, tokenizer):
    max_len = max(len(ids) for ids, _ in batch)
    xs, ys = [], []
    for ids, labels in batch:
        x, y = ids[:-1], labels[1:]
        pad_n = max_len - 1 - len(x)
        xs.append(x + [tokenizer.pad_id] * pad_n)
        ys.append(y + [-100] * pad_n)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def pack_causal_lm_texts(texts, tokenizer, block_size, max_tokens=None):
    """Pack text into contiguous (block_size+1)-token chunks for causal LM training.

    A positive max_tokens is an explicit cap. Zero/negative means no configured
    token cap; the default value is resolved from the active autopilot budget.
    """
    separator_ids = tokenizer.encode(END_MARKER)
    if not separator_ids:
        separator_ids = tokenizer.encode("\n")
    stream = []
    requested_cap = PRETRAIN_MAX_TOKENS if max_tokens is None else int(max_tokens or 0)
    cap = max(int(block_size) + 1, requested_cap) if requested_cap > 0 else None
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        # Chunk long documents so a single very large text does not create an
        # equally large temporary token list before the RAM-aware cap is applied.
        for text_start in range(0, len(text), 16_384):
            encoded = tokenizer.encode(text[text_start:text_start + 16_384])
            if encoded:
                if cap is None:
                    stream.extend(encoded)
                else:
                    remaining = cap - len(stream)
                    if remaining <= 0:
                        break
                    stream.extend(encoded[:remaining])
            if cap is not None and len(stream) >= cap:
                break
        if cap is not None and len(stream) >= cap:
            break
        if cap is None:
            stream.extend(separator_ids)
        else:
            remaining = cap - len(stream)
            if remaining > 0:
                stream.extend(separator_ids[:remaining])
        if cap is not None and len(stream) >= cap:
            break
    packed = []
    stride = max(1, int(block_size))
    # One-token overlap makes each next-token target covered exactly once.
    for start in range(0, max(0, len(stream) - 1), stride):
        chunk = stream[start:start + stride + 1]
        if len(chunk) < 2:
            continue
        chunk = list(chunk)
        packed.append((chunk, chunk.copy()))  # labels are unmasked in stage 1.
    if not packed:
        raise ValueError("Stage-1 corpus produced fewer than two tokens. Add text or check the tokenizer.")
    return packed, {"tokens": len(stream), "packed_sequences": len(packed), "token_cap": cap}

# ----------------------------- Resume / tokenizer setup ----------------------
resume_obj = None
pretrain_resume_obj = None
if RESUME_TRAINING and (os.path.isfile(LATEST_PATH) or os.path.isfile(LATEST_PATH + ".bak")):
    resume_obj = safe_torch_load_checkpoint(LATEST_PATH, map_location="cpu")
    if resume_obj.get("dataset_fingerprint") != DATASET_FINGERPRINT:
        raise ValueError("Resume checkpoint dataset fingerprint differs. Set RESUME_TRAINING=False for a fresh run.")
    print(f"Instruction-stage resume requested: found checkpoint at step {resume_obj.get('step', 0)}.")
elif RESUME_TRAINING:
    print("RESUME_TRAINING=True but no latest instruction checkpoint exists; starting a new run.")
elif RESUME_PRETRAINING and (os.path.isfile(PRETRAIN_LATEST_PATH) or os.path.isfile(PRETRAIN_LATEST_PATH + ".bak")):
    pretrain_resume_obj = safe_torch_load_checkpoint(PRETRAIN_LATEST_PATH, map_location="cpu")
    if pretrain_resume_obj.get("pretrain_data_fingerprint") != PRETRAIN_DATA_FINGERPRINT:
        raise ValueError("Stage-1 resume checkpoint does not match your current data. Set RESUME_PRETRAINING=False for a fresh stage-1 run.")
    print(f"Stage-1 resume requested: found checkpoint at step {pretrain_resume_obj.get('step', 0)}.")
elif RESUME_PRETRAINING:
    print("RESUME_PRETRAINING=True but no stage-1 checkpoint exists; stage 1 will start fresh.")

tokenizer_checkpoint = resume_obj if resume_obj is not None else pretrain_resume_obj

# Choose a tokenizer vocabulary based on the amount of text available. A small
# dataset should not get a 4k-token embedding table by default when most entries
# would be poorly trained. The checkpoint tokenizer always wins during resume.
def recommend_bpe_vocab_size_from_data(pairs, text_documents):
    chars = sum(len(p) + len(a) for p, a in pairs)
    chars += sum(len(t) for t in text_documents if isinstance(t, str))
    if chars < 50_000:
        return 384
    if chars < 250_000:
        return 512
    if chars < 1_000_000:
        return 1_024
    if chars < 5_000_000:
        return 2_048
    if chars < 15_000_000:
        return 4_096
    return 8_192

if tokenizer_checkpoint is None and AUTO_ADAPT_BPE_VOCAB_BY_DATA and AUTO_SUBWORD_TOKENIZER:
    old_vocab_request = BPE_VOCAB_SIZE
    BPE_VOCAB_SIZE = recommend_bpe_vocab_size_from_data(train_pairs, PRETRAIN_TRAIN_TEXTS)
    print(f"Data-aware tokenizer target: BPE vocab {old_vocab_request:,} -> {BPE_VOCAB_SIZE:,} (based on local corpus size).")

tokenizer = make_tokenizer(train_pairs, tokenizer_checkpoint, extra_texts=PRETRAIN_TRAIN_TEXTS)

