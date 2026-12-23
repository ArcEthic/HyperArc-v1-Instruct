# ----------------------------- Parameter report ------------------------------
def human_count(n):
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.3f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.3f}M"
    if n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)


def show_parameter_report(model_to_report, cfg_to_report):
    total = sum(p.numel() for p in model_to_report.parameters())
    trainable = sum(p.numel() for p in model_to_report.parameters() if p.requires_grad)
    groups = {"Token embeddings / tied LM head": 0, "Attention (Q/K/V/O projections)": 0, "Feed-forward (SwiGLU / MoE)": 0, "Normalization": 0, "Other": 0}
    for name, param in model_to_report.named_parameters():
        count = param.numel()
        if name.startswith("token_emb."):
            groups["Token embeddings / tied LM head"] += count
        elif ".attn." in name:
            groups["Attention (Q/K/V/O projections)"] += count
        elif ".mlp." in name:
            groups["Feed-forward (SwiGLU / MoE)"] += count
        elif "norm" in name:
            groups["Normalization"] += count
        else:
            groups["Other"] += count
    print("\n" + "=" * 62)
    print("                  HYPERARC-V1 AUTOPILOT")
    print("=" * 62)
    print(f"Total parameters:          {total:>15,} ({human_count(total)})")
    print(f"Trainable parameters:      {trainable:>15,} ({human_count(trainable)})")
    print("PARAMETERS BY COMPONENT")
    for label, count in groups.items():
        print(f"{label:<38} {count:>12,} ({(100 * count / max(1, total)):5.1f}%)")
    print("MODEL CONFIGURATION")
    print(f"Tokenizer:        {tokenizer.kind} | vocabulary={cfg_to_report.vocab_size:,}")
    print(f"Layers / hidden:  {cfg_to_report.n_layers} / {cfg_to_report.d_model}")
    print(f"Attention heads:  {cfg_to_report.n_heads} (KV heads: {cfg_to_report.n_kv_heads})")
    print(f"Context length:   {cfg_to_report.block_size} tokens")
    print(f"MoE:              {'enabled' if cfg_to_report.use_moe else 'disabled'}")
    print(f"Weights storage:   FP32 {total * 4 / 1024**2:.2f} MiB | FP16/BF16 {total * 2 / 1024**2:.2f} MiB")
    print("Note: these figures exclude gradients, optimizer states, activations, and temporary buffers.")
    print("=" * 62)


show_parameter_report(model, cfg)


def estimate_transformer_parameters(vocab_size, d_model, n_heads, n_kv_heads, n_layers):
    head_dim = d_model // n_heads
    hidden = ((int(8 * d_model / 3) + 31) // 32) * 32
    embedding = vocab_size * d_model  # embedding and LM head are tied
    per_layer = (2 * d_model * d_model) + (2 * d_model * n_kv_heads * head_dim) + (3 * d_model * hidden) + (2 * d_model)
    final_norm = d_model
    return int(embedding + n_layers * per_layer + final_norm)


# Report the same data-aware plan used before model allocation. This is not a
# GPU-only after-the-fact suggestion: it records both data and hardware limits.
print("\n================ MODEL-SIZE RECOMMENDATION ================")
print(f"Data-supported profile: {model_size_recommendation['data_profile']['name']} | estimated params={model_size_recommendation['data_profile']['estimated_parameters']:,}")
print(f"Resource cap: {model_size_recommendation['gpu_limit']} | profile allowed by GPU index={model_size_recommendation['gpu_max_profile_index']}")
print(f"Effective usable tokens: {model_size_recommendation['effective_data_tokens_for_sizing']:,}")
print(f"Data diversity: {model_size_recommendation['answer_prompt_diversity_heuristic_0_to_1']:.3f} | data-quality heuristic={model_size_recommendation['dataset_quality_heuristic_0_to_100']:.1f}/100")
print(f"Applied: {model_size_recommendation['applied_profile']['name']} | params≈{model_size_recommendation['applied_profile']['estimated_parameters']:,}")
print(f"Current architecture: d_model={cfg.d_model}, heads={cfg.n_heads}/{cfg.n_kv_heads} KV, layers={cfg.n_layers}, context={cfg.block_size}")
print("Note: these data and quality estimates are heuristics. Inspect the dataset report; token count alone cannot measure factual accuracy or semantic breadth.")
if cfg.activation_checkpointing:
    print("Activation checkpointing: enabled (lower activation memory, additional compute).")
else:
    print("Activation checkpointing: disabled by the automatic resource policy.")
print("============================================================\n")

# ----------------------------- Automated tests -------------------------------
print("\nRunning pre-training tests...")
test_results = []


def run_test(name, fn):
    try:
        fn()
        test_results.append((name, True, "PASS"))
    except Exception as exc:
        test_results.append((name, False, f"{type(exc).__name__}: {exc}"))


def test_tokenizer_roundtrip():
    sample = "Hello! 123\nUser: HyperArc-v1"
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)
    assert decoded == sample, f"Round-trip mismatch: {decoded!r}"


def test_autopilot_step_budget_uses_examples():
    planned = estimate_autopilot_step_budget(
        token_count=7_000_000, effective_batch=16, block_size=384,
        target_data_passes=4.0, min_steps=20, max_steps=0, example_count=41_688,
    )
    assert planned["steps_per_pass"] == math.ceil(41_688 / 16)
    assert planned["selected_steps"] == math.ceil(41_688 / 16) * 4
    assert planned["step_basis"] == "train_examples_per_effective_batch"
    assert abs(planned["estimated_example_equivalent_passes"] - 4.0) <= (16 * 4 / 41_688)


def test_token_weighted_accumulation_arithmetic():
    a = torch.tensor(2.0)
    b = torch.tensor(6.0)
    combined = _token_weighted_loss_component(a, 1, 4) + _token_weighted_loss_component(b, 3, 4)
    assert abs(float(combined.item()) - 5.0) < 1e-6
    ddp_component = _token_weighted_loss_component(a, 1, 4, distributed_world_size=2)
    assert abs(float(ddp_component.item()) - 1.0) < 1e-6
    try:
        _token_weighted_loss_component(a, 1, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero total valid tokens should fail closed")


def test_preference_promotion_is_opt_in():
    assert PROMOTE_PREFERENCE_CANDIDATE_IF_HELDOUT_IMPROVES is False
    assert PREFERENCE_PROMOTION_MAX_VALIDATION_CE_REGRESSION >= 0.0


def test_forward_shape():
    ids = torch.tensor([tokenizer.encode("User: Hi!\nAssistant:")], dtype=torch.long, device=DEVICE)
    logits, _ = model(ids)
    assert logits.shape == (1, ids.shape[1], cfg.vocab_size), tuple(logits.shape)


def test_instruction_prompt_masking_and_next_token_shift():
    prompt = "Mask audit prompt for HyperArc-v1"
    answer = "Target answer token alignment check."
    examples, _ = encode_pairs([(prompt, answer)], tokenizer, BLOCK_SIZE)
    ids, labels = examples[0]
    prefix_ids = tokenizer.encode(SYSTEM_PREFIX + prompt + ASSISTANT_PREFIX)
    answer_ids = tokenizer.encode(answer + END_MARKER)
    assert ids[:len(prefix_ids)] == prefix_ids, "Instruction prefix was altered for a short, unclipped example"
    assert labels[:len(prefix_ids)] == [-100] * len(prefix_ids), "Prompt tokens must not contribute to SFT loss"
    assert labels[len(prefix_ids):] == answer_ids, "Answer/end-marker tokens must be supervised"
    x, y = collate(examples, tokenizer)
    # Teacher forcing: input position t predicts token ids[t+1], with prompt targets masked.
    for pos, target in enumerate(y[0].tolist()):
        if target != -100:
            assert target == ids[pos + 1], f"Target at position {pos} is not the next token"
    assert all(v == -100 for v in y[0, :max(0, len(prefix_ids) - 1)].tolist()), "A prompt token leaked into shifted target labels"
    assert int((y != -100).sum().item()) == len(answer_ids), "Supervised token count changed during collate"
    assert int((y != -100).sum().item()) > 0, "No answer tokens remain after shifting"


def test_finite_loss():
    batch = random.sample(train_examples, min(2, len(train_examples)))
    x, y = collate(batch, tokenizer)
    x, y = x.to(DEVICE), y.to(DEVICE)
    with autocast_context():
        logits, loss = model(x, y)
    assert loss is not None and torch.isfinite(loss).item(), "Loss is not finite"
    valid = y != -100
    assert bool(valid.any().item()), "Training batch has no supervised targets"
    reference_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
    assert torch.allclose(loss.float(), reference_loss.float(), atol=1e-5, rtol=1e-5), "Forward loss differs from independently recomputed masked next-token CE"


def test_parameter_gradients():
    batch = random.sample(train_examples, min(2, len(train_examples)))
    x, y = collate(batch, tokenizer)
    x, y = x.to(DEVICE), y.to(DEVICE)
    model.zero_grad(set_to_none=True)
    with autocast_context():
        _, loss = model(x, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(torch.isfinite(g).all().item() for g in grads), "No finite gradients"
    model.zero_grad(set_to_none=True)


def test_generation_shape():
    ids = torch.tensor([tokenizer.encode("User: Hi!\nAssistant:")], dtype=torch.long, device=DEVICE)
    output = model.generate(ids, max_new_tokens=3, top_k=5, top_p=1.0, eos_token_id=None, pad_token_id=tokenizer.pad_id)
    assert output.shape[1] == ids.shape[1] + 3


def test_packed_causal_lm_data():
    packed, report = pack_causal_lm_texts(["Tiny local corpus example.", "Another sentence."], tokenizer, BLOCK_SIZE, max_tokens=10000)
    assert packed and report["tokens"] >= 2
    x, y = collate(packed[:1], tokenizer)
    assert x.shape == y.shape and x.shape[1] <= BLOCK_SIZE


def test_kv_cache_equivalence():
    was_training = model.training
    model.eval()
    try:
        ids = torch.randint(low=2, high=max(3, cfg.vocab_size), size=(1, min(12, cfg.block_size)), device=DEVICE)
        with torch.no_grad():
            full_logits, _ = model(ids)
            prefix_logits, _, cache = model(ids[:, :-1], use_cache=True)
            cached_logits, _, _ = model(ids[:, -1:], past_key_values=cache, use_cache=True)
        assert torch.allclose(full_logits[:, -1].float(), cached_logits[:, -1].float(), atol=2e-4, rtol=2e-4), "Cached last-token logits differ from full recomputation."
    finally:
        model.train(was_training)


def test_cached_generation_equivalence():
    was_training = model.training
    model.eval()
    try:
        length = max(2, min(cfg.block_size, cfg.block_size - 2))
        ids = torch.randint(low=2, high=max(3, cfg.vocab_size), size=(1, length), device=DEVICE)
        with torch.no_grad():
            cached = model.generate(ids.clone(), max_new_tokens=5, temperature=0.0, top_k=1, top_p=1.0, repetition_penalty=1.0, eos_token_id=None, pad_token_id=None, use_cache=True)
            uncached = model.generate(ids.clone(), max_new_tokens=5, temperature=0.0, top_k=1, top_p=1.0, repetition_penalty=1.0, eos_token_id=None, pad_token_id=None, use_cache=False)
        assert torch.equal(cached, uncached), "KV-cache generation differs from full recomputation in deterministic mode."
    finally:
        model.train(was_training)


def test_kv_cache_adds_no_parameters():
    original_shapes = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    ids = torch.tensor([tokenizer.encode("User: cache test")], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        _ = model(ids, use_cache=True)
    after_shapes = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    assert original_shapes == after_shapes, "KV caching unexpectedly changed model parameter/state shapes"


def test_corrupt_checkpoint_backup_recovery():
    with tempfile.TemporaryDirectory(prefix="hyperarc_v1_ckpt_test_") as tmp:
        path = os.path.join(tmp, "checkpoint.pt")
        atomic_save_checkpoint({"model_state_dict": {"x": torch.tensor([1])}, "version": 1}, path)
        atomic_save_checkpoint({"model_state_dict": {"x": torch.tensor([2])}, "version": 2}, path)
        with open(path, "wb") as handle:
            handle.write(b"deliberately-corrupted")
        recovered = safe_torch_load_checkpoint(path)
        assert int(recovered["model_state_dict"]["x"].item()) == 1, "Backup was not selected after corrupting the primary checkpoint."


def test_uninterrupted_vs_resumed_step():
    # Tiny deterministic CPU-only training simulation. It checks optimizer/model
    # state restoration, not full distributed bitwise reproducibility.
    previous_rng = torch.get_rng_state()
    try:
        torch.manual_seed(8701)
        tiny_cfg = Config(vocab_size=32, block_size=16, d_model=32, n_heads=4, n_kv_heads=2, n_layers=1, dropout=0.0, activation_checkpointing=False)
        tiny_cfg.validate()
        base = HyperArcV1(tiny_cfg).cpu()
        initial_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
        x = torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.long)
        y = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.long)
        opt_a = torch.optim.AdamW(base.parameters(), lr=1e-3, weight_decay=0.01)
        def one_step(net, opt):
            net.train(); opt.zero_grad(set_to_none=True)
            _, loss = net(x, y); loss.backward(); opt.step()
        one_step(base, opt_a)
        checkpoint = {
            "model_state_dict": {k: v.detach().clone() for k, v in base.state_dict().items()},
            "optimizer_state_dict": opt_a.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
        }
        with tempfile.TemporaryDirectory(prefix="hyperarc_v1_resume_test_") as tmp:
            cp_path = os.path.join(tmp, "resume.pt")
            atomic_save_checkpoint(checkpoint, cp_path)
            one_step(base, opt_a)
            expected = {k: v.detach().clone() for k, v in base.state_dict().items()}
            resumed = HyperArcV1(tiny_cfg).cpu()
            resumed.load_state_dict(initial_state)
            opt_b = torch.optim.AdamW(resumed.parameters(), lr=1e-3, weight_decay=0.01)
            loaded = safe_torch_load_checkpoint(cp_path)
            resumed.load_state_dict(loaded["model_state_dict"])
            opt_b.load_state_dict(loaded["optimizer_state_dict"])
            torch.set_rng_state(loaded["torch_rng_state"])
            one_step(resumed, opt_b)
            for key, value in expected.items():
                assert torch.allclose(value, resumed.state_dict()[key], atol=1e-7, rtol=1e-7), f"Resume mismatch at {key}"
    finally:
        torch.set_rng_state(previous_rng)


run_test("Tokenizer round-trip", test_tokenizer_roundtrip)
run_test("Autopilot step budget uses actual example count", test_autopilot_step_budget_uses_examples)
run_test("Token-weighted gradient accumulation arithmetic", test_token_weighted_accumulation_arithmetic)
run_test("Preference candidate promotion is opt-in", test_preference_promotion_is_opt_in)
run_test("Forward-pass output shape", test_forward_shape)
run_test("Instruction prompt masking and next-token shift", test_instruction_prompt_masking_and_next_token_shift)
run_test("Finite masked next-token loss", test_finite_loss)
run_test("Backpropagation gradients", test_parameter_gradients)
run_test("Autoregressive generation", test_generation_shape)
run_test("Packed causal-LM data construction", test_packed_causal_lm_data)
run_test("KV-cache/full-forward equivalence", test_kv_cache_equivalence)
run_test("Cached/full generation equivalence across context rollover", test_cached_generation_equivalence)
run_test("KV cache adds no model parameters/state", test_kv_cache_adds_no_parameters)
run_test("Corrupt-checkpoint backup recovery", test_corrupt_checkpoint_backup_recovery)
run_test("Uninterrupted vs resumed optimizer step", test_uninterrupted_vs_resumed_step)

def test_distributed_gradient_sync():
    if not DISTRIBUTED:
        return  # Single-process run cannot verify cross-rank gradient synchronization.
    training_model.train()
    example = train_examples[RANK % len(train_examples)]
    x, y = collate([example], tokenizer)
    x, y = x.to(DEVICE), y.to(DEVICE)
    model.zero_grad(set_to_none=True)
    training_model.zero_grad(set_to_none=True)
    with autocast_context():
        _, loss = training_model(x, y)
    loss.backward()
    grad = model.token_emb.weight.grad
    assert grad is not None and torch.isfinite(grad).all().item(), "DDP token embedding gradient is missing/non-finite"
    # DDP should synchronize the gradient values, not merely their norms.
    probe = grad.detach().float().flatten()[: min(16, grad.numel())].clone()
    gathered = [torch.zeros_like(probe) for _ in range(WORLD_SIZE)]
    torch.distributed.all_gather(gathered, probe)
    for other in gathered[1:]:
        assert torch.allclose(gathered[0], other, atol=1e-5, rtol=1e-5), "Token-embedding gradients differ across DDP ranks"
    check_value = torch.tensor(float(RANK + 1), device=DEVICE)
    torch.distributed.all_reduce(check_value, op=torch.distributed.ReduceOp.SUM)
    expected_sum = WORLD_SIZE * (WORLD_SIZE + 1) / 2
    assert abs(float(check_value.item()) - expected_sum) < 1e-5, "DDP loss/metric all-reduce primitive failed"
    # Exercise shared checkpoint path; only rank zero should write the artifact.
    object_list = [None]
    if IS_MAIN_PROCESS:
        test_dir = tempfile.mkdtemp(prefix="hyperarc_ddp_checkpoint_owner_")
        object_list[0] = os.path.join(test_dir, "rank0_only.pt")
    torch.distributed.broadcast_object_list(object_list, src=0)
    shared_path = object_list[0]
    atomic_save_checkpoint({"model_state_dict": {"probe": torch.ones(1)}}, shared_path)
    torch.distributed.barrier()
    if IS_MAIN_PROCESS:
        assert os.path.isfile(shared_path), "Rank 0 did not write the shared checkpoint"
        loaded_probe = safe_torch_load_checkpoint(shared_path)
        assert "model_state_dict" in loaded_probe
        shutil.rmtree(os.path.dirname(shared_path), ignore_errors=True)
    torch.distributed.barrier()
    model.zero_grad(set_to_none=True)
    training_model.zero_grad(set_to_none=True)

if DISTRIBUTED:
    run_test("DDP gradient synchronization across ranks", test_distributed_gradient_sync)
for name, ok, msg in test_results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
if not all(ok for _, ok, _ in test_results):
    raise RuntimeError("A pre-training test failed. Review the test output above before training.")

