# ----------------------------- Post-training tests ---------------------------
print("Running post-training tests...")
post_tests = []


def post_test(name, fn):
    try:
        fn()
        post_tests.append((name, True, "PASS"))
    except Exception as exc:
        post_tests.append((name, False, f"{type(exc).__name__}: {exc}"))


def test_checkpoint_loads():
    try:
        obj = torch.load(SAVE_PATH, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(SAVE_PATH, map_location="cpu")
    assert "model_state_dict" in obj and "config" in obj and "tokenizer_state" in obj
    assert obj.get("dataset_fingerprint") == DATASET_FINGERPRINT


def test_finite_weights():
    assert all(torch.isfinite(p).all().item() for p in model.parameters()), "Non-finite model parameter detected"


def test_reply_type():
    reply = get_reply("Hi!", max_new_tokens=8)
    assert isinstance(reply, str)


def test_report_exists():
    assert os.path.isfile(REPORT_PATH) and os.path.getsize(REPORT_PATH) > 0
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        obj = json.load(f)
    assert "final_validation_cross_entropy_per_token" in obj
    assert "inference_benchmark" in obj
    assert "release_gate" in obj and "training_diagnostics" in obj

def test_release_gate_has_explicit_human_review():
    assert release_gate.get("human_review_required") is True
    assert isinstance(release_gate.get("automatic_checks"), dict)
    if REQUIRE_RELEASE_GATE_FOR_EXPORT:
        assert release_gate.get("production_approved") == bool(release_gate.get("automatic_checks_passed") and HUMAN_APPROVE_PRODUCTION_RELEASE)
        if not release_gate.get("production_approved"):
            assert release_gate.get("export_blocked") is True


def test_export_runtime_smoke():
    active_export = export_paths or research_export_paths or production_export_paths
    if not active_export:
        assert release_gate.get("export_blocked") is True, "No export exists although release gate did not block it"
        return  # Correct fail-closed behavior when research exports are explicitly disabled.
    export_root = Path(active_export["directory"]).resolve()
    active_zip = active_export["zip"]
    serve_path = export_root / "serve.py"
    manifest_path = export_root / "manifest.json"
    assert serve_path.is_file(), "Standalone serving CLI was not exported"
    manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    for filename, expected_hash in manifest_obj.get("files_sha256", {}).items():
        artifact_path = export_root / filename
        assert artifact_path.is_file(), f"Export artifact missing: {filename}"
        digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        assert digest == expected_hash, f"Export checksum mismatch: {filename}"
    assert os.path.isfile(active_zip) and zipfile.is_zipfile(active_zip), "Export bundle is not a valid ZIP archive"
    assert (export_root / "Dockerfile").is_file() and (export_root / "requirements-lock.txt").is_file(), "Deployment automation files missing"
    assert (export_root / "hyperarc_v1_tooling.py").is_file(), "Structured-output tooling module missing"
    tooling_result = subprocess.run([sys.executable, "-c", "from hyperarc_v1_tooling import parse_structured_output, SafeToolRegistry; assert parse_structured_output('{\"ok\":true}', {'type':'object','required':['ok']})['valid']; r=SafeToolRegistry(); r.register('sum_values', lambda a,b:a+b, {'type':'object','required':['a','b'],'properties':{'a':{'type':'integer'},'b':{'type':'integer'}},'additionalProperties':False}); assert r.invoke('sum_values',{'a':2,'b':4})['result']==6"], cwd=str(export_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30, check=False)
    assert tooling_result.returncode == 0, f"Exported tooling smoke failed: {tooling_result.stdout[-1000:]}"
    assert (export_root / ".github" / "workflows" / "ci.yml").is_file(), "CI workflow file missing"
    validator_result = subprocess.run([sys.executable, str(export_root / "validate_export.py")], cwd=str(export_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90, check=False)
    assert validator_result.returncode == 0, f"Export validator failed: {validator_result.stdout[-2000:]}"
    result = subprocess.run(
        [sys.executable, str(serve_path), "--prompt", "Hi", "--max-new-tokens", "2"],
        cwd=str(export_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, f"Exported runtime failed: {result.stdout[-2000:]}"
    batch_code = (
        "from hyperarc_v1_runtime import HyperArcV1Engine; "
        "e=HyperArcV1Engine('.'); out=e.generate_batch(['Hi','Yo'],max_new_tokens=1,temperature=0.0); "
        "assert isinstance(out,list) and len(out)==2; "
        "chunks=list(e.generate_stream('Hi',max_new_tokens=2,temperature=0.0)); "
        "assert chunks and chunks[-1].get('done') is True; "
        "from hyperarc_v1_runtime import create_app\n"
        "try:\n"
        "    app=create_app('.', require_auth=False)\n"
        "    paths={r.path for r in app.routes}\n"
        "    assert {'/health','/readyz','/metrics','/generate','/generate_json','/generate_batch','/generate_stream','/jobs','/jobs/{job_id}'} <= paths\n"
        "    assert hasattr(app.state, 'inference_scheduler') and hasattr(app.state, 'inference_engine')\n"
        "except RuntimeError as ex:\n"
        "    assert ('requires fastapi' in str(ex)) or ('API authentication is required' in str(ex))\n"
    )
    batch_result = subprocess.run(
        [sys.executable, "-c", batch_code], cwd=str(export_root),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60, check=False,
    )
    assert batch_result.returncode == 0, f"Exported batch inference failed: {batch_result.stdout[-2000:]}"


def test_structured_output_schema_and_fenced_json():
    schema = {"type": "object", "required": ["answer", "count"], "properties": {
        "answer": {"type": "string", "minLength": 1}, "count": {"type": "integer", "minimum": 0}}, "additionalProperties": False}
    good = parse_structured_output('```json\n{"answer":"ok","count":2}\n```', schema)
    bad = parse_structured_output('{"answer":"","count":-1,"extra":true}', schema)
    assert good["valid"] and good["value"]["count"] == 2
    assert not bad["valid"] and len(bad["errors"]) >= 2


def test_tool_registry_allowlist_and_argument_validation():
    tools_obj = SafeToolRegistry()
    tools_obj.register("add_numbers", lambda a, b: a + b,
                       {"type": "object", "required": ["a", "b"], "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "additionalProperties": False})
    assert tools_obj.invoke("add_numbers", {"a": 2, "b": 3})["result"] == 5
    assert tools_obj.invoke("add_numbers", {"a": 2})["error"] == "invalid_arguments"
    assert tools_obj.invoke("arbitrary_unregistered_tool", {})["error"] == "tool_not_allowed"
    assert tools_obj.invoke_model_call('{"tool":"add_numbers","arguments":{"a":4,"b":5}}')["result"] == 9
    assert tools_obj.invoke_model_call('{"tool":"os.system","arguments":{"cmd":"no"}}')["error"] == "tool_not_allowed"


def test_lora_linear_equivalence_and_merge():
    torch.manual_seed(123)
    base = nn.Linear(8, 6, bias=False)
    wrapper = LoRALinear(copy.deepcopy(base), rank=2, alpha=4.0, dropout=0.0)
    probe = torch.randn(3, 8)
    assert torch.allclose(base(probe), wrapper(probe), atol=1e-7, rtol=1e-7), "zero-init LoRA must initially preserve outputs"
    with torch.no_grad():
        wrapper.lora_B.normal_(0.0, 0.01)
    expected = wrapper(probe)
    merged = wrapper.merge_into_base()
    assert torch.allclose(expected, merged(probe), atol=1e-6, rtol=1e-6), "merged LoRA output differs from adapter output"


def test_lora_adapter_artifact_round_trip():
    tiny_cfg = Config(vocab_size=32, block_size=16, d_model=32, n_heads=4, n_kv_heads=2, n_layers=1, dropout=0.0, activation_checkpointing=False)
    tiny_cfg.validate()
    base = HyperArcV1(tiny_cfg).cpu().eval()
    base_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    adapted = copy.deepcopy(base)
    target_paths = inject_lora_adapters(adapted, target_suffixes=("q_proj", "v_proj"), rank=2, alpha=4.0, dropout=0.0)
    for module in adapted.modules():
        if isinstance(module, LoRALinear):
            with torch.no_grad():
                module.lora_B.normal_(0.0, 0.02)
    modules = {name: {"lora_A": module.lora_A.detach().cpu(), "lora_B": module.lora_B.detach().cpu()}
               for name, module in adapted.named_modules() if isinstance(module, LoRALinear)}
    payload = {"format": "hyperarc-v1-lora-adapter-v1", "base_state_sha256": state_dict_sha256(base_state),
               "target_suffixes": ["q_proj", "v_proj"], "rank": 2, "alpha": 4.0, "dropout": 0.0,
               "target_modules": target_paths, "modules": modules}
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with tempfile.TemporaryDirectory(prefix="hyperarc_v1_lora_roundtrip_") as tmp:
        adapter_path = os.path.join(tmp, "adapter.pt")
        torch.save(payload, adapter_path)
        restored = HyperArcV1(tiny_cfg).cpu().eval()
        restored.load_state_dict(base_state)
        applied = apply_lora_adapter(restored, adapter_path, merge=True)
        assert applied["merged"] and len(applied["target_modules"]) == len(target_paths)
        with torch.inference_mode():
            expected, _ = adapted(ids)
            actual, _ = restored(ids)
        assert torch.allclose(expected, actual, atol=2e-5, rtol=2e-5), "saved adapter merged output differs"


def test_model_registry_requires_approval_and_rolls_back():
    with tempfile.TemporaryDirectory(prefix="hyperarc_v1_registry_test_") as tmp:
        dummy_state = {"w": torch.tensor([1.0, 2.0])}
        digest = state_dict_sha256(dummy_state)
        root = Path(tmp)
        (root / "models").mkdir()
        artifact = root / "models" / "dummy.pt"
        torch.save({"model_state_dict": dummy_state}, artifact)
        file_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        index = {"format_version": 1, "models": [
                    {"artifact_id": "old", "artifact_path": "models/dummy.pt", "file_sha256": file_digest},
                    {"artifact_id": "new", "artifact_path": "models/dummy.pt", "file_sha256": file_digest}],
                 "aliases": {"production": "new"}, "alias_history": {"production": ["old"]}}
        _atomic_json_write(root / "registry.json", index)
        refused = False
        try:
            promote_model_registry_alias(tmp, "new", {"production_approved": False})
        except PermissionError:
            refused = True
        assert refused, "registry must refuse unapproved production promotion"
        result = rollback_model_registry_alias(tmp, "production")
        assert result["rolled_back_to"] == "old" and result["previous_artifact_id"] == "new"
        checked = json.loads((root / "registry.json").read_text(encoding="utf-8"))
        assert checked["aliases"]["production"] == "old"


post_test("Structured JSON output schema validation", test_structured_output_schema_and_fenced_json)
post_test("Safe tool registry allowlist/validation", test_tool_registry_allowlist_and_argument_validation)
post_test("LoRA zero-delta and merged-output equivalence", test_lora_linear_equivalence_and_merge)
post_test("LoRA adapter artifact load/merge round-trip", test_lora_adapter_artifact_round_trip)
post_test("Model registry approval gate and rollback", test_model_registry_requires_approval_and_rolls_back)
post_test("Final checkpoint readable", test_checkpoint_loads)
post_test("All model weights finite", test_finite_weights)
post_test("Chat generation returns text", test_reply_type)
post_test("Honest metrics report written", test_report_exists)
post_test("Release gate reports explicit human-review status", test_release_gate_has_explicit_human_review)
if IS_MAIN_PROCESS:
    post_test("Standalone export loads and generates", test_export_runtime_smoke)
    for name, ok, msg in post_tests:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
    all_tests = test_results + post_tests
    print(f"\nTests passed: {sum(ok for _, ok, _ in all_tests)}/{len(all_tests)}")
if DISTRIBUTED:
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()

