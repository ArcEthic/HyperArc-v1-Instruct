# ----------------------- Portable inference/export bundle --------------------
def write_deployment_bundle(quality_summary=None, validation_summary=None, export_dir_override=None, bundle_path_override=None, release_channel="research-candidate"):
    """Export architecture-compatible weights/runtime plus reproducible deployment assets."""
    import inspect
    export_dir = Path(export_dir_override or EXPORT_DIR)
    bundle_path = str(bundle_path_override or EXPORT_BUNDLE_PATH)
    export_dir.mkdir(parents=True, exist_ok=True)
    weights_path = export_dir / "model_weights.pt"
    tmp_weights = export_dir / "model_weights.pt.tmp"
    torch.save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, tmp_weights)
    os.replace(tmp_weights, weights_path)
    safetensors_path = export_dir / "model_weights.safetensors"
    safetensors_exported = False
    try:
        from safetensors.torch import save_file as _save_safetensors
        _save_safetensors({k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()}, str(safetensors_path))
        safetensors_exported = True
    except Exception as exc:
        # Remove stale optional files from a previous export so the runtime cannot load weights for another architecture.
        try:
            if safetensors_path.exists():
                safetensors_path.unlink()
        except OSError:
            pass
        print(f"Optional safetensors export unavailable; retained trusted tensor-only .pt weights ({type(exc).__name__}).")
    config_obj = asdict(cfg)
    config_obj["activation_checkpointing"] = False
    (export_dir / "config.json").write_text(json.dumps(config_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tokenizer_obj = tokenizer.state_dict()
    (export_dir / "tokenizer_state.json").write_text(json.dumps(tokenizer_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    runtime_header = '''# Auto-generated HyperArc-v1 inference runtime. Architecture source matches the trainer.
import os, sys, json, re, math, contextlib, time, threading, queue, secrets, asyncio, uuid, inspect, functools
from collections import Counter, defaultdict, deque
from pathlib import Path
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from hyperarc_v1_tooling import parse_structured_output
except Exception:
    parse_structured_output = None

BLOCK_SIZE = 384
D_MODEL = 128
N_HEADS = 4
N_KV_HEADS = 2
N_LAYERS = 4
DROPOUT = 0.0
AUTO_ACTIVATION_CHECKPOINTING = False
if not torch.cuda.is_available():
    raise RuntimeError("This exported HyperArc-v1 runtime is GPU-only and requires a CUDA-compatible PyTorch GPU backend; CPU inference is disabled.")
DEVICE = "cuda"
GPU_VRAM_GIB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
USE_KV_CACHE = True
SYSTEM_PREFIX = "User: "
ASSISTANT_PREFIX = "\\nAssistant: "
END_MARKER = "\\n<END>\\n"
END_TOKEN = "<END>"
TOKENIZERS_AVAILABLE = False
API_MAX_PROMPT_CHARS = 12000
API_MAX_BATCH_PROMPTS = 32
API_MAX_BATCH_TOTAL_CHARS = 60000
API_QUEUE_MAXSIZE = 128
API_MAX_BATCH_SIZE = 8
API_BATCH_WAIT_MS = 8
API_QUEUE_TIMEOUT_SECONDS = 10.0
API_GENERATION_TIMEOUT_SECONDS = 60.0
API_REQUESTS_PER_MINUTE = 60
API_MAX_CONCURRENT_STREAMS = 1
ENABLE_API_DOCS = False
API_JOB_RETENTION_SECONDS = 600.0
HFTokenizer = BPE = ByteLevel = ByteLevelDecoder = BpeTrainer = None
try:
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.trainers import BpeTrainer
    TOKENIZERS_AVAILABLE = True
except Exception:
    pass

def autocast_context():
    if DEVICE == "cuda":
        dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)
    return contextlib.nullcontext()

def serialized_inference(fn):
    """Serialize all access to one model instance; generator locks live until close."""
    try:
        is_generator = inspect.isgeneratorfunction(inspect.unwrap(fn))
    except Exception:
        is_generator = inspect.isgeneratorfunction(fn)
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        lock = self._inference_lock
        if is_generator:
            def iterator():
                with lock, torch.inference_mode():
                    yield from fn(self, *args, **kwargs)
            return iterator()
        with lock, torch.inference_mode():
            return fn(self, *args, **kwargs)
    return wrapped

'''

    def _safe_getsource(obj):
        try:
            return inspect.getsource(obj)
        except OSError:
            # Fallback for Google Colab / IPython notebook cells where __main__ has no .py file
            ip = get_ipython()
            cell_code = "\n".join(ip.user_ns.get("In", []))
            tree = ast.parse(cell_code)
            lines = cell_code.splitlines()
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == obj.__name__:
                    start = node.decorator_list[0].lineno - 1 if node.decorator_list else node.lineno - 1
                    return "\n".join(lines[start:node.end_lineno])
            raise

    source_objects = [
        Config, RMSNorm, apply_rope, GroupedQueryAttention, SwiGLU, SparseMoE,
        TransformerBlock, HyperArcV1, CharTokenizer, BPETokenizer, tokenizer_from_state,
    ]
    runtime_source = runtime_header + "\n\n".join(_safe_getsource(obj) for obj in source_objects)
    runtime_source += r'''

class HyperArcV1Engine:
    def __init__(self, bundle_dir=None, device=None):
        self._inference_lock = threading.RLock()  # Shared by queued, batch, and streaming calls.
        self.bundle_dir = Path(bundle_dir or Path(__file__).resolve().parent)
        for name in ("config.json", "tokenizer_state.json"):
            if not (self.bundle_dir / name).is_file():
                raise FileNotFoundError(f"Required export file missing: {self.bundle_dir / name}")
        safe_weights = self.bundle_dir / "model_weights.safetensors"
        pt_weights = self.bundle_dir / "model_weights.pt"
        if not safe_weights.is_file() and not pt_weights.is_file():
            raise FileNotFoundError("Required model weights missing (model_weights.safetensors or model_weights.pt).")
        cfg_obj = json.loads((self.bundle_dir / "config.json").read_text(encoding="utf-8"))
        cfg_obj["activation_checkpointing"] = False
        self.cfg = Config(**cfg_obj)
        tok_state = json.loads((self.bundle_dir / "tokenizer_state.json").read_text(encoding="utf-8"))
        self.tokenizer = tokenizer_from_state(tok_state)
        self.device = device or "cuda"
        if str(self.device).split(":", 1)[0].lower() != "cuda":
            raise ValueError("HyperArcV1Engine is GPU-only; choose a CUDA-compatible device such as 'cuda' or 'cuda:0'. CPU inference is disabled.")
        if not torch.cuda.is_available():
            raise RuntimeError("HyperArcV1Engine requires a CUDA-compatible PyTorch GPU backend; no CPU fallback is available.")
        if safe_weights.is_file():
            try:
                from safetensors.torch import load_file
                state = load_file(str(safe_weights), device="cpu")
            except Exception as exc:
                if not pt_weights.is_file():
                    raise RuntimeError("Bundle has safetensors weights but they could not be loaded and no .pt fallback exists.") from exc
                print(f"WARNING: safetensors load failed; falling back to trusted tensor-only .pt weights ({type(exc).__name__}).")
                try:
                    state = torch.load(pt_weights, map_location="cpu", weights_only=True)
                except TypeError:
                    state = torch.load(pt_weights, map_location="cpu")
        else:
            try:
                state = torch.load(pt_weights, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(pt_weights, map_location="cpu")
        if not isinstance(state, dict) or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
            raise ValueError("Exported weights are not a tensor-only state dict. Use a trusted HyperArc-v1 export.")
        self.model = HyperArcV1(self.cfg)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.quantization_mode = "standard"

    def _prepare_ids(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if len(prompt) > API_MAX_PROMPT_CHARS:
            raise ValueError(f"prompt exceeds {API_MAX_PROMPT_CHARS} characters")
        prefix = SYSTEM_PREFIX + prompt.strip() + ASSISTANT_PREFIX
        ids = self.tokenizer.encode(prefix)[-(self.cfg.block_size - 1):]
        if not ids:
            ids = self.tokenizer.encode(ASSISTANT_PREFIX)[-(self.cfg.block_size - 1):]
        return ids

    @staticmethod
    def _clean_output(text):
        if END_MARKER in text: text = text.split(END_MARKER, 1)[0]
        if END_TOKEN in text: text = text.split(END_TOKEN, 1)[0]
        if "\nUser:" in text: text = text.split("\nUser:", 1)[0]
        return text.strip()

    @serialized_inference
    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=128, temperature=0.4, top_k=20, top_p=0.9, generation_timeout_seconds=API_GENERATION_TIMEOUT_SECONDS):
        ids = self._prepare_ids(prompt)
        max_new_tokens = max(1, min(int(max_new_tokens), 512))
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        with autocast_context():
            output = self.model.generate(
                input_ids, max_new_tokens=max_new_tokens, temperature=temperature,
                top_k=top_k, top_p=top_p, repetition_penalty=1.05,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_id,
                use_cache=True, generation_timeout_seconds=generation_timeout_seconds,
            )
        return self._clean_output(self.tokenizer.decode(output[0, len(ids):].tolist()))

    @serialized_inference
    @torch.inference_mode()
    def generate_batch(self, prompts, **kwargs):
        """Bounded micro-batching, grouping prompts of equal token length to avoid padding/mask changes."""
        if not isinstance(prompts, list) or len(prompts) > API_MAX_BATCH_PROMPTS:
            raise ValueError(f"prompts must be a list containing at most {API_MAX_BATCH_PROMPTS} strings")
        if not all(isinstance(p, str) and p.strip() for p in prompts):
            raise ValueError("every prompt must be a non-empty string")
        if sum(len(p) for p in prompts) > API_MAX_BATCH_TOTAL_CHARS:
            raise ValueError("batch exceeds total prompt character budget")
        generation_kwargs = dict(kwargs)
        generation_kwargs.setdefault("generation_timeout_seconds", API_GENERATION_TIMEOUT_SECONDS)
        prepared = [(i, self._prepare_ids(prompt)) for i, prompt in enumerate(prompts)]
        groups = defaultdict(list)
        for original_index, ids in prepared:
            groups[len(ids)].append((original_index, ids))
        results = [None] * len(prompts)
        for group in groups.values():
            for offset in range(0, len(group), API_MAX_BATCH_SIZE):
                subset = group[offset:offset + API_MAX_BATCH_SIZE]
                ids_batch = [item[1] for item in subset]
                input_ids = torch.tensor(ids_batch, dtype=torch.long, device=self.device)
                with autocast_context():
                    output = self.model.generate(
                        input_ids, max_new_tokens=max(1, min(int(generation_kwargs.get("max_new_tokens", 128)), 512)),
                        temperature=float(generation_kwargs.get("temperature", 0.4)),
                        top_k=int(generation_kwargs.get("top_k", 20)), top_p=float(generation_kwargs.get("top_p", 0.9)),
                        repetition_penalty=1.05, eos_token_id=self.tokenizer.eos_token_id,
                        pad_token_id=self.tokenizer.pad_id, use_cache=True,
                        generation_timeout_seconds=generation_kwargs.get("generation_timeout_seconds"),
                    )
                for row, (original_index, prompt_ids) in enumerate(subset):
                    results[original_index] = self._clean_output(self.tokenizer.decode(output[row, len(prompt_ids):].tolist()))
        return results

    @serialized_inference
    @torch.inference_mode()
    def generate_stream(self, prompt, max_new_tokens=128, temperature=0.4, top_k=20, top_p=0.9, generation_timeout_seconds=API_GENERATION_TIMEOUT_SECONDS):
        """Yield cumulative decoded text snapshots using the model KV cache."""
        ids = self._prepare_ids(prompt)
        max_new_tokens = max(1, min(int(max_new_tokens), 512))
        temperature = float(temperature)
        started = time.monotonic()
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        with autocast_context(): logits, _, cache = self.model(input_ids, use_cache=True)
        logits = logits[:, -1, :].float()
        generated_ids = []
        for _ in range(max_new_tokens):
            if generation_timeout_seconds and time.monotonic() - started >= float(generation_timeout_seconds):
                yield {"text": self._clean_output(self.tokenizer.decode(generated_ids)), "done": True, "reason": "timeout"}
                return
            scores = logits.clone()
            if self.tokenizer.pad_id is not None:
                scores[:, int(self.tokenizer.pad_id)] = -float("inf")
            if temperature <= 0:
                next_id = torch.argmax(scores, dim=-1, keepdim=True)
            else:
                scores = scores / max(1e-4, temperature)
                if top_k and 0 < int(top_k) < scores.size(-1):
                    values, _ = torch.topk(scores, int(top_k))
                    scores[scores < values[:, -1:]] = -float("inf")
                if 0 < float(top_p) < 1:
                    sorted_scores, order = torch.sort(scores, descending=True, dim=-1)
                    probs = F.softmax(sorted_scores, dim=-1)
                    cut = torch.cumsum(probs, dim=-1) > float(top_p)
                    cut[..., 1:] = cut[..., :-1].clone()
                    cut[..., 0] = False
                    remove = torch.zeros_like(cut).scatter(1, order, cut)
                    scores = scores.masked_fill(remove, -float("inf"))
                next_id = torch.multinomial(F.softmax(scores, dim=-1), 1)
            token_id = int(next_id.item())
            generated_ids.append(token_id)
            visible = self._clean_output(self.tokenizer.decode(generated_ids))
            is_end = self.tokenizer.eos_token_id is not None and token_id == int(self.tokenizer.eos_token_id)
            yield {"text": visible, "done": bool(is_end), "reason": "eos" if is_end else None}
            if is_end:
                return
            cache_len = int(cache[0][0].shape[-2]) if cache else 0
            if cache_len < self.cfg.block_size:
                with autocast_context(): logits, _, cache = self.model(next_id, past_key_values=cache, use_cache=True)
            else:
                rolling = torch.tensor([ids + generated_ids], dtype=torch.long, device=self.device)[:, -self.cfg.block_size:]
                with autocast_context(): logits, _, cache = self.model(rolling, use_cache=True)
            logits = logits[:, -1, :].float()
        yield {"text": self._clean_output(self.tokenizer.decode(generated_ids)), "done": True, "reason": "length"}

    def enable_dynamic_int8_cpu(self):
        if str(self.device).startswith("cuda"):
            raise RuntimeError("Dynamic INT8 mode is CPU-only; export the FP32/BF16 model and benchmark on CPU separately.")
        try:
            import copy
            quantizer = getattr(torch.ao.quantization, "quantize_dynamic")
            self.model = quantizer(copy.deepcopy(self.model).cpu(), {nn.Linear}, dtype=torch.qint8).eval()
            self.quantization_mode = "experimental-dynamic-int8-cpu"
            return {"enabled": True, "mode": self.quantization_mode, "warning": "Experimental; compare output quality and latency before deployment."}
        except Exception as exc:
            raise RuntimeError(f"CPU dynamic INT8 quantization failed: {type(exc).__name__}: {exc}") from exc

class _QueuedJob:
    def __init__(self, prompt, kwargs):
        self.job_id = uuid.uuid4().hex
        self.prompt, self.kwargs = prompt, dict(kwargs)
        self.event = threading.Event()
        self.result, self.error = None, None
        self.cancelled = False
        self.cancel_requested = False
        self.status = "queued"
        self.created_at = time.monotonic()
        self.started_at = None
        self.finished_at = None

class _MicroBatchScheduler:
    """One bounded request queue shared by sync, batch, and async-job API paths."""
    def __init__(self, engine):
        self.engine = engine
        self.jobs = queue.Queue(maxsize=API_QUEUE_MAXSIZE)
        self.pending = deque()
        self.registry = {}
        self.registry_lock = threading.RLock()
        self.closed = False
        self.worker = threading.Thread(target=self._run, name="hyperarc-v1-batcher", daemon=True)
        self.worker.start()

    def _prune_registry(self):
        now = time.monotonic()
        expired = []
        for job_id, job in self.registry.items():
            ended = job.finished_at or (job.created_at if job.status == "cancelled" else None)
            if ended is not None and now - ended > API_JOB_RETENTION_SECONDS:
                expired.append(job_id)
        for job_id in expired:
            self.registry.pop(job_id, None)
        # Hard cap registry size even if clients never poll completed jobs.
        if len(self.registry) > 2048:
            completed = sorted((j.finished_at or j.created_at, jid) for jid, j in self.registry.items() if j.status in {"done", "failed", "cancelled"})
            for _, jid in completed[: max(0, len(self.registry) - 1024)]:
                self.registry.pop(jid, None)

    def enqueue(self, prompt, kwargs):
        if self.closed:
            raise RuntimeError("inference scheduler is shutting down")
        job = _QueuedJob(prompt, kwargs)
        with self.registry_lock:
            self._prune_registry()
            self.registry[job.job_id] = job
        try:
            self.jobs.put(job, timeout=API_QUEUE_TIMEOUT_SECONDS)
        except queue.Full as exc:
            with self.registry_lock:
                job.status, job.error, job.finished_at = "failed", "inference queue is full", time.monotonic()
                job.event.set()
            raise RuntimeError("inference queue is full") from exc
        return job

    def get_job(self, job_id):
        with self.registry_lock:
            self._prune_registry()
            job = self.registry.get(str(job_id))
            if job is None:
                return None
            return {
                "job_id": job.job_id, "status": job.status,
                "created_monotonic_seconds_ago": round(max(0.0, time.monotonic() - job.created_at), 3),
                "result": job.result if job.status == "done" else None,
                "error": job.error if job.status == "failed" else None,
                "cancellation_requested": bool(job.cancel_requested),
            }

    def cancel_job(self, job_id):
        with self.registry_lock:
            job = self.registry.get(str(job_id))
            if job is None:
                return None
            if job.status == "queued":
                job.cancelled = True
                job.status = "cancelled"
                job.finished_at = time.monotonic()
                job.event.set()
                return {"job_id": job.job_id, "status": "cancelled"}
            if job.status == "running":
                # PyTorch kernels cannot safely be interrupted mid-kernel; discard the result on completion.
                job.cancel_requested = True
                return {"job_id": job.job_id, "status": "cancellation_requested"}
            return {"job_id": job.job_id, "status": job.status}

    def submit(self, prompt, kwargs):
        job = self.enqueue(prompt, kwargs)
        timeout = API_QUEUE_TIMEOUT_SECONDS + API_GENERATION_TIMEOUT_SECONDS + 5
        if not job.event.wait(timeout):
            self.cancel_job(job.job_id)
            raise TimeoutError("inference request timed out; cancellation was requested")
        if job.error is not None:
            raise RuntimeError(str(job.error))
        if job.status == "cancelled":
            raise TimeoutError("inference request was cancelled")
        return job.result

    def submit_many(self, prompts, kwargs):
        """Enqueue all prompts before waiting so compatible requests can actually microbatch."""
        jobs = []
        try:
            for prompt in prompts:
                jobs.append(self.enqueue(prompt, kwargs))
        except Exception:
            for job in jobs:
                self.cancel_job(job.job_id)
            raise
        deadline = time.monotonic() + API_QUEUE_TIMEOUT_SECONDS + API_GENERATION_TIMEOUT_SECONDS + 5
        for job in jobs:
            remaining = max(0.0, deadline - time.monotonic())
            if not job.event.wait(remaining):
                for remaining_job in jobs:
                    self.cancel_job(remaining_job.job_id)
                raise TimeoutError("batch inference timed out; cancellation was requested")
            if job.error is not None:
                raise RuntimeError(str(job.error))
            if job.status == "cancelled":
                raise TimeoutError("one or more batch inference jobs were cancelled")
        return [job.result for job in jobs]

    def snapshot(self):
        with self.registry_lock:
            self._prune_registry()
            states = Counter(job.status for job in self.registry.values())
            return {"queue_depth": self.jobs.qsize() + len(self.pending), "queue_capacity": API_QUEUE_MAXSIZE, "registered_jobs": len(self.registry), "job_states": dict(states), "worker_alive": self.worker.is_alive()}

    def close(self):
        if self.closed:
            return
        self.closed = True
        # Sentinel follows queued work so shutdown drains accepted requests gracefully.
        try:
            self.jobs.put(None, timeout=API_QUEUE_TIMEOUT_SECONDS + 5.0)
        except queue.Full:
            # The daemon worker remains a last-resort process-exit fallback if a request is stuck.
            pass

    def _run(self):
        while True:
            first = self.pending.popleft() if self.pending else self.jobs.get()
            if first is None:
                return
            compatible = [first]
            key = tuple(sorted((k, repr(v)) for k, v in first.kwargs.items()))
            cutoff = time.monotonic() + max(0, API_BATCH_WAIT_MS) / 1000.0
            while len(compatible) < API_MAX_BATCH_SIZE and time.monotonic() < cutoff:
                try:
                    candidate = self.jobs.get(timeout=max(0.001, cutoff - time.monotonic()))
                except queue.Empty:
                    break
                if candidate is None:
                    self.pending.append(candidate)
                    break
                if tuple(sorted((k, repr(v)) for k, v in candidate.kwargs.items())) == key:
                    compatible.append(candidate)
                else:
                    self.pending.append(candidate)
                    break
            active = []
            for job in compatible:
                if job.cancelled:
                    job.event.set()
                    continue
                job.status = "running"
                job.started_at = time.monotonic()
                active.append(job)
            if not active:
                continue
            try:
                outputs = self.engine.generate_batch([j.prompt for j in active], **active[0].kwargs)
                for job, output in zip(active, outputs):
                    if job.cancel_requested:
                        job.status, job.result = "cancelled", None
                    else:
                        job.status, job.result = "done", output
                    job.finished_at = time.monotonic()
                    job.event.set()
            except Exception as exc:
                for job in active:
                    job.error = f"{type(exc).__name__}: inference failed"
                    job.status = "failed"
                    job.finished_at = time.monotonic()
                    job.event.set()
            finally:
                for job in compatible:
                    if job.cancelled:
                        job.event.set()

def create_app(bundle_dir=None, use_int8=False, require_auth=True):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import JSONResponse, StreamingResponse
        from pydantic import BaseModel, Field
    except Exception as exc:
        raise RuntimeError("API server requires fastapi and uvicorn: pip install fastapi uvicorn") from exc
    auth_token = os.environ.get("HYPERARC_API_TOKEN", "").strip()
    auth_required = bool(require_auth or auth_token)
    if auth_required and not auth_token:
        raise RuntimeError("API authentication is required. Set HYPERARC_API_TOKEN, or explicitly call create_app(..., require_auth=False) only for trusted local development.")
    engine = HyperArcV1Engine(bundle_dir)
    quantization_status = {"enabled": False, "mode": "standard"}
    if use_int8:
        quantization_status = engine.enable_dynamic_int8_cpu()
    scheduler = _MicroBatchScheduler(engine)
    stream_semaphore = threading.BoundedSemaphore(API_MAX_CONCURRENT_STREAMS)
    request_times = defaultdict(deque)
    rate_lock = threading.Lock()
    metrics_lock = threading.Lock()
    serving_metrics = {"requests_total": 0, "http_errors_total": 0, "server_errors_total": 0, "auth_failures_total": 0, "rate_limited_total": 0, "active_requests": 0, "total_latency_seconds": 0.0}
    app = FastAPI(title="HyperArc-v1 API", version="2.1.0", docs_url=("/docs" if ENABLE_API_DOCS else None), redoc_url=None, openapi_url=("/openapi.json" if ENABLE_API_DOCS else None))
    class GenerateRequest(BaseModel):
        prompt: str = Field(min_length=1, max_length=API_MAX_PROMPT_CHARS)
        max_new_tokens: int = Field(default=128, ge=1, le=512)
        temperature: float = Field(default=0.4, ge=0.0, le=2.0)
        top_k: int = Field(default=20, ge=0, le=1000)
        top_p: float = Field(default=0.9, gt=0.0, le=1.0)

    def request_kwargs(request):
        temperature = float(request.temperature)
        top_p = float(request.top_p)
        if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
            raise HTTPException(status_code=400, detail="temperature must be finite and in [0, 2]")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise HTTPException(status_code=400, detail="top_p must be finite and in (0, 1]")
        if not 1 <= int(request.max_new_tokens) <= 512 or not 0 <= int(request.top_k) <= 1000:
            raise HTTPException(status_code=400, detail="generation parameters are outside configured bounds")
        return {"max_new_tokens": int(request.max_new_tokens), "temperature": temperature, "top_k": int(request.top_k), "top_p": top_p, "generation_timeout_seconds": API_GENERATION_TIMEOUT_SECONDS}

    @app.middleware("http")
    async def safety_middleware(request, call_next):
        path = request.url.path
        try:
            raw_content_length = request.headers.get("content-length")
            if request.method == "POST" and path not in {"/health"} and not raw_content_length:
                return JSONResponse(status_code=411, content={"detail": "content-length header is required for JSON requests"})
            body_size = int(raw_content_length or "0")
            if body_size < 0:
                body_size = API_MAX_BATCH_TOTAL_CHARS * 4 + 4097
        except ValueError:
            body_size = API_MAX_BATCH_TOTAL_CHARS * 4 + 4097
        if body_size > API_MAX_BATCH_TOTAL_CHARS * 4 + 4096:
            return JSONResponse(status_code=413, content={"detail": "request body exceeds configured size limit"})
        if auth_required and path != "/health":
            given = request.headers.get("authorization", "")
            expected = "Bearer " + auth_token
            if not secrets.compare_digest(given, expected):
                with metrics_lock:
                    serving_metrics["auth_failures_total"] += 1
                return JSONResponse(status_code=401, content={"detail": "missing or invalid bearer token"})
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with rate_lock:
            stamps = request_times[client_ip]
            while stamps and now - stamps[0] >= 60:
                stamps.popleft()
            if path != "/health" and len(stamps) >= API_REQUESTS_PER_MINUTE:
                with metrics_lock:
                    serving_metrics["rate_limited_total"] += 1
                return JSONResponse(status_code=429, content={"detail": "request rate limit exceeded"})
            if path != "/health":
                stamps.append(now)
        started_at = time.perf_counter()
        with metrics_lock:
            serving_metrics["requests_total"] += 1
            serving_metrics["active_requests"] += 1
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:16])
        try:
            response = await call_next(request)
            with metrics_lock:
                if response.status_code >= 500:
                    serving_metrics["server_errors_total"] += 1
                elif response.status_code >= 400:
                    serving_metrics["http_errors_total"] += 1
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception as exc:
            # Detailed exception information stays in server logs, not client responses.
            print(f"API internal error request_id={request_id} type={type(exc).__name__}", file=sys.stderr)
            with metrics_lock:
                serving_metrics["server_errors_total"] += 1
            return JSONResponse(status_code=500, content={"detail": "internal server error", "request_id": request_id})
        finally:
            with metrics_lock:
                serving_metrics["active_requests"] = max(0, serving_metrics["active_requests"] - 1)
                serving_metrics["total_latency_seconds"] += max(0.0, time.perf_counter() - started_at)
    @app.get("/health")
    def health():
        # Public liveness endpoint reveals no model/device/auth details.
        return {"status": "ok"}
    @app.get("/readyz")
    def readyz():
        snap = scheduler.snapshot()
        return {"status": "ready" if snap["worker_alive"] else "degraded", "device": engine.device, "quantization": quantization_status, "scheduler": snap}
    @app.get("/metrics")
    def metrics():
        with metrics_lock:
            snapshot = dict(serving_metrics)
        snapshot["average_request_latency_seconds"] = snapshot["total_latency_seconds"] / max(1, snapshot["requests_total"])
        snapshot["scheduler"] = scheduler.snapshot()
        return snapshot
    @app.post("/generate")
    def generate(request: GenerateRequest):
        kwargs = request_kwargs(request)
        try:
            return {"response": scheduler.submit(request.prompt, kwargs)}
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"generation failed: {type(exc).__name__}")
    @app.post("/generate_json")
    def generate_json(payload: dict):
        if parse_structured_output is None:
            raise HTTPException(status_code=503, detail="structured-output tooling is unavailable")
        prompt = payload.get("prompt")
        schema = payload.get("schema")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > API_MAX_PROMPT_CHARS:
            raise HTTPException(status_code=400, detail="prompt must be a non-empty string within the configured limit")
        if not isinstance(schema, dict) or len(json.dumps(schema, ensure_ascii=False)) > 16000:
            raise HTTPException(status_code=400, detail="schema must be a JSON object within the configured size limit")
        kwargs = {"max_new_tokens": payload.get("max_new_tokens", 128), "temperature": payload.get("temperature", 0.0),
                  "top_k": payload.get("top_k", 20), "top_p": payload.get("top_p", 1.0),
                  "generation_timeout_seconds": API_GENERATION_TIMEOUT_SECONDS}
        try:
            kwargs["max_new_tokens"] = int(kwargs["max_new_tokens"])
            kwargs["top_k"] = int(kwargs["top_k"])
            kwargs["temperature"] = float(kwargs["temperature"])
            kwargs["top_p"] = float(kwargs["top_p"])
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(status_code=400, detail="generation parameters must be numeric")
        if not 1 <= kwargs["max_new_tokens"] <= 512 or not 0 <= kwargs["top_k"] <= 1000 or not math.isfinite(kwargs["temperature"]) or not 0.0 <= kwargs["temperature"] <= 2.0 or not math.isfinite(kwargs["top_p"]) or not 0.0 < kwargs["top_p"] <= 1.0:
            raise HTTPException(status_code=400, detail="generation parameters are outside allowed bounds")
        structured_prompt = prompt + "\nReturn only JSON matching this schema: " + json.dumps(schema, ensure_ascii=False)
        if len(structured_prompt) > API_MAX_PROMPT_CHARS:
            raise HTTPException(status_code=413, detail="prompt plus schema instruction exceeds the configured prompt limit")
        try:
            response = scheduler.submit(structured_prompt, kwargs)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        parsed = parse_structured_output(response, schema)
        return {"response": response, "valid": bool(parsed["valid"]), "value": parsed["value"], "validation_errors": parsed["errors"][:16],
                "note": "Output is validated after generation; generation is not grammar-constrained and may fail validation."}

    @app.post("/generate_batch")
    def generate_batch(payload: dict):
        prompts = payload.get("prompts")
        if not isinstance(prompts, list) or not prompts or len(prompts) > API_MAX_BATCH_PROMPTS or not all(isinstance(x, str) and x.strip() for x in prompts):
            raise HTTPException(status_code=400, detail=f"prompts must be a non-empty list of up to {API_MAX_BATCH_PROMPTS} non-empty strings")
        if sum(len(x) for x in prompts) > API_MAX_BATCH_TOTAL_CHARS:
            raise HTTPException(status_code=413, detail="batch total prompt text exceeds configured size limit")
        try:
            kwargs = {
                "max_new_tokens": int(payload.get("max_new_tokens", 128)),
                "temperature": float(payload.get("temperature", 0.4)),
                "top_k": int(payload.get("top_k", 20)),
                "top_p": float(payload.get("top_p", 0.9)),
                "generation_timeout_seconds": API_GENERATION_TIMEOUT_SECONDS,
            }
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(status_code=400, detail="generation parameters must be numeric")
        if not 1 <= kwargs["max_new_tokens"] <= 512:
            raise HTTPException(status_code=400, detail="max_new_tokens must be in [1, 512]")
        if not math.isfinite(kwargs["temperature"]) or not 0.0 <= kwargs["temperature"] <= 2.0:
            raise HTTPException(status_code=400, detail="temperature must be finite and in [0, 2]")
        if not 0 <= kwargs["top_k"] <= 1000:
            raise HTTPException(status_code=400, detail="top_k must be in [0, 1000]")
        if not math.isfinite(kwargs["top_p"]) or not 0.0 < kwargs["top_p"] <= 1.0:
            raise HTTPException(status_code=400, detail="top_p must be finite and in (0, 1]")
        try:
            return {"responses": scheduler.submit_many(prompts, kwargs)}
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"batch generation failed: {type(exc).__name__}")
    @app.post("/jobs")
    def submit_job(request: GenerateRequest):
        kwargs = request_kwargs(request)
        try:
            job = scheduler.enqueue(request.prompt, kwargs)
            return {"job_id": job.job_id, "status": job.status, "poll_url": f"/jobs/{job.job_id}", "cancel_url": f"/jobs/{job.job_id}"}
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        result = scheduler.get_job(job_id)
        if result is None:
            raise HTTPException(status_code=404, detail="job not found or expired")
        return result
    @app.delete("/jobs/{job_id}")
    def cancel_job(job_id: str):
        result = scheduler.cancel_job(job_id)
        if result is None:
            raise HTTPException(status_code=404, detail="job not found or expired")
        return result
    @app.post("/generate_stream")
    def generate_stream(request: GenerateRequest):
        checked_kwargs = request_kwargs(request)
        if not stream_semaphore.acquire(timeout=API_QUEUE_TIMEOUT_SECONDS):
            raise HTTPException(status_code=503, detail="stream capacity reached; retry shortly")
        def events():
            stream = engine.generate_stream(request.prompt, request.max_new_tokens, request.temperature, request.top_k, request.top_p, API_GENERATION_TIMEOUT_SECONDS)
            try:
                for item in stream:
                    yield "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"
                    if item.get("done"):
                        break
            finally:
                try:
                    stream.close()
                except Exception:
                    pass
                stream_semaphore.release()
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    app.state.inference_scheduler = scheduler
    app.state.inference_engine = engine
    # Starlette/FastAPI versions normally expose add_event_handler, but some
    # wrappers and API-compatible implementations expose shutdown hooks only on
    # the router. Register via either public surface and fail clearly if neither
    # exists, rather than failing with AttributeError during create_app().
    shutdown_registrar = getattr(app, "add_event_handler", None)
    if callable(shutdown_registrar):
        shutdown_registrar("shutdown", scheduler.close)
    else:
        router = getattr(app, "router", None)
        shutdown_hooks = getattr(router, "on_shutdown", None)
        if isinstance(shutdown_hooks, list):
            shutdown_hooks.append(scheduler.close)
        else:
            scheduler.close()
            raise RuntimeError("This FastAPI-compatible app exposes no supported shutdown lifecycle hook.")
    return app
'''

    serve_source = r'''from pathlib import Path
import argparse
import os
from hyperarc_v1_runtime import HyperArcV1Engine, create_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HyperArc-v1 standalone inference/API runtime")
    parser.add_argument("--prompt", default=None, help="Single prompt; omit for interactive chat")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--api", action="store_true", help="Serve HTTP API; requires fastapi and uvicorn")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--int8", action="store_true", help="Experimental CPU-only dynamic INT8 quantization")
    args = parser.parse_args()
    if args.api:
        remote_bind = args.host not in ("127.0.0.1", "localhost", "::1")
        if remote_bind and not os.environ.get("HYPERARC_API_TOKEN", "").strip() and os.environ.get("HYPERARC_ALLOW_INSECURE_REMOTE") != "1":
            raise SystemExit("Refusing remote bind without authentication. Set HYPERARC_API_TOKEN, or explicitly set HYPERARC_ALLOW_INSECURE_REMOTE=1 only on a trusted network.")
        try:
            import uvicorn
        except Exception as exc:
            raise SystemExit("Install API dependencies with: pip install fastapi uvicorn") from exc
        require_auth = bool(os.environ.get("HYPERARC_API_TOKEN", "").strip()) or (remote_bind and os.environ.get("HYPERARC_ALLOW_INSECURE_REMOTE") != "1")
        uvicorn.run(create_app(Path(__file__).resolve().parent, use_int8=args.int8, require_auth=require_auth), host=args.host, port=args.port)
    else:
        engine = HyperArcV1Engine(Path(__file__).resolve().parent)
        if args.int8: print(engine.enable_dynamic_int8_cpu())
        if args.prompt is not None:
            print(engine.generate(args.prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature))
        else:
            print("HyperArc-v1 chat. Type /exit to quit.")
            while True:
                try:
                    prompt = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if prompt.casefold() in {"/exit", "/quit"}:
                    break
                if prompt:
                    print("HyperArc-v1: " + engine.generate(prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature))
'''
    tooling_source = r'''"""Safe schema validation helpers for HyperArc-v1 JSON generation."""
import json, re, math

def validate_json_schema(value, schema, path="$", max_errors=32):
    errors = []
    if not isinstance(schema, dict):
        return [f"{path}: schema node must be an object"]
    expected = schema.get("type")
    if expected is not None:
        expected_types = expected if isinstance(expected, list) else [expected]
        checks = {"object": lambda x: isinstance(x, dict), "array": lambda x: isinstance(x, list),
                  "string": lambda x: isinstance(x, str), "number": lambda x: isinstance(x, (int,float)) and not isinstance(x,bool) and math.isfinite(float(x)),
                  "integer": lambda x: isinstance(x,int) and not isinstance(x,bool), "boolean": lambda x: isinstance(x,bool), "null": lambda x: x is None}
        if not any(checks.get(t, lambda _: False)(value) for t in expected_types):
            return [f"{path}: value does not match schema type {expected!r}"]
    if "enum" in schema and value not in schema["enum"]: errors.append(f"{path}: value is not in enum")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value: errors.append(f"{path}.{key}: required property is missing")
        props = schema.get("properties", {})
        for key, child in value.items():
            if key in props: errors.extend(validate_json_schema(child, props[key], f"{path}.{key}", max_errors-len(errors)))
            elif schema.get("additionalProperties") is False: errors.append(f"{path}.{key}: additional property is not allowed")
    elif isinstance(value, list):
        if len(value) < int(schema.get("minItems", 0)): errors.append(f"{path}: array has fewer than minItems")
        if len(value) > int(schema.get("maxItems", 10**9)): errors.append(f"{path}: array has more than maxItems")
        if isinstance(schema.get("items"), dict):
            for i, child in enumerate(value): errors.extend(validate_json_schema(child, schema["items"], f"{path}[{i}]", max_errors-len(errors)))
    elif isinstance(value, str):
        if len(value) < int(schema.get("minLength", 0)): errors.append(f"{path}: string is shorter than minLength")
        if len(value) > int(schema.get("maxLength", 10**9)): errors.append(f"{path}: string is longer than maxLength")
        if schema.get("pattern"):
            try:
                if re.search(str(schema["pattern"]), value) is None: errors.append(f"{path}: string does not match pattern")
            except re.error: errors.append(f"{path}: schema contains an invalid pattern")
    elif isinstance(value, (int,float)) and not isinstance(value,bool):
        if "minimum" in schema and value < schema["minimum"]: errors.append(f"{path}: number is below minimum")
        if "maximum" in schema and value > schema["maximum"]: errors.append(f"{path}: number exceeds maximum")
    return errors[:max_errors]

def _extract_json_payload(text):
    if not isinstance(text, str): raise TypeError("output must be a string")
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.I|re.S)
    if fenced: stripped = fenced.group(1).strip()
    for start, char in enumerate(stripped):
        if char not in "{[": continue
        stack=[]; in_string=False; escaped=False
        for idx in range(start, len(stripped)):
            ch=stripped[idx]
            if in_string:
                if escaped: escaped=False
                elif ch=="\\": escaped=True
                elif ch=='"': in_string=False
                continue
            if ch=='"': in_string=True
            elif ch=="{": stack.append("}")
            elif ch=="[": stack.append("]")
            elif ch in "}]":
                if not stack or ch!=stack[-1]: break
                stack.pop()
                if not stack: return stripped[start:idx+1]
    raise ValueError("no complete JSON object or array found")

def parse_structured_output(text, schema=None):
    try: value=json.loads(_extract_json_payload(text))
    except Exception as exc: return {"valid":False,"value":None,"errors":[f"JSON parse failed: {type(exc).__name__}: {str(exc)[:200]}"]}
    errors=validate_json_schema(value, schema) if schema is not None else []
    return {"valid":not errors,"value":value,"errors":errors}
'''
    tooling_source += "\n\n" + _safe_getsource(SafeToolRegistry) + "\n"

    tooling_path = export_dir / "hyperarc_v1_tooling.py"
    compile(tooling_source, str(tooling_path), "exec")
    tooling_path.write_text(tooling_source, encoding="utf-8")
    runtime_path = export_dir / "hyperarc_v1_runtime.py"
    serve_path = export_dir / "serve.py"
    compile(runtime_source, str(runtime_path), "exec")
    compile(serve_source, str(serve_path), "exec")
    runtime_path.write_text(runtime_source, encoding="utf-8")
    serve_path.write_text(serve_source, encoding="utf-8")
    readme = """# HyperArc-v1 portable inference bundle

Local inference:

```bash
python serve.py --prompt \"What is Python?\"
python serve.py
```

Optional HTTP API (install `fastapi` and `uvicorn`):

```bash
python serve.py --api --host 127.0.0.1 --port 8000
```

POST JSON to `/generate`, e.g. `{"prompt":"Explain a variable.","max_new_tokens":80}`. `/generate_json` validates JSON output against a supplied schema after generation; it does not use constrained decoding. `/generate_batch` uses bounded microbatches grouped by compatible token length; `/generate_stream` emits Server-Sent Events with cumulative decoded text snapshots.

Set `HYPERARC_API_TOKEN` for `Authorization: Bearer <token>`. Remote binds are refused without a token unless `HYPERARC_ALLOW_INSECURE_REMOTE=1` is explicitly set for a trusted network only. Direct programmatic `create_app()` calls require a token unless `require_auth=False` is explicitly passed for trusted local development. `/health` is a minimal public liveness endpoint; `/readyz`, `/metrics`, generation routes, and job routes use the auth middleware. Request size, prompt length, rate, queue depth, generation time, and concurrent streams are bounded. Batch and single requests share the same scheduler; async jobs can be submitted with `POST /jobs`, polled with `GET /jobs/{job_id}`, and cancellation requested with `DELETE /jobs/{job_id}`. Running GPU kernels cannot always be interrupted immediately; cancellation suppresses the response when the active step finishes.

GPU-only inference: the exported runtime requires a CUDA-compatible PyTorch backend (NVIDIA CUDA or compatible AMD ROCm). CPU fallback and CPU inference are disabled. Run `python validate_export.py --static-only` for checksum/syntax validation without a GPU, or `python validate_export.py` on a compatible GPU host for a generation smoke test. If the tokenizer is byte-level BPE, install `tokenizers`. No external pretrained model or dataset is included. Only load export files you trust.
"""
    readme += "\n\n## Production deployment assets\n\n- `requirements.txt` contains supported dependency ranges.\n- `requirements-lock.txt` records versions observed during export; choose a matching platform-specific PyTorch wheel for CUDA deployments.\n- `Dockerfile` installs the application dependencies; running it requires a compatible GPU-enabled container runtime, host driver, and CUDA-compatible PyTorch backend.\n- `.github/workflows/ci.yml` runs export integrity/compile/smoke checks.\n- `validate_export.py` verifies hashes and loads the exported model.\n- `hyperarc_v1_tooling.py` validates structured JSON output; `/generate_json` reports schema compliance without claiming constrained decoding.\n\nThe exported API requires `HYPERARC_API_TOKEN` for remote access. Put it behind a trusted TLS reverse proxy; this server does not configure public TLS itself. Rate limiting in this single process is not a substitute for a shared reverse-proxy limit. Research-only exports are not approved for production merely because they load.\n"
    (export_dir / "README.md").write_text(readme, encoding="utf-8")

    def _installed_version(package_name):
        try:
            from importlib.metadata import version
            return version(package_name)
        except Exception:
            return None

    requirements = ["torch>=2.2"]
    if tokenizer.kind == "bpe":
        requirements.append("tokenizers>=0.15")
    requirements.extend(["fastapi>=0.110", "uvicorn>=0.27", "safetensors>=0.4"])
    (export_dir / "requirements.txt").write_text(
        "# Base dependency ranges. For reproducible deployment use requirements-lock.txt\n"
        "# and install a PyTorch wheel matching your CPU/CUDA platform.\n"
        + "\n".join(requirements) + "\n", encoding="utf-8")
    lock_lines = [f"torch=={str(torch.__version__).split('+')[0]}"]
    for _package in ("tokenizers", "fastapi", "uvicorn", "safetensors", "matplotlib", "ipywidgets"):
        _version = _installed_version(_package)
        if _version:
            lock_lines.append(f"{_package}=={_version}")
    (export_dir / "requirements-lock.txt").write_text(
        "# Version snapshot from the export environment. Review PyTorch platform/CUDA wheel before deployment.\n"
        + "\n".join(lock_lines) + "\n", encoding="utf-8")

    dockerfile = """FROM python:3.11-slim\nWORKDIR /app\nENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1\nCOPY requirements.txt requirements-lock.txt ./\nRUN pip install --no-cache-dir -r requirements-lock.txt && pip install --no-cache-dir -r requirements.txt\nCOPY . .\n# Supply HYPERARC_API_TOKEN at container runtime; never bake secrets into this image.\nEXPOSE 8000\nHEALTHCHECK --interval=30s --timeout=3s --start-period=20s CMD python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)\" || exit 1\nCMD [\"python\", \"serve.py\", \"--api\", \"--host\", \"0.0.0.0\", \"--port\", \"8000\"]\n"""
    (export_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    validator = r"""#!/usr/bin/env python3
# Validate export hashes and syntax; optionally load/run a tiny GPU generation smoke test.
import hashlib, json, sys
from pathlib import Path
import torch
root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
for relpath, expected in manifest.get("files_sha256", {}).items():
    path = root / relpath
    if not path.is_file():
        raise SystemExit(f"missing artifact: {relpath}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"checksum mismatch: {relpath}")
for relpath in ("hyperarc_v1_runtime.py", "serve.py", "hyperarc_v1_tooling.py"):
    compile((root / relpath).read_text(encoding="utf-8"), str(root / relpath), "exec")
if "--static-only" in sys.argv:
    print(json.dumps({"status": "pass", "release_channel": manifest.get("release_channel"), "checksummed_files": len(manifest.get("files_sha256", {})), "syntax_check": True, "generation_smoke": "skipped by --static-only"}, indent=2))
    raise SystemExit(0)
if not torch.cuda.is_available():
    raise SystemExit("GPU generation smoke test requires a CUDA-compatible GPU. Use --static-only for checksum and syntax validation without a GPU.")
from hyperarc_v1_runtime import HyperArcV1Engine
engine = HyperArcV1Engine(root, device="cuda")
answer = engine.generate("export verification", max_new_tokens=2, temperature=0.0, top_k=1, top_p=1.0)
assert isinstance(answer, str), "generation result is not text"
print(json.dumps({"status": "pass", "release_channel": manifest.get("release_channel"), "parameter_count": manifest.get("parameter_count"), "checksummed_files": len(manifest.get("files_sha256", {})), "generation_smoke": True}, indent=2))
"""
    (export_dir / "validate_export.py").write_text(validator, encoding="utf-8")

    workflow_dir = export_dir / ".github" / "workflows"
    workflow_dir.mkdir(parents=True, exist_ok=True)
    ci_workflow = """name: HyperArc-v1 export validation\non:\n  push:\n  pull_request:\njobs:\n  smoke-test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - uses: actions/setup-python@v5\n        with:\n          python-version: "3.11"\n      - run: python -m pip install --upgrade pip\n      - run: python -m pip install -r requirements-lock.txt\n      - run: python -m pip install -r requirements.txt\n      - run: python -m py_compile hyperarc_v1_runtime.py hyperarc_v1_tooling.py serve.py validate_export.py\n      - run: python validate_export.py --static-only\n"""
    (workflow_dir / "ci.yml").write_text(ci_workflow, encoding="utf-8")

    def sha256_file(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    artifacts = [
        weights_path, export_dir / "config.json", export_dir / "tokenizer_state.json", runtime_path, tooling_path, serve_path,
        export_dir / "README.md", export_dir / "requirements.txt", export_dir / "requirements-lock.txt",
        export_dir / "Dockerfile", export_dir / "validate_export.py", workflow_dir / "ci.yml",
    ]
    if safetensors_exported:
        artifacts.append(safetensors_path)
    manifest = {
        "format_version": 3,
        "trainer": "HyperArc-v1 AutoPilot",
        "release_channel": str(release_channel),
        "production_approved": bool(release_channel == "production-approved" and HUMAN_APPROVE_PRODUCTION_RELEASE),
        "requires_human_review": True,
        "release_policy_version": RELEASE_POLICY_VERSION,
        "created_unix": time.time(),
        "model_architecture": {k: getattr(cfg, k) for k in _ARCH_KEYS},
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "tokenizer_kind": tokenizer.kind,
        "dataset_fingerprint": DATASET_FINGERPRINT,
        "pretraining_data_fingerprint": PRETRAIN_DATA_FINGERPRINT,
        "quality_summary": quality_summary,
        "validation_summary": validation_summary,
        "runtime_requirements": {"python": platform.python_version(), "pytorch": torch.__version__, "tokenizers_required": tokenizer.kind == "bpe", "fastapi_optional": True, "requirements_lock": "requirements-lock.txt", "platform_note": "PyTorch CUDA wheels must match the deployment platform; check requirements-lock.txt before installing on GPUs."},
        "files_sha256": {path.relative_to(export_dir).as_posix(): sha256_file(path) for path in artifacts},
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    bundle_tmp = bundle_path + ".tmp"
    try:
        with zipfile.ZipFile(bundle_tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(export_dir.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(export_dir).as_posix())
        os.replace(bundle_tmp, bundle_path)
    finally:
        try:
            if os.path.exists(bundle_tmp):
                os.remove(bundle_tmp)
        except OSError:
            pass
    return {"directory": str(export_dir), "zip": bundle_path, "runtime": str(runtime_path), "serve_script": str(serve_path), "manifest": str(export_dir / "manifest.json"), "safetensors_exported": bool(safetensors_exported), "release_channel": str(release_channel)}


def write_dataset_manifest():
    manifest = {
        "source_path": os.path.abspath(DATA_PATH),
        "dataset_fingerprint_sha256": DATASET_FINGERPRINT,
        "raw_valid_records_before_pair_dedup": len(RAW_PAIRS),
        "unique_pairs_after_dedup": len(TRAINING_PAIRS),
        "duplicates_removed": duplicates_removed,
        "pretraining_corpus_path": os.path.abspath(PRETRAIN_TEXT_PATH) if PRETRAIN_TEXT_PATH else None,
        "pretraining_data_fingerprint_sha256": PRETRAIN_DATA_FINGERPRINT,
        "local_corpus_documents_train_validation_test": {"train": len(_external_train_docs), "validation": len(_external_val_docs), "test": len(PRETRAIN_TEST_TEXTS)},
        "split_method": split_method,
        "train_pairs": len(train_pairs), "validation_pairs": len(val_pairs), "test_pairs": len(test_pairs),
        "ingest_records": DATASET_INGEST_MANIFEST,
        "quality_report": DATA_QUALITY_REPORT,
        "note": "Contains provenance hashes and line numbers, not raw prompt/response content.",
    }
    temp = DATASET_MANIFEST_PATH + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temp, DATASET_MANIFEST_PATH)
    return DATASET_MANIFEST_PATH


def run_inference_benchmark(repeats=3, max_new_tokens=12):
    """Measure local greedy decode latency and token throughput without changing weights."""
    prompt = "Explain what a variable is in one sentence."
    prompt_ids = tokenizer.encode(SYSTEM_PREFIX + prompt + ASSISTANT_PREFIX)[-(cfg.block_size - 1):]
    if not prompt_ids:
        prompt_ids = tokenizer.encode(ASSISTANT_PREFIX)[-(cfg.block_size - 1):]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    latencies = []
    generated_counts = []
    first_token_latencies = []
    memory_before = torch.cuda.memory_allocated() if DEVICE == "cuda" else 0
    if DEVICE == "cuda":
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    # Warmup is excluded from timing but included in peak inference memory.
    model.eval()
    with torch.inference_mode():
        _ = model.generate(input_ids, max_new_tokens=2, temperature=0.0, top_k=1,
                           top_p=1.0, repetition_penalty=1.0,
                           eos_token_id=tokenizer.eos_token_id,
                           pad_token_id=tokenizer.pad_id, use_cache=USE_KV_CACHE)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        # Approximate time-to-first-token: prompt prefill plus selection of the first next token.
        # It excludes HTTP/server queue time and is not a service-level latency guarantee.
        for _ in range(max(1, int(repeats))):
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t_first = time.perf_counter()
            with autocast_context():
                if USE_KV_CACHE:
                    _first_logits, _, _first_cache = model(input_ids, use_cache=True)
                else:
                    _first_logits, _ = model(input_ids)
            _ = torch.argmax(_first_logits[:, -1, :].float(), dim=-1)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            first_token_latencies.append(time.perf_counter() - t_first)
            t0 = time.perf_counter()
            out = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=0.0,
                                 top_k=1, top_p=1.0, repetition_penalty=1.0,
                                 eos_token_id=tokenizer.eos_token_id,
                                 pad_token_id=tokenizer.pad_id, use_cache=USE_KV_CACHE)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            elapsed = max(1e-9, time.perf_counter() - t0)
            count = max(0, int(out.shape[1]) - len(prompt_ids))
            latencies.append(elapsed)
            generated_counts.append(count)
    median_latency = sorted(latencies)[len(latencies) // 2]
    median_tokens = sorted(generated_counts)[len(generated_counts) // 2]
    peak_allocated = peak_reserved = peak_increment = None
    if DEVICE == "cuda":
        try:
            peak_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
            peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
            peak_increment = max(0, torch.cuda.max_memory_allocated() - memory_before) / (1024 ** 3)
        except Exception:
            pass
    return {
        "device": DEVICE,
        "kv_cache_enabled": bool(USE_KV_CACHE),
        "prompt_token_count": len(prompt_ids),
        "requested_new_tokens": int(max_new_tokens),
        "repeats": len(latencies),
        "median_latency_seconds": round(median_latency, 6),
        "time_to_first_token_seconds_median": round(sorted(first_token_latencies)[len(first_token_latencies) // 2], 6) if first_token_latencies else None,
        "time_to_first_token_samples_seconds": [round(v, 6) for v in first_token_latencies],
        "median_generated_tokens": int(median_tokens),
        "median_generated_tokens_per_second": round(median_tokens / max(1e-9, median_latency), 3),
        "latency_samples_seconds": [round(v, 6) for v in latencies],
        "peak_gpu_memory_allocated_gib_during_inference": round(peak_allocated, 6) if peak_allocated is not None else None,
        "peak_gpu_memory_reserved_gib_during_inference": round(peak_reserved, 6) if peak_reserved is not None else None,
        "gpu_memory_increment_gib_during_inference": round(peak_increment, 6) if peak_increment is not None else None,
        "note": "Microbenchmark for this model/runtime/hardware only; not a service-level SLA and not a quality metric.",
    }


@torch.no_grad()
def _evaluate_model_loss(model_to_eval, examples, max_batches=3):
    if not examples:
        return float("nan")
    prior_training = model_to_eval.training
    model_to_eval.eval()
    weighted_loss = 0.0
    weighted_tokens = 0
    rng = random.Random(SEED + 991)
    try:
        batches = min(max(1, int(max_batches)), len(examples))
        for _ in range(batches):
            batch = rng.sample(examples, min(MICROBATCH_SIZE, len(examples)))
            x, y = collate(batch, tokenizer)
            x, y = x.to(DEVICE), y.to(DEVICE)
            token_count = int((y != -100).sum().item())
            with autocast_context():
                _, loss = model_to_eval(x, y)
            if loss is not None and torch.isfinite(loss) and token_count:
                weighted_loss += float(loss.float().item()) * token_count
                weighted_tokens += token_count
        return weighted_loss / max(1, weighted_tokens)
    finally:
        model_to_eval.train(prior_training)


def run_short_seed_sensitivity_diagnostic():
    """Optional independent tiny runs; diagnostics only, not full-training comparisons."""
    if not RUN_MULTI_SEED_TRAINING_REPLICATES:
        return {"enabled": False, "reason": "disabled; enable explicitly because this adds training cost"}
    if DISTRIBUTED:
        return {"enabled": False, "reason": "not run inside a DDP launch to avoid interfering with rank synchronization"}
    python_rng_state = random.getstate()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if DEVICE == "cuda" else None
    train_rng_state = TRAIN_RNG.getstate()
    results = []
    try:
        for seed in MULTI_SEED_REPLICATE_SEEDS[:5]:
            torch.manual_seed(int(seed))
            if DEVICE == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            replica = HyperArcV1(cfg).to(DEVICE)
            replica_opt = torch.optim.AdamW(replica.parameters(), lr=ACTIVE_LEARNING_RATE, weight_decay=ACTIVE_WEIGHT_DECAY)
            replica_rng = random.Random(int(seed))
            replica.train()
            initial_state = {k: v.detach().cpu().clone() for k, v in replica.state_dict().items()}
            initial_val = _evaluate_model_loss(replica, val_examples, max_batches=3)
            successful_steps = 0
            for _step_idx in range(max(1, min(int(MULTI_SEED_REPLICATE_STEPS), 32))):
                if _wall_budget_exceeded():
                    break
                batch = replica_rng.sample(train_examples, min(MICROBATCH_SIZE, len(train_examples)))
                x, y = collate(batch, tokenizer)
                x, y = x.to(DEVICE), y.to(DEVICE)
                replica_opt.zero_grad(set_to_none=True)
                with autocast_context():
                    _, loss = replica(x, y)
                if loss is None or not torch.isfinite(loss):
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(replica.parameters(), GRAD_CLIP_NORM)
                replica_opt.step()
                successful_steps += 1
            final_val = _evaluate_model_loss(replica, val_examples, max_batches=3)
            results.append({
                "seed": int(seed), "steps_completed": successful_steps,
                "initial_validation_ce_per_token": (float(initial_val) if math.isfinite(initial_val) else None),
                "after_short_run_validation_ce_per_token": (float(final_val) if math.isfinite(final_val) else None),
                "note": "Short independent random-initialization diagnostic only; not comparable to the fully trained final model.",
            })
            del replica, replica_opt
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    finally:
        random.setstate(python_rng_state)
        torch.set_rng_state(torch_rng_state)
        if DEVICE == "cuda" and cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
        TRAIN_RNG.setstate(train_rng_state)
    return {"enabled": True, "seeds": [r["seed"] for r in results], "replicates": results, "interpretation": "Estimates seed sensitivity over short runs, not a claim of trained-model quality."}


