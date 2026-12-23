# ============================================================================
# HyperArc-v1-Instruct AutoPilot — adaptive, validated, resumable GPU trainer
# UNIVERSAL / PORTABLE: run as a Python script or notebook cell in Colab or a
# local/server/Jupyter environment with a supported PyTorch CUDA-compatible GPU.
# Colab is auto-detected and defaults to /content/{train.jsonl,hyperarc_v1_runs/}.
# EVERY non-Colab environment defaults to ./train.jsonl and ./hyperarc_v1_runs/.
# Set HYPERARC_DATA_PATH, HYPERARC_RUN_DIR, and related path env vars to
# place data/output anywhere. HYPERARC_COLAB_MODE=auto|true|false overrides
# environment detection. Note: this trainer currently requires CUDA/ROCm via
# torch.cuda; it is portable across runtimes, but is not CPU-only / MPS / XPU.
#
# Architecture intentionally preserved: RMSNorm + RoPE + GQA + SwiGLU, tied
# embeddings, optional experimental sparse MoE, and the existing User/Assistant
# prompt format. Training/runtime systems are improved around that architecture.
# Maintenance update: example-aware step planning, token-weighted accumulation,
# safer preference-candidate selection, conservative split grouping, explicit
# prompt-mask/next-token tests, test-split isolation, relevance/repetition diagnostics,
# task-category metrics, and release-gate enforcement for prompt leakage.
#
# Important: this model trains from random initialization. A better trainer helps
# it use its data/compute more effectively, but cannot turn a small randomly
# initialized model and small dataset into a frontier-scale assistant.
# ============================================================================

import os
import math
import random
import time
import html
import json
import re
import hashlib
import copy
import contextlib
import traceback
import subprocess
import sys
import importlib
import shutil
import tempfile
import ast
import zipfile
import textwrap
import platform
from collections import Counter, defaultdict, deque
from pathlib import Path
import threading
import uuid
import secrets
import queue
from dataclasses import dataclass, asdict


def _available_host_memory_bytes():
    """Best-effort free host/container RAM query for safe in-memory data budgets."""
    candidates = []
    try:
        import psutil
        candidates.append(max(0, int(psutil.virtual_memory().available)))
    except Exception:
        pass
    # Respect Linux container/cgroup memory quotas instead of trusting host RAM alone.
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            limit_raw = Path(limit_path).read_text(encoding="ascii").strip()
            usage_raw = Path(usage_path).read_text(encoding="ascii").strip()
            if limit_raw.lower() == "max":
                continue
            limit, usage = int(limit_raw), int(usage_raw)
            # Ignore the enormous sentinel values used to mean "no cgroup limit".
            if 0 < limit < (1 << 60) and usage >= 0:
                candidates.append(max(0, limit - usage))
        except Exception:
            pass
    try:
        if hasattr(os, "sysconf"):
            pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and page_size > 0:
                candidates.append(pages * page_size)
    except Exception:
        pass
    if candidates:
        positives = [value for value in candidates if value > 0]
        return min(positives) if positives else 0
    try:
        if os.name == "nt":
            import ctypes
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return max(0, int(status.ullAvailPhys))
    except Exception:
        pass
    return None


AUTO_INSTALL_OPTIONAL_PACKAGES = True


def _detect_colab_environment():
    """Best-effort Google Colab detection; never assumes all notebooks are Colab."""
    if "google.colab" in sys.modules:
        return True
    if any(os.environ.get(name) for name in (
        "COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "COLAB_GPU", "COLAB_TPU_ADDR"
    )):
        return True
    try:
        shell = get_ipython()
        if shell is not None:
            shell_type = type(shell).__module__.lower()
            if "google.colab" in shell_type:
                return True
    except Exception:
        pass
    return False


def _resolve_colab_mode(setting=None):
    """Support an explicit true/false override, with automatic detection by default."""
    if setting is None:
        setting = os.getenv("HYPERARC_COLAB_MODE", "auto")
    setting = str(setting).strip().lower()
    if setting in {"1", "true", "yes", "on"}:
        return True
    if setting in {"0", "false", "no", "off"}:
        return False
    if setting in {"", "auto", "detect"}:
        return _detect_colab_environment()
    raise ValueError(
        "HYPERARC_COLAB_MODE must be auto, true/1, or false/0; "
        f"received {setting!r}."
    )


# Colab is optional, never required. This is the explicit True/False/auto switch:
# change to "true" or "false" here, or set HYPERARC_COLAB_MODE in the environment.
# "auto" detects Colab and otherwise selects portable non-Colab defaults.
COLAB_MODE_OVERRIDE = os.getenv("HYPERARC_COLAB_MODE", "auto").strip().lower()
COLAB_MODE = _resolve_colab_mode(COLAB_MODE_OVERRIDE)


def _interactive_environment():
    """Return whether optional notebook-friendly dependency installation is appropriate."""
    try:
        return get_ipython() is not None
    except Exception:
        return COLAB_MODE


def _best_effort_install(package_name):
    """Install a small optional dependency only in interactive notebook environments."""
    if not AUTO_INSTALL_OPTIONAL_PACKAGES or not _interactive_environment():
        return False
    try:
        print(f"Optional dependency '{package_name}' missing; attempting automatic installation...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", package_name],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90, check=False,
        )
        if result.returncode == 0:
            return True
        print(f"Optional install did not succeed for {package_name}; continuing without it.")
    except Exception as exc:
        print(f"Optional install skipped for {package_name}: {type(exc).__name__}: {exc}")
    return False


import torch
import torch.nn as nn
import torch.nn.functional as F

# This trainer uses CUDA-runtime APIs throughout its optimizer, mixed-precision,
# memory-probing, and checkpoint-resume paths. ROCm PyTorch exposes these APIs as
# torch.cuda as well. Do not silently fall back to CPU or claim unsupported GPU
# backends are compatible.
if not torch.cuda.is_available():
    _other_gpu_backends = []
    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            _other_gpu_backends.append("Apple MPS")
    except Exception:
        pass
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            _other_gpu_backends.append("Intel XPU")
    except Exception:
        pass
    _backend_note = (" Detected GPU backend(s): " + ", ".join(_other_gpu_backends) + "; "
                     "this release does not yet support those backends end-to-end.") if _other_gpu_backends else ""
    raise RuntimeError(
        "HyperArc-v1 AutoPilot is GPU-only and requires a PyTorch CUDA-compatible "
        "backend (NVIDIA CUDA, or AMD ROCm where torch.cuda.is_available() is True). "
        "CPU training is intentionally disabled; no CPU fallback was attempted." + _backend_note
    )

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    plt = None
    MATPLOTLIB_AVAILABLE = False

try:
    from IPython.display import display, clear_output, HTML
    IPYTHON_DISPLAY_AVAILABLE = True
except Exception:
    IPYTHON_DISPLAY_AVAILABLE = False
    def display(*args, **kwargs):
        return None
    def clear_output(*args, **kwargs):
        return None
    def HTML(value=""):
        return value
try:
    import ipywidgets as widgets
except Exception:
    widgets = None
    if _best_effort_install("ipywidgets"):
        try:
            widgets = importlib.import_module("ipywidgets")
        except Exception:
            widgets = None
if widgets is None:
    # Plain-Python fallback: training/tests still run, but the notebook dashboard
    # and interactive chat controls are unavailable without ipywidgets.
    class _DummyWidget:
        def __init__(self, *args, **kwargs):
            self.value = kwargs.get("value", "")
            self.disabled = kwargs.get("disabled", False)
            self.children = args[0] if args else kwargs.get("children", None)
        def on_click(self, *args, **kwargs): pass
        def on_submit(self, *args, **kwargs): pass
        def clear_output(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
    class _DummyWidgets:
        IntProgress = HTML = Output = Text = Button = Layout = _DummyWidget
        @staticmethod
        def VBox(children): return _DummyWidget(children=children)
        @staticmethod
        def HBox(children): return _DummyWidget(children=children)
    widgets = _DummyWidgets()
    print("NOTE: ipywidgets is unavailable; training will run without the notebook dashboard/chat UI.")

# Optional dependency used for a subword tokenizer. If unavailable, the trainer
# remains runnable with the original self-contained character tokenizer.
def _import_tokenizers():
    from tokenizers import Tokenizer as _Tokenizer
    from tokenizers.models import BPE as _BPE
    from tokenizers.pre_tokenizers import ByteLevel as _ByteLevel
    from tokenizers.decoders import ByteLevel as _ByteLevelDecoder
    from tokenizers.trainers import BpeTrainer as _BpeTrainer
    return _Tokenizer, _BPE, _ByteLevel, _ByteLevelDecoder, _BpeTrainer


try:
    HFTokenizer, BPE, ByteLevel, ByteLevelDecoder, BpeTrainer = _import_tokenizers()
    TOKENIZERS_AVAILABLE = True
except Exception:
    if _best_effort_install("tokenizers"):
        try:
            HFTokenizer, BPE, ByteLevel, ByteLevelDecoder, BpeTrainer = _import_tokenizers()
            TOKENIZERS_AVAILABLE = True
        except Exception:
            HFTokenizer = BPE = ByteLevel = ByteLevelDecoder = BpeTrainer = None
            TOKENIZERS_AVAILABLE = False
    else:
        HFTokenizer = BPE = ByteLevel = ByteLevelDecoder = BpeTrainer = None
        TOKENIZERS_AVAILABLE = False

