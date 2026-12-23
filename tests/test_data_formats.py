import hashlib
import json
import os
import re
import shutil
import tempfile
import unittest
import contextlib
import io
from pathlib import Path

from helpers import ROOT, load_definitions

EXAMPLES = ROOT / "data" / "examples"
ns = {"os": os, "re": re, "json": json, "hashlib": hashlib, "MAX_EXAMPLE_CHARS": 200000,
      "PREFERENCE_MAX_EXAMPLES": 5000, "PRETRAIN_MAX_CHARS": 0,
      "_available_host_memory_bytes": lambda: 8 * 10**9}
load_definitions("data/s05_dataset.py", ["_repair_jsonl_record", "_first_nonempty_string",
                                         "load_training_pairs", "normalize_for_duplicate_check"], ns)
load_definitions("core/s03_utilities.py", ["load_preference_pairs"], ns)
load_definitions("data/s06_corpus_tokenizers.py", ["load_user_owned_text_documents"], ns)


class DataFormatTests(unittest.TestCase):
    """The committed examples must load with the trainer's own parsers."""

    def test_training_examples(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            copy = shutil.copy(EXAMPLES / "train.jsonl", Path(tmp) / "train.jsonl")
            pairs = ns["load_training_pairs"](str(copy))
        self.assertEqual(len(pairs), 4)

    def test_preference_examples(self):
        self.assertEqual(len(ns["load_preference_pairs"](str(EXAMPLES / "preferences.jsonl"))), 5)

    def test_corpus_examples(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(len(ns["load_user_owned_text_documents"](str(EXAMPLES / "corpus.txt"))), 5)


if __name__ == "__main__":
    unittest.main()
