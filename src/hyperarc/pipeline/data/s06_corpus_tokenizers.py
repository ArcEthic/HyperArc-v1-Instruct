# ---------------------- User-owned pretraining corpus -----------------------
PRETRAIN_CHAR_LIMIT_EFFECTIVE = None
PRETRAIN_CHAR_LIMIT_POLICY = None

def load_user_owned_text_documents(path):
    """Read an optional local text corpus supplied by the user; never downloads data."""
    global PRETRAIN_CHAR_LIMIT_EFFECTIVE, PRETRAIN_CHAR_LIMIT_POLICY
    if not path:
        PRETRAIN_CHAR_LIMIT_EFFECTIVE = None
        PRETRAIN_CHAR_LIMIT_POLICY = "no local text corpus configured"
        return []
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"PRETRAIN_TEXT_PATH={path!r} was configured but does not exist. "
            "Use a local text file you own, or unset PRETRAIN_TEXT_PATH."
        )
    requested_char_limit = int(PRETRAIN_MAX_CHARS or 0)
    if requested_char_limit > 0:
        effective_char_limit = requested_char_limit
        PRETRAIN_CHAR_LIMIT_POLICY = "explicit user cap"
    elif requested_char_limit < 0:
        effective_char_limit = 0  # 0 in this local variable means unbounded read.
        PRETRAIN_CHAR_LIMIT_POLICY = "explicit unbounded read"
    else:
        available_ram = _available_host_memory_bytes()
        # Paragraph splitting creates extra string objects, so reserve most RAM for
        # the dataset, tokenizer, packed sequences and training batches.
        effective_char_limit = int(available_ram * 0.05) if available_ram else 0
        PRETRAIN_CHAR_LIMIT_POLICY = "available-host-RAM autopilot cap" if effective_char_limit > 0 else "unbounded; host RAM query unavailable"
    PRETRAIN_CHAR_LIMIT_EFFECTIVE = int(effective_char_limit) if effective_char_limit > 0 else None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read(effective_char_limit + 1 if effective_char_limit > 0 else -1)
    if effective_char_limit > 0 and len(content) > effective_char_limit:
        print(f"AUTOPILOT: local text corpus capped at {effective_char_limit:,} characters from available RAM; set HYPERARC_PRETRAIN_MAX_CHARS=-1 to read it without a cap.")
        content = content[:effective_char_limit]
    docs = [part.strip() for part in re.split(r"\n\s*\n", content) if part.strip()]
    # If the file has no paragraph breaks, line-level chunks are a better split unit.
    if len(docs) < 5:
        line_docs = [line.strip() for line in content.splitlines() if line.strip()]
        if len(line_docs) > len(docs):
            docs = line_docs
    print(f"Optional user-owned text documents loaded: {len(docs):,} from {path}")
    return docs


_external_docs = load_user_owned_text_documents(PRETRAIN_TEXT_PATH)
if len(_external_docs) >= 3:
    _doc_rng = random.Random(SEED + 17)
    _doc_rng.shuffle(_external_docs)
    _n_external_test = max(1, int(round(len(_external_docs) * TEST_FRACTION)))
    _n_external_val = max(1, int(round(len(_external_docs) * VALIDATION_FRACTION)))
    while _n_external_test + _n_external_val >= len(_external_docs):
        if _n_external_val > 1:
            _n_external_val -= 1
        else:
            _n_external_test = max(1, _n_external_test - 1)
            if _n_external_test + _n_external_val >= len(_external_docs):
                _n_external_test = 1
                _n_external_val = 1
                break
    _external_test_docs = _external_docs[:_n_external_test]
    _external_val_docs = _external_docs[_n_external_test:_n_external_test + _n_external_val]
    _external_train_docs = _external_docs[_n_external_test + _n_external_val:]
else:
    _external_train_docs = list(_external_docs)
    _external_val_docs = []
    _external_test_docs = []
    if _external_docs:
        print("NOTE: fewer than 3 local text documents; a separate document-level validation/test split is unavailable.")


def pair_as_lm_text(pair):
    user_text, assistant_text = pair
    return SYSTEM_PREFIX + user_text + ASSISTANT_PREFIX + assistant_text


PRETRAIN_TRAIN_TEXTS = list(_external_train_docs) + [pair_as_lm_text(p) for p in train_pairs]
PRETRAIN_VAL_TEXTS = list(_external_val_docs) + [pair_as_lm_text(p) for p in val_pairs]
PRETRAIN_TEST_TEXTS = list(_external_test_docs) + [pair_as_lm_text(p) for p in test_pairs]
_pretrain_fingerprint_src = "\n".join(PRETRAIN_TRAIN_TEXTS) + "\0VAL\0" + "\n".join(PRETRAIN_VAL_TEXTS) + "\0TEST\0" + "\n".join(PRETRAIN_TEST_TEXTS)
PRETRAIN_DATA_FINGERPRINT = hashlib.sha256((DATASET_FINGERPRINT + "\0" + _pretrain_fingerprint_src).encode("utf-8")).hexdigest()
if PRETRAIN_TEXT_PATH is None:
    print("Stage-1 corpus: only the training split of your own instruction dataset (no external data).")
else:
    print("Stage-1 corpus: your local text file plus the training split of your own instruction dataset.")

# ----------------------------- Tokenizers -----------------------------------
class CharTokenizer:
    """Original self-contained character tokenizer, retained as a fallback."""
    kind = "char"
    def __init__(self, texts):
        extra_chars = set(chr(i) for i in range(32, 127)) | {"\n", "\t", "\r"}
        chars = sorted(set("".join(texts)) | extra_chars)
        self.itos = ["<PAD>", "<UNK>"] + chars
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.pad_id = self.stoi["<PAD>"]
        self.unk_id = self.stoi["<UNK>"]
        self.eos_token_id = None

    def encode(self, text):
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids if self.itos[int(i)] not in ("<PAD>", "<UNK>"))

    @property
    def vocab_size(self):
        return len(self.itos)

    def state_dict(self):
        return {"kind": "char", "itos": self.itos}


class BPETokenizer:
    """Byte-level BPE learned from the training split; no pretrained assets required."""
    kind = "bpe"
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.token_to_id("<PAD>")
        self.unk_id = tokenizer.token_to_id("<UNK>")
        self.eos_token_id = tokenizer.token_to_id(END_TOKEN)
        if self.pad_id is None or self.unk_id is None:
            raise ValueError("BPE tokenizer is missing required PAD/UNK tokens.")

    @classmethod
    def train(cls, texts, vocab_size):
        tok = HFTokenizer(BPE(unk_token="<UNK>"))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=max(300, int(vocab_size)),
            min_frequency=2,
            special_tokens=["<PAD>", "<UNK>", END_TOKEN],
            initial_alphabet=ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    @classmethod
    def from_state(cls, state):
        return cls(HFTokenizer.from_str(state["json"]))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode([int(i) for i in ids], skip_special_tokens=False)

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size(with_added_tokens=True)

    def state_dict(self):
        return {"kind": "bpe", "json": self.tokenizer.to_str()}


def tokenizer_from_state(state):
    if state.get("kind") == "bpe" and TOKENIZERS_AVAILABLE:
        return BPETokenizer.from_state(state)
    if state.get("kind") == "char":
        tok = CharTokenizer([])
        tok.itos = list(state["itos"])
        tok.stoi = {s: i for i, s in enumerate(tok.itos)}
        tok.pad_id, tok.unk_id, tok.eos_token_id = tok.stoi["<PAD>"], tok.stoi["<UNK>"], None
        return tok
    raise ValueError("Checkpoint tokenizer cannot be loaded with installed dependencies.")


def make_tokenizer(training_pairs, checkpoint_obj=None, extra_texts=None):
    if checkpoint_obj is not None and checkpoint_obj.get("tokenizer_state"):
        tok = tokenizer_from_state(checkpoint_obj["tokenizer_state"])
        print(f"Loaded tokenizer from resume checkpoint: {tok.kind}, vocab={tok.vocab_size:,}")
        return tok

    tokenizer_texts = [SYSTEM_PREFIX + u + ASSISTANT_PREFIX + a + END_MARKER for u, a in training_pairs]
    if extra_texts:
        tokenizer_texts.extend(text for text in extra_texts if isinstance(text, str) and text.strip())
    if AUTO_SUBWORD_TOKENIZER and TOKENIZERS_AVAILABLE:
        try:
            tok = BPETokenizer.train(tokenizer_texts, BPE_VOCAB_SIZE)
            print(f"Tokenizer: learned byte-level BPE | vocabulary={tok.vocab_size:,}")
            return tok
        except Exception as exc:
            print(f"WARNING: BPE tokenizer training failed ({type(exc).__name__}: {exc}); using character tokenizer.")
    elif AUTO_SUBWORD_TOKENIZER and not TOKENIZERS_AVAILABLE:
        print("NOTE: optional 'tokenizers' package is unavailable; using the original character tokenizer.")
        print("For better token efficiency in a notebook or Python environment, install the optional package: pip install tokenizers")
    tok = CharTokenizer(tokenizer_texts)
    print(f"Tokenizer: character fallback | vocabulary={tok.vocab_size:,}")
    return tok

