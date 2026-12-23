# ----------------------------- Architecture ---------------------------------
@dataclass
class Config:
    vocab_size: int
    block_size: int = BLOCK_SIZE
    d_model: int = D_MODEL
    n_heads: int = N_HEADS
    n_kv_heads: int = N_KV_HEADS
    n_layers: int = N_LAYERS
    dropout: float = DROPOUT
    rope_base: float = 10000.0
    rope_scale: float = 1.0
    qk_norm: bool = True
    residual_scale: bool = True
    sliding_window: int = 0
    use_moe: bool = False
    num_experts: int = 4
    moe_every: int = 2
    activation_checkpointing: bool = (AUTO_ACTIVATION_CHECKPOINTING and DEVICE == "cuda" and GPU_AVAILABLE_VRAM_GIB <= 20.0)

    def validate(self):
        if self.vocab_size < 4:
            raise ValueError("Vocabulary size is implausibly small.")
        if self.block_size < 16:
            raise ValueError("BLOCK_SIZE must be at least 16.")
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0:
            raise ValueError("Model dimensions and layer count must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("D_MODEL must be divisible by N_HEADS.")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("N_HEADS must be divisible by N_KV_HEADS.")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("Head dimension must be even for RoPE.")


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        z = x.float()
        z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return z.to(x.dtype) * self.weight


def apply_rope(q, k, base=10000.0, scale=1.0, position_offset=0):
    head_dim = q.size(-1)
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires an even head dimension.")
    t = q.size(-2)
    device = q.device
    positions = torch.arange(position_offset, position_offset + t, device=device, dtype=torch.float32)
    positions = positions / max(float(scale), 1e-6)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = torch.outer(positions, inv_freq)
    cos = angles.cos()[None, None, :, :].to(q.dtype)
    sin = angles.sin()[None, None, :, :].to(q.dtype)

    def rotate(x):
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return rotate(q), rotate(k)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.groups = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        assert self.head_dim % 2 == 0
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        self.dropout, self.rope_base = cfg.dropout, cfg.rope_base
        self.rope_scale = cfg.rope_scale
        self.sliding_window = cfg.sliding_window

    def forward(self, x, past_kv=None, use_cache=False, position_offset=0):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, k, self.rope_base, self.rope_scale, position_offset=position_offset)
        past_len = 0 if past_kv is None else int(past_kv[0].shape[-2])
        if past_kv is not None:
            # Cache uses compact KV heads; expansion to query heads is transient.
            k = torch.cat((past_kv[0], k), dim=-2)
            v = torch.cat((past_kv[1], v), dim=-2)
        present = (k, v) if use_cache else None
        k_for_attn = k.repeat_interleave(self.groups, dim=1)
        v_for_attn = v.repeat_interleave(self.groups, dim=1)
        total_k = k_for_attn.size(-2)
        attn_mask = None
        is_causal = (past_kv is None)
        if self.sliding_window:
            q_positions = torch.arange(position_offset, position_offset + T, device=x.device)[:, None]
            k_positions = torch.arange(total_k, device=x.device)[None, :]
            attn_mask = (k_positions <= q_positions) & (k_positions > q_positions - self.sliding_window)
            is_causal = False
        elif past_kv is not None and T > 1:
            # PyTorch's is_causal mask is top-left aligned for non-square Q/K;
            # explicit absolute-position masking handles cached multi-token chunks.
            q_positions = torch.arange(past_len, past_len + T, device=x.device)[:, None]
            k_positions = torch.arange(total_k, device=x.device)[None, :]
            attn_mask = k_positions <= q_positions
            is_causal = False
        out = F.scaled_dot_product_attention(
            q, k_for_attn, v_for_attn, attn_mask=attn_mask, is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        projected = self.o_proj(out)
        if use_cache:
            return projected, present
        return projected


class SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = ((int(8 * dim / 3) + 31) // 32) * 32
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoE(nn.Module):
    """Simple top-1 token-routed MoE; experimental and disabled by default."""
    def __init__(self, dim, num_experts):
        super().__init__()
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(dim) for _ in range(num_experts)])
        self.num_experts = num_experts

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probs = F.softmax(self.router(flat).float(), dim=-1)
        choice = probs.argmax(dim=-1)
        weights = probs.gather(1, choice[:, None]).to(flat.dtype)
        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            mask = choice == expert_id
            if mask.any():
                output[mask] = expert(flat[mask]) * weights[mask]
        return output.view(shape)


class TransformerBlock(nn.Module):
    def __init__(self, cfg, layer_index):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = GroupedQueryAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        use_moe = cfg.use_moe and ((layer_index + 1) % max(1, cfg.moe_every) == 0)
        self.mlp = SparseMoE(cfg.d_model, cfg.num_experts) if use_moe else SwiGLU(cfg.d_model)
        self.branch_scale = (1.0 / math.sqrt(2.0 * cfg.n_layers)) if cfg.residual_scale else 1.0

    def forward(self, x, past_kv=None, use_cache=False, position_offset=0):
        if use_cache:
            attn_out, present = self.attn(
                self.attn_norm(x), past_kv=past_kv, use_cache=True, position_offset=position_offset
            )
        else:
            attn_out = self.attn(self.attn_norm(x))
            present = None
        x = x + self.branch_scale * attn_out
        x = x + self.branch_scale * self.mlp(self.mlp_norm(x))
        return (x, present) if use_cache else x


class HyperArcV1(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*[TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)
        for module in self.modules():
            if isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, past_key_values=None, use_cache=False):
        x = self.drop(self.token_emb(idx))
        if past_key_values is not None:
            if len(past_key_values) != len(self.blocks):
                raise ValueError("past_key_values must contain one cache tuple per Transformer block.")
            position_offset = int(past_key_values[0][0].shape[-2])
        else:
            position_offset = 0
        next_cache = [] if use_cache else None
        checkpoint_enabled = self.cfg.activation_checkpointing and self.training and torch.is_grad_enabled() and not use_cache and past_key_values is None
        for layer_index, block in enumerate(self.blocks):
            if checkpoint_enabled:
                from torch.utils.checkpoint import checkpoint as activation_checkpoint
                x = activation_checkpoint(block, x, use_reentrant=False)
            elif use_cache:
                past = past_key_values[layer_index] if past_key_values is not None else None
                x, present = block(x, past_kv=past, use_cache=True, position_offset=position_offset)
                next_cache.append(present)
            else:
                x = block(x)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
        if use_cache:
            return logits, loss, tuple(next_cache)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=240, temperature=0.4, top_k=20,
                 top_p=0.90, repetition_penalty=1.05, eos_token_id=None, pad_token_id=None,
                 use_cache=USE_KV_CACHE, generation_timeout_seconds=None):
        self.eval()
        generation_started = time.monotonic()
        temperature = float(temperature)
        greedy = temperature <= 0.0
        temperature = max(temperature, 1e-4)
        top_p = min(max(float(top_p), 0.0), 1.0)
        idx = idx[:, -self.cfg.block_size:]
        cache = None
        if use_cache:
            with autocast_context():
                logits, _, cache = self(idx, use_cache=True)
        else:
            with autocast_context():
                logits, _ = self(idx)
        logits = logits[:, -1, :].float()
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(int(max_new_tokens)):
            if generation_timeout_seconds is not None and (time.monotonic() - generation_started) >= max(0.01, float(generation_timeout_seconds)):
                break
            active_before = ~finished
            step_logits = logits.clone()
            if pad_token_id is not None and 0 <= int(pad_token_id) < step_logits.size(-1):
                step_logits[:, int(pad_token_id)] = -float("inf")
            if repetition_penalty and repetition_penalty != 1.0:
                for row in range(idx.size(0)):
                    if bool(finished[row]):
                        continue
                    seen_tokens = set(int(t) for t in idx[row].tolist())
                    if pad_token_id is not None:
                        seen_tokens.discard(int(pad_token_id))
                    for token_id in seen_tokens:
                        if 0 <= token_id < step_logits.size(-1):
                            if step_logits[row, token_id] < 0:
                                step_logits[row, token_id] *= repetition_penalty
                            else:
                                step_logits[row, token_id] /= repetition_penalty
            step_logits = step_logits / temperature
            if top_k and 0 < top_k < step_logits.size(-1):
                values, _ = torch.topk(step_logits, top_k)
                step_logits[step_logits < values[:, -1:]] = -float("inf")
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(step_logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove_sorted = cumulative > top_p
                remove_sorted[..., 1:] = remove_sorted[..., :-1].clone()
                remove_sorted[..., 0] = False
                remove = torch.zeros_like(remove_sorted).scatter(1, sorted_indices, remove_sorted)
                step_logits = step_logits.masked_fill(remove, -float("inf"))
            if greedy:
                next_id = torch.argmax(step_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(step_logits, dim=-1)
                bad_rows = ~torch.isfinite(probs).all(dim=-1)
                if bool(bad_rows.any()):
                    probs[bad_rows] = F.softmax(logits[bad_rows] / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            if eos_token_id is not None:
                if bool(finished.any()):
                    replacement_id = int(pad_token_id) if pad_token_id is not None else int(eos_token_id)
                    next_id[finished] = replacement_id
                just_finished = next_id.squeeze(-1).eq(int(eos_token_id)) & active_before
                finished = finished | just_finished
            idx = torch.cat((idx, next_id), dim=1)
            if eos_token_id is not None and bool(finished.all()):
                break
            if use_cache:
                cache_len = int(cache[0][0].shape[-2]) if cache else 0
                if cache_len < self.cfg.block_size:
                    with_cache_input = next_id
                    with autocast_context():
                        logits, _, cache = self(with_cache_input, past_key_values=cache, use_cache=True)
                else:
                    # Preserve the model's exact context-window semantics by rebuilding
                    # the cache after the window slides; RoPE positions restart at zero.
                    context = idx[:, -self.cfg.block_size:]
                    with autocast_context():
                        logits, _, cache = self(context, use_cache=True)
                logits = logits[:, -1, :].float()
            else:
                context = idx[:, -self.cfg.block_size:]
                with autocast_context():
                    logits, _ = self(context)
                logits = logits[:, -1, :].float()
        return idx

