"""
Bini v1 — GQA + QK-norm + RoPE + KV-cache.
Режимы: обучение/префилл (s>1, past=None) и декод (s==1, past!=None).
Chunked prefill (s>1 и past!=None) не поддерживается — явная ошибка вместо тихой порчи.
"""
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        # вес кастуем в dtype активаций: выход остаётся bf16, а не fp32 (экономия памяти)
        return self.weight.to(dtype) * xf.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len = max_seq_len
        self._cached_len = 0
        self._cos_cached = None
        self._sin_cached = None

    def forward(self, x, seq_len: int, offset: int = 0):
        needed = offset + seq_len
        if (
            self._cos_cached is None
            or needed > self._cached_len
            or self._cos_cached.device != x.device
        ):
            new_len = max(needed, self._cached_len * 2, 256)
            t = torch.arange(new_len, device=x.device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq.to(x.device))
            emb = torch.cat((freqs, freqs), dim=-1)
            self._cos_cached = emb.cos()
            self._sin_cached = emb.sin()
            self._cached_len = new_len
        cos = self._cos_cached[offset:needed].to(x.dtype)
        sin = self._sin_cached[offset:needed].to(x.dtype)
        return cos, sin


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def make_padding_mask(attention_mask: torch.Tensor, seq_len: int) -> torch.Tensor:
    """bool [b,1,s,s], True = attend."""
    dev = attention_mask.device
    causal = torch.tril(torch.ones(seq_len, seq_len, device=dev, dtype=torch.bool))
    pad = attention_mask.bool()[:, None, None, :]
    mask = causal[None, None, :, :] & pad
    # страховка: полностью замаскированная строка -> NaN в SDPA.
    # Добавляем self-attention (для реальных токенов он и так разрешён causal-маской).
    eye = torch.eye(seq_len, device=dev, dtype=torch.bool)[None, None]
    return mask | eye


class SequentialGQABlock(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, dropout=0.0):
        super().__init__()
        assert dim % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads

        _ver = tuple(int(x) for x in re.findall(r"\d+", torch.__version__)[:2])
        self._use_native_gqa = _ver >= (2, 5)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        hidden_dim = int(dim * 8 / 3)
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def _sdpa(self, q, k, v, **kw):
        if self._use_native_gqa:
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kw)
        return F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.n_rep, dim=1),
            v.repeat_interleave(self.n_rep, dim=1),
            **kw,
        )

    def forward(self, x, rope, attention_mask=None, past_kv=None):
        b, s, _ = x.shape
        if past_kv is not None and s > 1:
            raise ValueError("Chunked prefill (s>1 и past_kv) не поддерживается.")

        h = self.norm1(x)
        q = self.q_proj(h).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)

        past_len = 0 if past_kv is None else past_kv[0].shape[2]
        cos, sin = rope(q, s, offset=past_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            k_full = torch.cat([past_kv[0], k], dim=2)
            v_full = torch.cat([past_kv[1], v], dim=2)
        else:
            k_full, v_full = k, v
        present_kv = (k_full, v_full)

        if past_kv is not None:            # decode: s==1, маска не нужна
            attn_out = self._sdpa(q, k_full, v_full)
        elif attention_mask is not None:   # обучение с паддингом
            mask = make_padding_mask(attention_mask, s)
            attn_out = self._sdpa(q, k_full, v_full, attn_mask=mask)
        else:                              # претрейн / префилл без паддинга
            attn_out = self._sdpa(q, k_full, v_full, is_causal=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, s, -1)
        x = x + self.attn_dropout(self.o_proj(attn_out))
        h = self.norm2(x)
        ffn_out = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        x = x + self.resid_dropout(ffn_out)
        return x, present_kv


class BiniV1(nn.Module):
    def __init__(self, vocab_size=32000, dim=768, n_layers=15, n_heads=12,
                 n_kv_heads=4, max_seq_len=2048, dropout=0.0):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.gradient_checkpointing = False
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.rope = RotaryEmbedding(dim // n_heads, max_seq_len)
        self.layers = nn.ModuleList(
            [SequentialGQABlock(dim, n_heads, n_kv_heads, dropout) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight  # weight tying
        self._init_weights(n_layers)

    def _init_weights(self, n_layers):
        std = 0.02
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        for layer in self.layers:
            nn.init.normal_(layer.o_proj.weight, 0.0, std / math.sqrt(2 * n_layers))
            nn.init.normal_(layer.down_proj.weight, 0.0, std / math.sqrt(2 * n_layers))

    def set_gradient_checkpointing(self, enabled: bool = True):
        self.gradient_checkpointing = enabled

    def set_dropout(self, p: float):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = p

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.token_emb.weight.numel()
        return n

    def configure_optimizers(self, lr, weight_decay=0.1, betas=(0.9, 0.95), fused=True):
        """weight_decay только на матрицы; norm-веса и эмбеддинги — без decay."""
        decay, no_decay = [], []
        for _, p in self.named_parameters():   # tied-веса дедуплицируются автоматически
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        use_fused = fused and all(p.is_cuda for p in decay)
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=use_fused)

    def forward(self, idx, attention_mask=None, past_key_values=None, use_cache=False):
        x = self.token_emb(idx)
        present = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past = past_key_values[i] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training and not use_cache:
                x, kv = checkpoint(layer, x, self.rope, attention_mask, past,
                                   use_reentrant=False)
            else:
                x, kv = layer(x, self.rope, attention_mask, past)
            if use_cache:
                present.append(kv)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        return (logits, present) if use_cache else logits