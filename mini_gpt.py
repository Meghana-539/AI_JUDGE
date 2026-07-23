"""
mini_gpt.py — FIXED: Proper Causal Decoder LLM
===============================================
Key fix: Uses causal mask so each token can only
attend to PREVIOUS tokens (like real GPT).
Previous version used encoder = saw all tokens = bad generation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadCausalAttention(nn.Module):
    """Self-attention with causal (autoregressive) mask."""

    def __init__(self, embed_dim, heads, dropout=0.1):
        super().__init__()
        assert embed_dim % heads == 0
        self.heads     = heads
        self.head_dim  = embed_dim // heads
        self.scale     = math.sqrt(self.head_dim)

        self.qkv  = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]           # (B, heads, T, head_dim)

        # Scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) / self.scale  # (B, heads, T, T)

        # Causal mask — token i cannot attend to token j > i
        mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)
        att  = att.masked_fill(mask == 0, float('-inf'))
        att  = F.softmax(att, dim=-1)
        att  = self.drop(att)

        out = att @ v                                 # (B, heads, T, head_dim)
        out = out.transpose(1, 2).reshape(B, T, C)   # (B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Single GPT-style transformer block."""

    def __init__(self, embed_dim, heads, dropout=0.1):
        super().__init__()
        self.ln1  = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadCausalAttention(embed_dim, heads, dropout)
        self.ln2  = nn.LayerNorm(embed_dim)
        self.ffn  = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual + attention
        x = x + self.ffn(self.ln2(x))    # residual + feedforward
        return x


class MiniGPT(nn.Module):
    """
    Causal Decoder LLM (GPT-style) built from scratch.

    Architecture:
        Token Embedding + Positional Embedding
        → N x TransformerBlock (with causal self-attention)
        → LayerNorm
        → Linear head → vocab logits
    """

    def __init__(self, vocab_size, embed_dim=256, heads=8, layers=4, max_len=128, dropout=0.1):
        super().__init__()
        self.max_len   = max_len
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.position  = nn.Embedding(max_len, embed_dim)
        self.drop      = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, heads, dropout)
            for _ in range(layers)
        ])

        self.ln_final = nn.LayerNorm(embed_dim)
        self.fc       = nn.Linear(embed_dim, vocab_size, bias=False)

        # Weight tying — share embedding and output weights (standard GPT trick)
        self.fc.weight = self.embedding.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        B, T = x.shape
        assert T <= self.max_len, f"Sequence length {T} exceeds max_len {self.max_len}"

        positions = torch.arange(T, device=x.device).unsqueeze(0)  # (1, T)

        # Token + positional embeddings
        tok_emb = self.embedding(x)       # (B, T, embed_dim)
        pos_emb = self.position(positions) # (1, T, embed_dim)
        x = self.drop(tok_emb + pos_emb)

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)
        logits = self.fc(x)               # (B, T, vocab_size)
        return logits


if __name__ == "__main__":
    # Quick test
    model = MiniGPT(vocab_size=5000, embed_dim=256, heads=8, layers=4, max_len=128)
    x = torch.randint(0, 5000, (2, 64))   # batch=2, seq_len=64
    out = model(x)
    print(f"Input  shape : {x.shape}")
    print(f"Output shape : {out.shape}")   # should be (2, 64, 5000)
    total = sum(p.numel() for p in model.parameters())
    print(f"Total params : {total:,}")     # ~8-10M parameters
    print("MiniGPT (Causal Decoder) ✓")