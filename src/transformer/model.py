
"""AeroAssist Transformer implemented from scratch."""

import math
import torch

from torch import nn


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, heads, dropout):

        super().__init__()

        assert d_model % heads == 0

        self.heads = heads
        self.depth = d_model // heads

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)

        self.out = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def split(self, x):

        b, n, _ = x.shape

        return x.reshape(
            b, n, self.heads, self.depth
        ).transpose(1, 2)

    def forward(
        self,
        query,
        key,
        value,
        key_pad=None,
        causal=False
    ):

        q = self.split(self.q(query))
        k = self.split(self.k(key))
        v = self.split(self.v(value))

        scores = (
            q @ k.transpose(-2, -1)
            / math.sqrt(self.depth)
        )

        # Ignore padding tokens.

        if key_pad is not None:

            scores = scores.masked_fill(
                key_pad[:, None, None, :],
                float("-inf")
            )

        # Prevent access to future tokens.

        if causal:

            mask = torch.ones(
                scores.shape[-2:],
                device=scores.device,
                dtype=torch.bool
            ).triu(1)

            scores = scores.masked_fill(
                mask,
                float("-inf")
            )

        weights = self.dropout(
            torch.softmax(scores, dim=-1)
        )

        x = (weights @ v).transpose(
            1, 2
        ).contiguous()

        return self.out(x.flatten(2))


class EncoderBlock(nn.Module):

    def __init__(self, d, heads, ff, dropout):

        super().__init__()

        self.attn = MultiHeadAttention(
            d, heads, dropout
        )

        self.ff = nn.Sequential(
            nn.Linear(d, ff),
            nn.GELU(),
            nn.Linear(ff, d)
        )

        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad):

        x = self.norm1(
            x + self.drop(
                self.attn(x, x, x, pad)
            )
        )

        return self.norm2(
            x + self.drop(self.ff(x))
        )


class DecoderBlock(nn.Module):

    def __init__(self, d, heads, ff, dropout):

        super().__init__()

        self.self_attn = MultiHeadAttention(
            d, heads, dropout
        )

        self.cross_attn = MultiHeadAttention(
            d, heads, dropout
        )

        self.ff = nn.Sequential(
            nn.Linear(d, ff),
            nn.GELU(),
            nn.Linear(ff, d)
        )

        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)

        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x,
        memory,
        src_pad,
        tgt_pad
    ):

        # Masked Self-Attention.

        x = self.norm1(
            x + self.drop(
                self.self_attn(
                    x, x, x,
                    tgt_pad,
                    causal=True
                )
            )
        )

        # Cross-Attention with encoder output.

        x = self.norm2(
            x + self.drop(
                self.cross_attn(
                    x,
                    memory,
                    memory,
                    src_pad
                )
            )
        )

        return self.norm3(
            x + self.drop(self.ff(x))
        )


class AeroTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        pad_id=0,
        d=128,
        heads=4,
        ff=384,
        layers=2,
        dropout=0.1,
        max_src=512,
        max_tgt=128
    ):

        super().__init__()

        self.pad_id = pad_id

        self.embedding = nn.Embedding(
            vocab_size,
            d,
            padding_idx=pad_id
        )

        self.src_pos = nn.Embedding(
            max_src, d
        )

        self.tgt_pos = nn.Embedding(
            max_tgt, d
        )

        self.encoders = nn.ModuleList(
            EncoderBlock(d, heads, ff, dropout)
            for _ in range(layers)
        )

        self.decoders = nn.ModuleList(
            DecoderBlock(d, heads, ff, dropout)
            for _ in range(layers)
        )

        self.output = nn.Linear(
            d,
            vocab_size,
            bias=False
        )

        self.drop = nn.Dropout(dropout)

        self.scale = math.sqrt(d)

        # Random Xavier initialization.

        for p in self.parameters():

            if p.ndim > 1:

                nn.init.xavier_uniform_(p)

        with torch.no_grad():

            self.embedding.weight[pad_id].zero_()

    def embed(self, ids, positions):

        pos = torch.arange(
            ids.size(1),
            device=ids.device
        )

        return self.drop(
            self.embedding(ids) * self.scale
            + positions(pos)
        )

    def encode(self, src):

        pad = src.eq(self.pad_id)

        x = self.embed(src, self.src_pos)

        for layer in self.encoders:

            x = layer(x, pad)

        return x, pad

    def decode(self, tgt, memory, src_pad):

        pad = tgt.eq(self.pad_id)

        x = self.embed(tgt, self.tgt_pos)

        for layer in self.decoders:

            x = layer(
                x,
                memory,
                src_pad,
                pad
            )

        return self.output(x)

    def forward(self, src, tgt):

        memory, src_pad = self.encode(src)

        return self.decode(
            tgt,
            memory,
            src_pad
        )
