
"""Custom Transformer with Pointer-Generator mechanism."""

import math
import torch

from torch import nn

from src.transformer.model import AeroTransformer


class PointerTransformer(AeroTransformer):

    def __init__(self, **config):

        super().__init__(**config)

        d = self.embedding.embedding_dim

        self.copy_query = nn.Linear(
            d, d, bias=False
        )

        self.copy_key = nn.Linear(
            d, d, bias=False
        )

        self.generation_gate = nn.Linear(
            d * 2, 1
        )

        self.copy_scale = math.sqrt(d)

    def decode(
        self,
        tgt,
        memory,
        src_pad,
        src
    ):

        tgt_pad = tgt.eq(self.pad_id)

        h = self.embed(
            tgt,
            self.tgt_pos
        )

        for layer in self.decoders:

            h = layer(
                h,
                memory,
                src_pad,
                tgt_pad
            )

        # 1. Vocabulary distribution.

        vocab_logits = self.output(h)

        p_vocab = torch.softmax(
            vocab_logits,
            dim=-1
        )

        # 2. Copy attention.

        q = self.copy_query(h)

        k = self.copy_key(memory)

        scores = (
            q @ k.transpose(-2, -1)
            / self.copy_scale
        )

        # Prevent copying special tokens.
        # PAD=0, BOS=1, EOS=2, UNK=3.

        valid = src.ge(4) & ~src_pad

        if not valid.any(dim=1).all():

            raise ValueError(
                "Source has no copyable tokens."
            )

        scores = scores.masked_fill(
            ~valid[:, None, :],
            float("-inf")
        )

        attention = torch.softmax(
            scores,
            dim=-1
        )

        # 3. Convert attention over source
        # positions into vocabulary probabilities.

        source_ids = src[:, None, :].expand(
            -1,
            h.size(1),
            -1
        )

        if attention.device.type == "privateuseone":

            source_one_hot = torch.nn.functional.one_hot(
                src.cpu().long(),
                num_classes=p_vocab.size(-1)
            ).to(
                device=attention.device,
                dtype=attention.dtype
            )

            p_copy = torch.bmm(
                attention,
                source_one_hot
            )

        else:

            p_copy = torch.zeros_like(
                p_vocab
            ).scatter_add(
                -1,
                source_ids,
                attention
            )

        # 4. Compute generation gate.

        context_vector = attention @ memory

        gate_input = torch.cat(
            [h, context_vector],
            dim=-1
        )

        p_gen = torch.sigmoid(
            self.generation_gate(gate_input)
        )

        # 5. Final mixture distribution.

        probabilities = (
            p_gen * p_vocab
            + (1.0 - p_gen) * p_copy
        )

        return probabilities.clamp_min(
            1e-12
        ).log()

    def forward(self, src, tgt):

        memory, src_pad = self.encode(src)

        return self.decode(
            tgt,
            memory,
            src_pad,
            src
        )
