"""The tiny decoder-only Transformer.

This module builds a minimal GPT-style language model from the ground up:

  - token embeddings
  - positional embeddings
  - causal single-head self-attention
  - residual connections
  - layer normalization
  - feed-forward network
  - a final linear projection to vocabulary logits

Everything is small enough to read in one sitting.
"""

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from toy_llm.config import Config
from toy_llm.vocab import DEFAULT_VOCAB, Vocab


class SingleHeadSelfAttention(nn.Module):
    """One causal self-attention head.

    Shapes:
        input  x:   ``[B, T, C]``
        output out: ``[B, T, C]``

    where ``B`` = batch size, ``T`` = sequence length, ``C`` = embedding width.
    """

    def __init__(self, n_embd: int, block_size: int, dropout: float):
        super().__init__()

        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)

        self.dropout = nn.Dropout(dropout)

        # Lower-triangular causal mask: token i may only attend to tokens <= i.
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
        )

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape

        q = self.query(x)     # [B, T, C]
        k = self.key(x)       # [B, T, C]
        v = self.value(x)     # [B, T, C]

        # Raw attention scores: [B, T, C] @ [B, C, T] -> [B, T, T]
        scores = q @ k.transpose(-2, -1)

        # Scale by sqrt(C), which keeps dot products numerically stable.
        scores = scores / math.sqrt(C)

        # Apply the causal mask so positions cannot attend to the future.
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # Convert raw scores into attention probabilities.
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # Weighted sum of value vectors: [B, T, T] @ [B, T, C] -> [B, T, C]
        out = weights @ v

        if return_weights:
            return out, weights

        return out


class FeedForward(nn.Module):
    """Per-token MLP.

    Attention mixes information across positions; the FFN then transforms each
    position's vector independently.
    """

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """One minimal, pre-norm decoder-only Transformer block::

        x = x + self_attention(layer_norm(x))
        x = x + feed_forward(layer_norm(x))
    """

    def __init__(self, n_embd: int, block_size: int, dropout: float):
        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = SingleHeadSelfAttention(n_embd, block_size, dropout)

        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyLLM(nn.Module):
    """A tiny decoder-only language model.

    The model carries a reference to its :class:`~toy_llm.vocab.Vocab` so the
    text-level helpers (:meth:`generate`, :meth:`next_token_probs`,
    :meth:`first_block_attention_matrix`) can encode prompts and decode results.
    """

    def __init__(self, cfg: Config, vocab: Vocab = DEFAULT_VOCAB):
        super().__init__()

        if len(vocab) != cfg.vocab_size:
            raise ValueError(
                f"cfg.vocab_size ({cfg.vocab_size}) does not match the "
                f"vocabulary length ({len(vocab)})."
            )

        self.cfg = cfg
        self.vocab = vocab

        # Token embedding: token id -> n_embd-dimensional vector.
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)

        # Positional embedding: position id -> n_embd-dimensional vector.
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)

        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.n_embd, cfg.block_size, cfg.dropout)
            for _ in range(cfg.n_blocks)
        ])

        self.ln_f = nn.LayerNorm(cfg.n_embd)

        # Final linear projection: n_embd-dimensional vector -> vocab logits.
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run the model.

        Args:
            idx: ``[B, T]`` token ids.
            targets: optional ``[B, T]`` next-token ids for computing loss.

        Returns:
            ``(logits, loss)`` where ``logits`` is ``[B, T, vocab_size]`` and
            ``loss`` is a scalar tensor (or ``None`` when no targets are given).
        """
        B, T = idx.shape

        if T > self.cfg.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block size {self.cfg.block_size}"
            )

        tok_emb = self.token_embedding(idx)  # [B, T, C]

        pos_ids = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding(pos_ids)  # [T, C]

        x = tok_emb + pos_emb  # [B, T, C]

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)  # [B, T, vocab_size]

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(
                logits.reshape(B * T, V),
                targets.reshape(B * T),
            )

        return logits, loss

    @torch.no_grad()
    def next_token_probs(
        self,
        prompt: str,
        top_k: int = 10,
        device: Optional[torch.device] = None,
    ) -> List[Tuple[str, float]]:
        """Return the top-k ``(word, probability)`` pairs for the next token."""
        self.eval()

        if device is None:
            device = next(self.parameters()).device

        ids = self.vocab.encode(prompt)[-self.cfg.block_size:]
        x = torch.tensor([ids], dtype=torch.long, device=device)

        logits, _ = self(x)
        next_logits = logits[0, -1, :]
        probs = F.softmax(next_logits, dim=-1)

        values, indices = torch.topk(probs, k=top_k)

        return [
            (self.vocab.itos[int(idx)], float(prob))
            for prob, idx in zip(values, indices)
        ]

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 6,
        temperature: float = 0.8,
        sample: bool = True,
        device: Optional[torch.device] = None,
        generator: Optional[torch.Generator] = None,
    ) -> str:
        """Generate text from a prompt.

        ``sample=True`` draws from the temperature-scaled distribution;
        ``sample=False`` uses greedy argmax decoding.
        """
        self.eval()

        if device is None:
            device = next(self.parameters()).device

        ids = self.vocab.encode(prompt)

        for _ in range(max_new_tokens):
            context = ids[-self.cfg.block_size:]
            x = torch.tensor([context], dtype=torch.long, device=device)

            logits, _ = self(x)
            next_logits = logits[0, -1, :] / temperature
            probs = F.softmax(next_logits, dim=-1)

            if sample:
                next_id = int(torch.multinomial(probs, num_samples=1, generator=generator))
            else:
                next_id = int(torch.argmax(probs))

            ids.append(next_id)

        return self.vocab.decode(ids)

    @torch.no_grad()
    def first_block_attention_matrix(
        self,
        prompt: str,
        device: Optional[torch.device] = None,
    ) -> Tuple[List[str], torch.Tensor]:
        """Inspect the first block's attention matrix for one prompt.

        Returns:
            ``(words, weights)`` where ``words`` are the input words and
            ``weights`` is the ``[T, T]`` attention matrix (on the CPU).
        """
        self.eval()

        if device is None:
            device = next(self.parameters()).device

        ids = self.vocab.encode(prompt)[-self.cfg.block_size:]
        words = [self.vocab.itos[i] for i in ids]

        idx = torch.tensor([ids], dtype=torch.long, device=device)
        B, T = idx.shape

        tok_emb = self.token_embedding(idx)
        pos_ids = torch.arange(T, device=device)
        pos_emb = self.position_embedding(pos_ids)

        x = tok_emb + pos_emb

        first_block = self.blocks[0]

        # This matches the block's pre-norm attention input.
        attn_input = first_block.ln1(x)
        _, weights = first_block.attn(attn_input, return_weights=True)

        # weights shape: [B, T, T]
        return words, weights[0].cpu()
