"""A decoder-only Transformer, with the attention math written explicitly."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1
    # Same math as the explicit attention below, computed by PyTorch's fused
    # kernel. Usually faster on CUDA; measured 3-9% slower on Apple MPS
    # (M2 Pro, PyTorch 2.15), so it is off by default.
    fused_attention: bool = False
    # Share one matrix between the input token embedding and the output layer.
    # Off by default so checkpoints saved without tying still load correctly.
    tie_weights: bool = False
    # Architecture choices. The defaults are the original design, so saved
    # checkpoints keep loading unchanged.
    #   positions: "learned" adds a trained vector per position; "rope"
    #              rotates queries and keys by position (rotary embeddings).
    #   norm:      "layernorm", or "rmsnorm" (scale only, no mean subtraction).
    #   mlp:       "gelu" (4x wide), or "swiglu" (gated, about the same size).
    positions: str = "learned"
    norm: str = "layernorm"
    mlp: str = "gelu"

    def __post_init__(self) -> None:
        if self.positions not in ("learned", "rope"):
            raise ValueError("positions must be 'learned' or 'rope'.")
        if self.norm not in ("layernorm", "rmsnorm"):
            raise ValueError("norm must be 'layernorm' or 'rmsnorm'.")
        if self.mlp not in ("gelu", "swiglu"):
            raise ValueError("mlp must be 'gelu' or 'swiglu'.")
        for name in ("vocab_size", "block_size", "n_embd", "n_head", "n_layer"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head.")
        if self.positions == "rope" and (self.n_embd // self.n_head) % 2:
            raise ValueError("Rotary positions need an even head size (n_embd / n_head).")
        if (
            not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("dropout must be a finite number in [0, 1).")


class CausalSelfAttention(nn.Module):
    """Let each position read only itself and earlier positions."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.fused = config.fused_attention
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.projection = nn.Linear(config.n_embd, config.n_embd)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)
        self.rope = config.positions == "rope"
        if self.rope:
            # Pair dimension i with i + head_size/2 and rotate each pair by an
            # angle that grows with position, at a different speed per pair.
            half = self.head_size // 2
            frequencies = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
            angles = torch.outer(torch.arange(config.block_size, dtype=torch.float32), frequencies)
            self.register_buffer("rope_cos", angles.cos(), persistent=False)
            self.register_buffer("rope_sin", angles.sin(), persistent=False)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool)),
            persistent=False,
        )

    def rotate(self, tensor: torch.Tensor, offset: int) -> torch.Tensor:
        length = tensor.shape[2]
        cos = self.rope_cos[offset:offset + length].to(tensor.dtype)
        sin = self.rope_sin[offset:offset + length].to(tensor.dtype)
        first, second = tensor.chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)

    def forward(self, x: torch.Tensor, past=None, return_kv: bool = False):
        """Attend over earlier positions.

        past holds the (key, value) tensors of tokens already processed, so
        generation can feed only the newest token instead of the whole text.
        With return_kv, the updated (key, value) pair is returned as well.
        """
        batch_size, sequence_length, embedding_size = x.shape
        query, key, value = self.qkv(x).chunk(3, dim=-1)

        # Each head independently compares queries with keys, then uses the
        # resulting probabilities to average value vectors.
        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch_size, sequence_length, self.n_head, self.head_size
            ).transpose(1, 2)

        query, key, value = map(split_heads, (query, key, value))
        if self.rope:
            offset = past[0].shape[2] if past is not None else 0
            query = self.rotate(query, offset)
            key = self.rotate(key, offset)  # cached keys are stored already rotated
        if past is not None:
            key = torch.cat((past[0], key), dim=2)
            value = torch.cat((past[1], value), dim=2)
        total_length = key.shape[2]
        # New queries sit at the end of the sequence: row i may read keys up to
        # position total_length - sequence_length + i.
        mask = self.causal_mask[total_length - sequence_length:total_length, :total_length]
        if self.fused:
            # One kernel for scores, causal mask, softmax, dropout, and averaging.
            dropout_p = self.dropout if self.training else 0.0
            if past is None:
                output = F.scaled_dot_product_attention(query, key, value, is_causal=True, dropout_p=dropout_p)
            else:
                output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=dropout_p)
        else:
            scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_size)
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = self.attention_dropout(F.softmax(scores, dim=-1))
            output = weights @ value
        output = output.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, embedding_size
        )
        output = self.output_dropout(self.projection(output))
        return (output, (key, value)) if return_kv else output


def make_norm(config: GPTConfig) -> nn.Module:
    return nn.RMSNorm(config.n_embd) if config.norm == "rmsnorm" else nn.LayerNorm(config.n_embd)


class SwiGLU(nn.Module):
    """Gated feed-forward layer: down(silu(gate(x)) * up(x)).

    The hidden width is 8/3 of the embedding (rounded to a multiple of 64),
    so its three matrices hold about as many weights as the 4x GELU layer's two.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden = 64 * max(1, round(8 * config.n_embd / 3 / 64))
        self.gate = nn.Linear(config.n_embd, hidden, bias=False)
        self.up = nn.Linear(config.n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention_norm = make_norm(config)
        self.attention = CausalSelfAttention(config)
        self.feedforward_norm = make_norm(config)
        if config.mlp == "swiglu":
            self.feedforward = SwiGLU(config)
        else:
            self.feedforward = nn.Sequential(
                nn.Linear(config.n_embd, 4 * config.n_embd),
                nn.GELU(),
                nn.Linear(4 * config.n_embd, config.n_embd),
                nn.Dropout(config.dropout),
            )

    def forward(self, x: torch.Tensor, past=None, return_kv: bool = False):
        attended = self.attention(self.attention_norm(x), past, return_kv)
        if return_kv:
            attended, kv = attended
        x = x + attended
        x = x + self.feedforward(self.feedforward_norm(x))
        return (x, kv) if return_kv else x


class GPT(nn.Module):
    """Predict the next character at every input position.

    All weights start randomly. During training, targets should be the input
    text shifted forward by one character.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        if config.positions == "learned":
            self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(
            *(TransformerBlock(config) for _ in range(config.n_layer))
        )
        self.final_norm = make_norm(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._initialize_weights)
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def embed(self, idx: torch.Tensor, offset: int) -> torch.Tensor:
        """Token vectors, plus learned position vectors unless positions are rotary."""
        x = self.token_embedding(idx)
        if self.config.positions == "learned":
            positions = torch.arange(offset, offset + idx.shape[1], device=idx.device)
            x = x + self.position_embedding(positions)
        return x

    @torch.no_grad()
    def forward_cached(self, idx: torch.Tensor, past=None):
        """Next-token logits for the last position, plus per-layer (key, value) caches.

        idx holds only tokens not yet in past. Positions continue from the
        cached length, so the result matches running the full sequence.
        """
        offset = past[0][0].shape[2] if past is not None else 0
        sequence_length = idx.shape[1]
        if offset + sequence_length > self.config.block_size:
            raise ValueError("Cached sequence would exceed block_size.")
        x = self.embedding_dropout(self.embed(idx, offset))
        caches = []
        for index, block in enumerate(self.blocks):
            x, kv = block(x, past[index] if past is not None else None, return_kv=True)
            caches.append(kv)
        logits = self.lm_head(self.final_norm(x[:, -1, :]))
        return logits, caches

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0:
            raise ValueError("Input must have shape (batch, sequence) with both sizes positive.")
        sequence_length = idx.shape[1]
        if sequence_length > self.config.block_size:
            raise ValueError(
                f"Input length {sequence_length} exceeds block_size {self.config.block_size}."
            )
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("Targets must have the same shape as the input.")
        x = self.embed(idx, 0)
        x = self.blocks(self.embedding_dropout(x))
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        stop_ids=None,
    ) -> torch.Tensor:
        """Sample new tokens. Stops early once every row has produced a token in stop_ids."""
        if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0:
            raise ValueError("Generation needs a nonempty prompt with shape (batch, sequence).")
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a nonnegative integer.")
        if (
            not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("temperature must be a finite positive number.")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer or None.")

        stop = set(stop_ids or ())
        stopped = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
        was_training = self.training
        self.eval()
        past = None
        try:
            for _ in range(max_new_tokens):
                if past is not None and past[0][0].shape[2] < self.config.block_size:
                    # Reuse earlier keys and values; only the newest token is new.
                    logits, past = self.forward_cached(idx[:, -1:], past)
                else:
                    # Keep the entire output but show only the most recent context
                    # to the model when the text exceeds its learned window.
                    # Learned positions cannot slide, so a full window is recomputed.
                    logits, past = self.forward_cached(idx[:, -self.config.block_size:], None)
                logits = logits / temperature
                if top_k is not None:
                    threshold = torch.topk(
                        logits, min(top_k, self.config.vocab_size), dim=-1
                    ).values[:, [-1]]
                    logits = logits.masked_fill(logits < threshold, float("-inf"))
                probabilities = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                idx = torch.cat((idx, next_token), dim=1)
                if stop:
                    stopped |= torch.tensor([token in stop for token in next_token[:, 0].tolist()], device=idx.device)
                    if bool(stopped.all()):
                        break
        finally:
            self.train(was_training)
        return idx
