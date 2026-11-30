"""Reusable load-once inference engine for trained kenAI checkpoints."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import pickle
import threading
import time
from typing import Any

import torch

from .model import GPT, GPTConfig
from .runtime import choose_device, configure_threads
from .tokenizer import CharTokenizer

DEFAULT_CHECKPOINT = Path("runs/shakespeare/best.pt")
DEFAULT_MAX_NEW_TOKENS = 400
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_K = 40
DEFAULT_SEED = 1337
DEFAULT_DEVICE = "auto"
DEFAULT_THREADS = 4

_UNSET = object()


class CheckpointError(ValueError):
    """Raised when a checkpoint file is missing, invalid, or incompatible."""


class UnsupportedCharactersError(ValueError):
    """Raised when input text contains characters outside the model vocabulary."""

    def __init__(self, characters: list[str]) -> None:
        self.characters = list(characters)
        display = ", ".join(repr(char) for char in self.characters[:10])
        if len(self.characters) > 10:
            display += ", ..."
        super().__init__(
            f"Text contains characters outside the training vocabulary: {display}. "
            "Use characters present in your training text."
        )


@dataclass(frozen=True)
class GenerationDefaults:
    """Default generation settings exposed by the CLI and HTTP service."""

    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_k: int | None = DEFAULT_TOP_K
    seed: int = DEFAULT_SEED

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class GenerationRequest:
    """Validated parameters for a single text-completion request."""

    prompt: str = ""
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_k: int | None = DEFAULT_TOP_K
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str):
            raise ValueError("prompt must be a string.")
        if (
            not isinstance(self.max_new_tokens, int)
            or isinstance(self.max_new_tokens, bool)
            or self.max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a nonnegative integer.")
        if (
            not isinstance(self.temperature, (int, float))
            or isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be a finite positive number.")
        if self.top_k is not None and (
            not isinstance(self.top_k, int)
            or isinstance(self.top_k, bool)
            or self.top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer or None.")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer.")


@dataclass(frozen=True)
class ModelMetadata:
    """Public metadata about the loaded checkpoint and runtime device."""

    checkpoint_label: str
    step: int | None
    block_size: int
    vocab_size: int
    device: str
    num_parameters: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_label": self.checkpoint_label,
            "step": self.step,
            "device": self.device,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_label": self.checkpoint_label,
            "step": self.step,
            "block_size": self.block_size,
            "vocab_size": self.vocab_size,
            "device": self.device,
            "num_parameters": self.num_parameters,
        }


@dataclass(frozen=True)
class GenerationResult:
    """Structured result of one completion run."""

    prompt: str
    effective_prompt: str
    completion: str
    text: str
    generated_characters: int
    settings: GenerationRequest
    model: ModelMetadata
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "effective_prompt": self.effective_prompt,
            "completion": self.completion,
            "text": self.text,
            "generated_characters": self.generated_characters,
            "settings": {
                "max_new_tokens": self.settings.max_new_tokens,
                "temperature": float(self.settings.temperature),
                "top_k": self.settings.top_k,
                "seed": self.settings.seed,
            },
            "model": self.model.to_summary_dict(),
            "elapsed_seconds": round(self.elapsed_seconds, 6),
        }


def _checkpoint_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def _validate_checkpoint_payload(payload: Any) -> tuple[GPTConfig, CharTokenizer, Mapping[str, Any], int | None]:
    if not isinstance(payload, Mapping):
        raise CheckpointError("Checkpoint payload must be a mapping.")

    format_version = payload.get("format_version")
    if isinstance(format_version, bool) or format_version != 1:
        raise CheckpointError(
            f"Unsupported checkpoint format_version: {format_version!r}. Expected 1."
        )

    raw_config = payload.get("config")
    if not isinstance(raw_config, Mapping):
        raise CheckpointError("Checkpoint is missing a valid 'config' mapping.")
    try:
        config = GPTConfig(**raw_config)
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"Invalid model config in checkpoint: {exc}") from exc

    try:
        tokenizer = CharTokenizer.from_dict(payload.get("tokenizer"))
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"Invalid tokenizer in checkpoint: {exc}") from exc

    if tokenizer.vocab_size != config.vocab_size:
        raise CheckpointError(
            f"Checkpoint tokenizer vocabulary size ({tokenizer.vocab_size}) "
            f"does not match model vocab_size ({config.vocab_size})."
        )

    state_dict = payload.get("model")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise CheckpointError("Checkpoint is missing model weights.")
    if any(not isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise CheckpointError("Checkpoint model weights must contain tensors.")

    step = payload.get("step")
    if step is not None:
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise CheckpointError("Checkpoint step must be a nonnegative integer.")

    return config, tokenizer, state_dict, step


class InferenceEngine:
    """Hold one validated model and tokenizer in memory for repeated completions."""

    def __init__(
        self,
        model: GPT,
        tokenizer: CharTokenizer,
        metadata: ModelMetadata,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._metadata = metadata
        self._vocab_chars = set(tokenizer.chars)
        self._lock = threading.Lock()
        self.model.to(self._metadata.device).eval()

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path | str,
        *,
        device: str = DEFAULT_DEVICE,
        threads: int = DEFAULT_THREADS,
    ) -> "InferenceEngine":
        """Load, validate, and move a checkpoint to the selected device once."""
        configure_threads(threads)
        resolved_device = choose_device(device)
        path = Path(checkpoint_path)
        label = _checkpoint_label(path)
        if not path.is_file():
            raise CheckpointError(f"Checkpoint file not found: {label}")

        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except (
            OSError,
            RuntimeError,
            ValueError,
            EOFError,
            TypeError,
            KeyError,
            pickle.UnpicklingError,
        ) as exc:
            raise CheckpointError(
                f"Unable to load checkpoint '{label}': file is unreadable or damaged."
            ) from exc

        config, tokenizer, state_dict, step = _validate_checkpoint_payload(payload)
        model = GPT(config)
        try:
            model.load_state_dict(state_dict, strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise CheckpointError(
                f"Checkpoint weights in '{label}' are incompatible with the model configuration."
            ) from exc

        # Drop unneeded checkpoint entries (e.g. optimizer and RNG state) after loading.
        del payload, state_dict

        metadata = ModelMetadata(
            checkpoint_label=label,
            step=step,
            block_size=config.block_size,
            vocab_size=config.vocab_size,
            device=resolved_device,
            num_parameters=model.num_parameters(),
        )
        return cls(model=model, tokenizer=tokenizer, metadata=metadata)

    def _effective_prompt(self, prompt: str) -> str:
        if prompt:
            unknown = sorted(set(prompt) - self._vocab_chars)
            if unknown:
                raise UnsupportedCharactersError(unknown)
            return prompt
        return "\n" if "\n" in self._vocab_chars else self.tokenizer.chars[0]

    def generate(
        self,
        request: GenerationRequest | None = None,
        *,
        prompt: Any = _UNSET,
        max_new_tokens: Any = _UNSET,
        temperature: Any = _UNSET,
        top_k: Any = _UNSET,
        seed: Any = _UNSET,
    ) -> GenerationResult:
        """Generate a continuation for the requested prompt and sampling settings."""
        if request is None:
            request = GenerationRequest(
                prompt="" if prompt is _UNSET else prompt,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS if max_new_tokens is _UNSET else max_new_tokens,
                temperature=DEFAULT_TEMPERATURE if temperature is _UNSET else temperature,
                top_k=DEFAULT_TOP_K if top_k is _UNSET else top_k,
                seed=DEFAULT_SEED if seed is _UNSET else seed,
            )
        elif any(
            arg is not _UNSET
            for arg in (prompt, max_new_tokens, temperature, top_k, seed)
        ):
            raise ValueError("Pass either a GenerationRequest or keyword parameters, not both.")

        effective_prompt = self._effective_prompt(request.prompt)

        with self._lock:
            started = time.monotonic()
            prompt_ids = self.tokenizer.encode(effective_prompt)
            tokens = torch.tensor(
                [prompt_ids], dtype=torch.long, device=self._metadata.device
            )
            torch.manual_seed(request.seed)
            if self._metadata.device == "cuda" and torch.cuda.is_available():
                torch.cuda.manual_seed_all(request.seed)
            output = self.model.generate(
                tokens,
                request.max_new_tokens,
                request.temperature,
                request.top_k,
            )
            completion_ids = output[0, len(prompt_ids) :].tolist()
            completion = self.tokenizer.decode(completion_ids)
            elapsed_seconds = time.monotonic() - started

        text = effective_prompt + completion
        return GenerationResult(
            prompt=request.prompt,
            effective_prompt=effective_prompt,
            completion=completion,
            text=text,
            generated_characters=len(completion),
            settings=request,
            model=self._metadata,
            elapsed_seconds=elapsed_seconds,
        )
