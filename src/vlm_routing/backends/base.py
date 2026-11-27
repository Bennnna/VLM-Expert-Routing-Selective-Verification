"""Backend protocol and deterministic CPU mock backend for offline demos and unit tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from PIL import Image

from vlm_routing.types import GenerationOutput


class VLMBackend(Protocol):
    """Minimal greedy-decoding inference interface shared by real GPU and mock backends."""

    def generate(
        self,
        model_key: str,
        images: Sequence[Image.Image],
        prompt: str,
        *,
        max_new_tokens: int,
    ) -> GenerationOutput:
        """Run one deterministic greedy-decoding call and return text plus finish metadata."""
        ...


class MockBackend:
    """Deterministic zero-GPU mock backend for unit tests and synthetic plumbing demos.

    Accepts an optional response handler ``(model_key, images, prompt, max_new_tokens) -> GenerationOutput``
    and records every call for exact call-count verification.
    """

    def __init__(
        self,
        handler: Callable[[str, Sequence[Image.Image], str, int], GenerationOutput] | None = None,
    ) -> None:
        self._handler = handler
        self.call_log: list[dict[str, object]] = []

    def generate(
        self,
        model_key: str,
        images: Sequence[Image.Image],
        prompt: str,
        *,
        max_new_tokens: int,
    ) -> GenerationOutput:
        self.call_log.append(
            {
                "model_key": model_key,
                "image_count": len(images),
                "max_new_tokens": max_new_tokens,
                "prompt_len": len(prompt),
            }
        )
        if self._handler is not None:
            return self._handler(model_key, images, prompt, max_new_tokens)
        return GenerationOutput(
            text=f"[MOCK {model_key}] synthetic response",
            finish_reason="eos",
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=6,
        )
