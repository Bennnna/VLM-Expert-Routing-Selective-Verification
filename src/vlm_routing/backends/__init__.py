"""VLM backend protocols, deterministic mock backend, and pinned HuggingFace adapter."""

from __future__ import annotations

from vlm_routing.backends.base import MockBackend, VLMBackend
from vlm_routing.backends.huggingface import bind_gpu_uuid, load_checkpoint_registry

__all__ = ["MockBackend", "VLMBackend", "bind_gpu_uuid", "load_checkpoint_registry"]
