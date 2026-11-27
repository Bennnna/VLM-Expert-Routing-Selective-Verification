"""Pinned local-only HuggingFace FP16 greedy-decoding backend (optional [gpu] extra)."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from vlm_routing.types import GenerationOutput

_DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parents[3] / "configs/inference_settings.json"


def load_checkpoint_registry(settings_path: Path | None = None) -> dict[str, dict[str, str]]:
    """Load and merge all pinned expert and scene-router checkpoints from JSON settings."""
    settings = json.loads((settings_path or _DEFAULT_SETTINGS_PATH).read_text(encoding="utf-8"))
    registry: dict[str, dict[str, str]] = {}
    for section in ("experts", "scene_router", "checkpoints"):
        block = settings.get(section)
        if isinstance(block, dict):
            for key, spec in block.items():
                if not isinstance(spec, dict) or "repo_id" not in spec or "revision" not in spec:
                    raise ValueError(f"Malformed checkpoint spec for {key!r} in {section!r}.")
                registry[str(key)] = {k: str(v) for k, v in spec.items()}
    if not registry:
        raise ValueError("No checkpoint entries found in inference_settings.json.")
    return registry


def bind_gpu_uuid(gpu_uuid: str | None = None) -> str:
    """Bind CUDA visibility to an explicitly allocated GPU UUID (never modifies other GPUs)."""
    target = gpu_uuid or os.environ.get("VLM_ROUTING_GPU_UUID") or os.environ.get("CUDA_VISIBLE_DEVICES")
    if not target:
        raise RuntimeError(
            "Specify an allocated GPU UUID via --gpu-uuid or VLM_ROUTING_GPU_UUID before GPU execution."
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = target
    return target


class HuggingFaceVLMBackend:
    """Deterministic FP16 greedy-decoding VLM backend supporting 1-image and 2-image inputs.

    Loads pinned HuggingFace revisions specified in ``configs/inference_settings.json``
    with ``local_files_only=True`` by default so inference is fully reproducible.
    """

    def __init__(
        self,
        model_keys: Sequence[str],
        *,
        cache_dir: Path | str,
        settings_path: Path | None = None,
        local_files_only: bool = True,
        device: str = "cuda:0",
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoModelForImageTextToText,
                AutoProcessor,
                LlavaNextForConditionalGeneration,
            )
        except ImportError as exc:
            raise ImportError(
                "GPU inference requires optional dependencies: `pip install -e '.[gpu]'`."
            ) from exc

        self._torch = torch
        self._device = device
        checkpoints = load_checkpoint_registry(settings_path)
        cache_root = str(Path(cache_dir))

        self.processors: dict[str, Any] = {}
        self.models: dict[str, Any] = {}
        for key in model_keys:
            if key not in checkpoints:
                raise KeyError(f"Unknown checkpoint key {key!r}; expected one of {list(checkpoints)}.")
            spec = checkpoints[key]
            repo_id = spec["repo_id"]
            revision = spec["revision"]
            self.processors[key] = AutoProcessor.from_pretrained(
                repo_id,
                revision=revision,
                cache_dir=cache_root,
                local_files_only=local_files_only,
            )
            model_cls = (
                LlavaNextForConditionalGeneration
                if "llava" in repo_id.lower()
                else AutoModelForImageTextToText
            )
            model = model_cls.from_pretrained(
                repo_id,
                revision=revision,
                cache_dir=cache_root,
                local_files_only=local_files_only,
                torch_dtype=torch.float16,
            ).to(device)
            model.eval()
            self.models[key] = model

    def generate(
        self,
        model_key: str,
        images: Sequence[Image.Image],
        prompt: str,
        *,
        max_new_tokens: int,
    ) -> GenerationOutput:
        if len(images) not in (1, 2):
            raise ValueError(f"Expected 1 or 2 images per call, received {len(images)}.")

        processor = self.processors[model_key]
        model = self.models[model_key]
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}],
            }
        ]
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[rendered], images=list(images), padding=True, return_tensors="pt")
        input_len = int(inputs["input_ids"].shape[-1])
        inputs = inputs.to(self._device)

        with self._torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )

        gen_ids = outputs[0, input_len:].detach().cpu().tolist()
        eos = model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        text = processor.decode(gen_ids, skip_special_tokens=True).strip()
        finish = "eos" if gen_ids and gen_ids[-1] in eos_ids else "length_or_other"
        return GenerationOutput(
            text=text,
            finish_reason=finish,
            input_tokens=input_len,
            output_tokens=len(gen_ids),
            metadata={"image_count": len(images), "rendered_prompt": rendered},
        )
