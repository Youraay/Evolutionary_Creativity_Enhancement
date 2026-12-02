from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .base import VLMBackend, build_runtime_provenance, copy_runtime_provenance


class MockBackend(VLMBackend):
    """Deterministic backend for pipeline smoke tests; it is not a scientific model."""

    def __init__(self, config, seed: int):
        super().__init__(config, seed)
        self._runtime_provenance = build_runtime_provenance(
            config,
            model_class=f"{type(self).__module__}.{type(self).__qualname__}",
            resolved_model_commit=None,
            software={
                "torch": None,
                "transformers": None,
                "accelerate": None,
                "cuda_runtime": None,
                "cudnn": None,
            },
            hardware={
                "device": "cpu",
                "device_map": None,
                "cuda_available": False,
                "cuda_device_count": 0,
                "gpus": [],
            },
        )

    def generate(
        self, image_path: Path, system_prompt: str, user_prompt: str, generation_seed: int
    ) -> str:
        payload = (
            image_path.read_bytes()
            + user_prompt.encode("utf-8")
            + str(generation_seed).encode("ascii")
        )
        value = int(hashlib.sha256(payload).hexdigest()[:8], 16)
        score = 1 + (value % 401) / 100
        return json.dumps({"score": round(score, 2), "reasoning": "Deterministic mock response."})

    def runtime_provenance(self) -> dict[str, Any]:
        return copy_runtime_provenance(self._runtime_provenance)
