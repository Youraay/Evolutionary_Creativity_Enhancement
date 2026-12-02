from __future__ import annotations

from creativity_eval.config import ModelConfig

from .base import VLMBackend
from .mock import MockBackend


def create_backend(config: ModelConfig, seed: int) -> VLMBackend:
    if config.backend == "mock":
        return MockBackend(config, seed)
    if config.backend == "transformers":
        from .transformers import TransformersBackend

        return TransformersBackend(config, seed)
    raise ValueError(f"Unsupported backend '{config.backend}' for model '{config.id}'")
