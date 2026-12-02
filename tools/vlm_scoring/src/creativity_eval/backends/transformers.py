from __future__ import annotations

import inspect
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from PIL import Image

from .base import VLMBackend, build_runtime_provenance, copy_runtime_provenance


class TransformersBackend(VLMBackend):
    """Backend for Hugging Face models supported by the image-text-to-text pipeline."""

    def __init__(self, config, seed: int):
        super().__init__(config, seed)
        try:
            import torch
            import transformers
            from transformers import pipeline, set_seed
        except ImportError as exc:
            raise RuntimeError(
                "The transformers backend requires the 'hf' extra: pip install -e '.[hf]'"
            ) from exc

        set_seed(seed)
        options: dict[str, Any] = dict(config.backend_options)
        self._supports_system = bool(options.pop("supports_system", True))
        cache_dir = options.pop("cache_dir", None)
        if cache_dir is not None:
            model_kwargs = dict(options.pop("model_kwargs", {}))
            model_kwargs.setdefault("cache_dir", cache_dir)
            options["model_kwargs"] = model_kwargs
        dtype_name = options.pop("dtype", None)
        if dtype_name:
            if not hasattr(torch, dtype_name):
                raise ValueError(f"Unknown torch dtype: {dtype_name}")
            dtype_parameter = (
                "dtype" if "dtype" in inspect.signature(pipeline).parameters else "torch_dtype"
            )
            options[dtype_parameter] = getattr(torch, dtype_name)
        options.setdefault("device_map", "auto")
        self._pipeline = pipeline("image-text-to-text", model=config.model, **options)
        self._set_seed = set_seed
        self._runtime_provenance = _transformers_runtime_provenance(
            config, self._pipeline, torch, transformers
        )

    def generate(
        self, image_path: Path, system_prompt: str, user_prompt: str, generation_seed: int
    ) -> str:
        self._set_seed(generation_seed)
        messages = []
        if system_prompt and self._supports_system:
            messages.append(
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
            )
        elif system_prompt:
            user_prompt = f"{system_prompt}\n\n{user_prompt}"
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": user_prompt},
                    ],
                }
            )
            # ImageTextToTextPipeline routes arbitrary top-level kwargs to the processor.
            # Nest generation options so flags such as `do_sample` reach `model.generate`
            # instead of being ignored by `processor.__call__`.
            output = self._pipeline(
                text=messages,
                generate_kwargs=dict(self.config.generation),
            )
        return _extract_text(output)

    def runtime_provenance(self) -> dict[str, Any]:
        return copy_runtime_provenance(self._runtime_provenance)


def _extract_text(output: Any) -> str:
    """Normalize the output shapes used by recent Transformers releases."""
    value = output[0] if isinstance(output, list) and output else output
    if isinstance(value, dict):
        value = value.get("generated_text", value.get("text", value))
    if isinstance(value, list):
        assistants = [
            item for item in value if isinstance(item, dict) and item.get("role") == "assistant"
        ]
        value = assistants[-1].get("content") if assistants else value[-1]
    if isinstance(value, list):
        text_parts = [item.get("text", "") for item in value if isinstance(item, dict)]
        value = "".join(text_parts)
    if isinstance(value, dict):
        value = value.get("text", value.get("content", value))
    return str(value)


def _transformers_runtime_provenance(config, inference_pipeline, torch, transformers):
    model = inference_pipeline.model
    model_config = getattr(model, "config", None)
    resolved_commit = getattr(model_config, "_commit_hash", None)
    if resolved_commit is not None:
        resolved_commit = str(resolved_commit)
    model_device = getattr(model, "device", getattr(inference_pipeline, "device", None))
    device_map = _json_safe(getattr(model, "hf_device_map", None))

    cuda_available = bool(torch.cuda.is_available())
    cuda_device_count = int(torch.cuda.device_count()) if cuda_available else 0
    gpus = [_gpu_metadata(torch, index) for index in range(cuda_device_count)]
    cudnn_version = torch.backends.cudnn.version() if cuda_available else None
    return build_runtime_provenance(
        config,
        model_class=f"{type(model).__module__}.{type(model).__qualname__}",
        resolved_model_commit=resolved_commit,
        software={
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "accelerate": _package_version("accelerate"),
            "cuda_runtime": str(torch.version.cuda) if torch.version.cuda is not None else None,
            "cudnn": str(cudnn_version) if cudnn_version is not None else None,
        },
        hardware={
            "device": str(model_device) if model_device is not None else "unknown",
            "device_map": device_map,
            "cuda_available": cuda_available,
            "cuda_device_count": cuda_device_count,
            "gpus": gpus,
        },
    )


def _gpu_metadata(torch, index: int) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(index)
    capability = torch.cuda.get_device_capability(index)
    return {
        "index": index,
        "name": str(properties.name),
        "capability": f"{capability[0]}.{capability[1]}",
        "total_memory_bytes": int(properties.total_memory),
    }


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)
