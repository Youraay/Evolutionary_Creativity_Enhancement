from __future__ import annotations

import hashlib
import math
import platform
import re
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from .backends.base import evaluator_provenance
from .config import ExperimentConfig, ModelConfig
from .prompts import render_prompt
from .utils import read_jsonl

PredictionKey = tuple[str, str, str, int]

REQUIRED_RECORD_FIELDS = {
    "schema_version",
    "run_name",
    "config_fingerprint",
    "model_id",
    "model_name",
    "backend",
    "prompt_id",
    "image_id",
    "image_sha256",
    "repeat",
    "attempt",
    "run_seed",
    "generation_seed",
    "score",
    "reasoning",
    "parse_error",
    "inference_error",
    "raw_response",
    "latency_seconds",
    "created_at",
    "runtime_provenance",
}

RUNTIME_TOP_LEVEL_FIELDS = {
    "schema_version",
    "backend",
    "host",
    "scheduler",
    "model",
    "evaluator",
    "software",
    "hardware",
}
RUNTIME_HOST_FIELDS = {"hostname", "platform", "python_version"}
RUNTIME_SCHEDULER_FIELDS = {
    "slurm_job_id",
    "slurm_array_job_id",
    "slurm_array_task_id",
    "slurm_cluster_name",
    "slurm_partition",
}
RUNTIME_MODEL_FIELDS = {"requested_name", "requested_revision", "resolved_commit", "class"}
RUNTIME_EVALUATOR_FIELDS = {
    "package",
    "version",
    "source_sha256",
    "source_file_count",
    "git_commit",
    "git_dirty",
}
RUNTIME_SOFTWARE_FIELDS = {"torch", "transformers", "accelerate", "cuda_runtime", "cudnn"}
RUNTIME_HARDWARE_FIELDS = {
    "device",
    "device_map",
    "cuda_available",
    "cuda_device_count",
    "gpus",
}


def prediction_key(record: dict[str, Any]) -> PredictionKey:
    return (
        str(record["model_id"]),
        str(record["prompt_id"]),
        str(record["image_id"]),
        int(record["repeat"]),
    )


def is_inference_complete(record: dict[str, Any]) -> bool:
    """An inference response is terminal even when its score could not be parsed."""
    return record.get("inference_error") is None


def is_valid_response(record: dict[str, Any]) -> bool:
    return is_inference_complete(record) and record.get("parse_error") is None


def read_prediction_attempts(prediction_dir: Path) -> list[dict[str, Any]]:
    return [
        record for path in sorted(prediction_dir.glob("*.jsonl")) for record in read_jsonl(path)
    ]


def validate_and_index_attempts(
    records: list[dict[str, Any]],
    config: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    current_image_hashes: dict[str, str] | None = None,
) -> tuple[dict[PredictionKey, dict[str, Any]], dict[PredictionKey, list[dict[str, Any]]]]:
    model_configs = {model.id: model for model in config.models}
    prompt_configs = {prompt.id: prompt for prompt in config.prompts}
    image_ids = set(manifest["image_id"].astype(str))
    manifest_rows = {str(row["image_id"]): row for row in manifest.to_dict(orient="records")}
    attempts: dict[PredictionKey, list[dict[str, Any]]] = {}
    runtime_identities: dict[str, tuple[Any, ...]] = {}

    for position, record in enumerate(records, start=1):
        missing = REQUIRED_RECORD_FIELDS - set(record)
        if missing:
            raise ValueError(
                f"Prediction record {position} is missing fields: {', '.join(sorted(missing))}"
            )
        if record["schema_version"] != 3:
            raise ValueError(f"Prediction record {position} has unsupported schema_version")
        if record["run_name"] != config.run.name:
            raise ValueError(f"Prediction record {position} belongs to another run")
        if record["config_fingerprint"] != config.fingerprint:
            raise ValueError(f"Prediction record {position} has a stale config fingerprint")
        model_id = str(record["model_id"])
        if model_id not in model_configs:
            raise ValueError(f"Prediction record {position} has unknown model_id '{model_id}'")
        model = model_configs[model_id]
        if record["model_name"] != model.model or record["backend"] != model.backend:
            raise ValueError(f"Prediction record {position} has inconsistent model provenance")
        runtime_identity = validate_runtime_provenance(
            record["runtime_provenance"], model, f"prediction record {position}"
        )
        previous_runtime_identity = runtime_identities.setdefault(model_id, runtime_identity)
        if previous_runtime_identity != runtime_identity:
            raise ValueError(
                f"Prediction records for model '{model_id}' mix incompatible model/software "
                "runtime provenance"
            )
        prompt_id = str(record["prompt_id"])
        if prompt_id not in prompt_configs:
            raise ValueError(f"Prediction record {position} has an unknown prompt_id")
        image_id = str(record["image_id"])
        if image_id not in image_ids:
            raise ValueError(f"Prediction record {position} has unknown image_id '{image_id}'")
        rendered_fields = {"rendered_system_prompt", "rendered_user_prompt"}
        present_rendered_fields = rendered_fields & set(record)
        prompt_config = prompt_configs[prompt_id]
        if present_rendered_fields and present_rendered_fields != rendered_fields:
            raise ValueError(
                f"Prediction record {position} has incomplete rendered prompt provenance"
            )
        if prompt_config.variables and present_rendered_fields != rendered_fields:
            raise ValueError(
                f"Prediction record {position} is missing rendered prompt provenance required "
                f"for dynamic prompt '{prompt_id}'"
            )
        if present_rendered_fields == rendered_fields:
            expected_system, expected_user = render_prompt(prompt_config, manifest_rows[image_id])
            if (
                record["rendered_system_prompt"] != expected_system
                or record["rendered_user_prompt"] != expected_user
            ):
                raise ValueError(
                    f"Prediction record {position} has inconsistent rendered prompt provenance"
                )
        repeat = _exact_int(record["repeat"], f"record {position} repeat")
        if repeat < 0 or repeat >= config.run.repeats:
            raise ValueError(f"Prediction record {position} has out-of-range repeat {repeat}")
        attempt = _exact_int(record["attempt"], f"record {position} attempt")
        if attempt < 1:
            raise ValueError(f"Prediction record {position} has a non-positive attempt")
        if _exact_int(record["run_seed"], f"record {position} run_seed") != config.run.seed:
            raise ValueError(f"Prediction record {position} has a mismatched run_seed")
        generation_seed = _exact_int(
            record["generation_seed"], f"record {position} generation_seed"
        )
        expected_seed = prediction_generation_seed(
            config.run.seed, model_id, prompt_id, image_id, repeat
        )
        if generation_seed != expected_seed:
            raise ValueError(f"Prediction record {position} has a mismatched generation_seed")
        if not re.fullmatch(r"[0-9a-f]{64}", str(record["image_sha256"])):
            raise ValueError(f"Prediction record {position} has an invalid image_sha256")
        latency = _finite_number(record["latency_seconds"], f"record {position} latency")
        if latency < 0:
            raise ValueError(f"Prediction record {position} has negative latency")
        if (
            current_image_hashes is not None
            and image_id in current_image_hashes
            and record["image_sha256"] != current_image_hashes[image_id]
        ):
            raise ValueError(f"Image '{image_id}' changed after its prediction was recorded")
        _validate_response(record, prompt_configs[prompt_id], position)
        key = prediction_key(record)
        attempts.setdefault(key, []).append(record)

    for key, key_attempts in attempts.items():
        if any(is_inference_complete(record) for record in key_attempts[:-1]):
            raise ValueError(
                f"Prediction key {key} has a successful record followed by another attempt; "
                "this suggests concurrent or duplicated writers"
            )
        numbers = [int(record["attempt"]) for record in key_attempts]
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError(f"Prediction key {key} has non-sequential attempt numbers")

    latest = {key: key_attempts[-1] for key, key_attempts in attempts.items()}
    return latest, attempts


def validate_runtime_provenance(
    provenance: Any, model: ModelConfig, context: str
) -> tuple[Any, ...]:
    """Validate one backend snapshot and return its strict compatibility identity."""
    runtime = _require_mapping(provenance, context)
    _require_fields(runtime, RUNTIME_TOP_LEVEL_FIELDS, context)
    if type(runtime["schema_version"]) is not int or runtime["schema_version"] != 2:
        raise ValueError(f"{context} has unsupported runtime provenance schema_version")
    if runtime["backend"] != model.backend:
        raise ValueError(f"{context} runtime backend does not match the model config")

    host = _require_mapping(runtime["host"], f"{context} runtime host")
    _require_fields(host, RUNTIME_HOST_FIELDS, f"{context} runtime host")
    for field in RUNTIME_HOST_FIELDS:
        _nonempty_string(host[field], f"{context} runtime host.{field}")

    scheduler = _require_mapping(runtime["scheduler"], f"{context} runtime scheduler")
    _require_fields(scheduler, RUNTIME_SCHEDULER_FIELDS, f"{context} runtime scheduler")
    for field in RUNTIME_SCHEDULER_FIELDS:
        _optional_string(scheduler[field], f"{context} runtime scheduler.{field}")

    model_runtime = _require_mapping(runtime["model"], f"{context} runtime model")
    _require_fields(model_runtime, RUNTIME_MODEL_FIELDS, f"{context} runtime model")
    if model_runtime["requested_name"] != model.model:
        raise ValueError(f"{context} runtime model name does not match the model config")
    expected_revision = model.backend_options.get("revision")
    expected_revision = str(expected_revision) if expected_revision is not None else None
    if model_runtime["requested_revision"] != expected_revision:
        raise ValueError(f"{context} runtime model revision does not match the model config")
    _nonempty_string(model_runtime["class"], f"{context} runtime model.class")
    resolved_commit = model_runtime["resolved_commit"]
    if resolved_commit is not None:
        _nonempty_string(resolved_commit, f"{context} runtime model.resolved_commit")
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}", resolved_commit):
            raise ValueError(f"{context} runtime model.resolved_commit is not a Git commit hash")
        resolved_commit = resolved_commit.lower()
    if expected_revision and re.fullmatch(r"[0-9a-fA-F]{7,64}", expected_revision):
        if resolved_commit is not None and resolved_commit != expected_revision.lower():
            raise ValueError(f"{context} resolved a different model commit than requested")
        effective_revision = expected_revision.lower()
    else:
        effective_revision = resolved_commit

    evaluator = _require_mapping(runtime["evaluator"], f"{context} runtime evaluator")
    _require_fields(evaluator, RUNTIME_EVALUATOR_FIELDS, f"{context} runtime evaluator")
    if evaluator["package"] != "vlm-creativity-eval":
        raise ValueError(f"{context} has an unknown evaluator package")
    _nonempty_string(evaluator["version"], f"{context} runtime evaluator.version")
    if not re.fullmatch(r"[0-9a-f]{64}", str(evaluator["source_sha256"])):
        raise ValueError(f"{context} runtime evaluator.source_sha256 is invalid")
    source_file_count = _exact_int(
        evaluator["source_file_count"], f"{context} runtime evaluator.source_file_count"
    )
    if source_file_count < 1:
        raise ValueError(f"{context} runtime evaluator.source_file_count must be positive")
    _optional_string(evaluator["git_commit"], f"{context} runtime evaluator.git_commit")
    if evaluator["git_commit"] is not None and not re.fullmatch(
        r"[0-9a-fA-F]{7,64}", evaluator["git_commit"]
    ):
        raise ValueError(f"{context} runtime evaluator.git_commit is invalid")
    if evaluator["git_dirty"] is not None and type(evaluator["git_dirty"]) is not bool:
        raise TypeError(f"{context} runtime evaluator.git_dirty must be boolean or null")

    software = _require_mapping(runtime["software"], f"{context} runtime software")
    _require_fields(software, RUNTIME_SOFTWARE_FIELDS, f"{context} runtime software")
    for field in RUNTIME_SOFTWARE_FIELDS:
        _optional_string(software[field], f"{context} runtime software.{field}")
    if model.backend == "transformers":
        for field in ("torch", "transformers"):
            _nonempty_string(software[field], f"{context} runtime software.{field}")

    hardware = _require_mapping(runtime["hardware"], f"{context} runtime hardware")
    _require_fields(hardware, RUNTIME_HARDWARE_FIELDS, f"{context} runtime hardware")
    _nonempty_string(hardware["device"], f"{context} runtime hardware.device")
    _validate_json_value(hardware["device_map"], f"{context} runtime hardware.device_map")
    if type(hardware["cuda_available"]) is not bool:
        raise TypeError(f"{context} runtime hardware.cuda_available must be boolean")
    cuda_device_count = _exact_int(
        hardware["cuda_device_count"], f"{context} runtime hardware.cuda_device_count"
    )
    if cuda_device_count < 0:
        raise ValueError(f"{context} runtime hardware.cuda_device_count cannot be negative")
    if not hardware["cuda_available"] and cuda_device_count:
        raise ValueError(f"{context} reports CUDA devices while CUDA is unavailable")
    if hardware["cuda_available"] and cuda_device_count < 1:
        raise ValueError(f"{context} reports CUDA available without a visible CUDA device")
    gpus = hardware["gpus"]
    if not isinstance(gpus, list) or len(gpus) != cuda_device_count:
        raise ValueError(f"{context} runtime GPU list does not match cuda_device_count")
    for expected_index, gpu in enumerate(gpus):
        _validate_gpu(gpu, expected_index, context)

    return (
        runtime["backend"],
        host["platform"],
        host["python_version"],
        model_runtime["requested_name"],
        expected_revision,
        effective_revision,
        model_runtime["class"],
        evaluator["package"],
        evaluator["version"],
        evaluator["source_sha256"],
        *(software[field] for field in sorted(RUNTIME_SOFTWARE_FIELDS)),
    )


def ensure_runtime_compatible(
    existing_records: list[dict[str, Any]],
    current_provenance: dict[str, Any],
    model: ModelConfig,
) -> None:
    """Refuse to append outputs produced by another model artifact or software stack."""
    current_identity = validate_runtime_provenance(
        current_provenance, model, f"current backend '{model.id}'"
    )
    for position, record in enumerate(existing_records, start=1):
        if str(record.get("model_id")) != model.id:
            continue
        existing_identity = validate_runtime_provenance(
            record.get("runtime_provenance"), model, f"existing prediction record {position}"
        )
        if existing_identity != current_identity:
            raise ValueError(
                f"Current backend for model '{model.id}' has incompatible model/software runtime "
                "provenance; use the original environment or a new run.name"
            )


def ensure_current_execution_compatible(records: list[dict[str, Any]]) -> None:
    """Refuse to interpret or resume records with changed evaluator/Python/platform code."""
    if not records:
        return
    current_evaluator = evaluator_provenance()
    current_identity = (
        platform.platform(),
        platform.python_version(),
        current_evaluator["package"],
        current_evaluator["version"],
        current_evaluator["source_sha256"],
    )
    for position, record in enumerate(records, start=1):
        runtime = _require_mapping(
            record.get("runtime_provenance"), f"prediction record {position} runtime provenance"
        )
        host = _require_mapping(runtime.get("host"), f"prediction record {position} runtime host")
        evaluator = _require_mapping(
            runtime.get("evaluator"), f"prediction record {position} runtime evaluator"
        )
        recorded_identity = (
            host.get("platform"),
            host.get("python_version"),
            evaluator.get("package"),
            evaluator.get("version"),
            evaluator.get("source_sha256"),
        )
        if recorded_identity != current_identity:
            raise ValueError(
                "Current evaluator source, Python, or platform differs from prediction record "
                f"{position}; use the original environment or a new run.name"
            )


def _validate_gpu(value: Any, expected_index: int, context: str) -> None:
    gpu = _require_mapping(value, f"{context} runtime GPU {expected_index}")
    fields = {"index", "name", "capability", "total_memory_bytes"}
    _require_fields(gpu, fields, f"{context} runtime GPU {expected_index}")
    if _exact_int(gpu["index"], f"{context} runtime GPU index") != expected_index:
        raise ValueError(f"{context} runtime GPU indexes must be contiguous and ordered")
    _nonempty_string(gpu["name"], f"{context} runtime GPU {expected_index}.name")
    _nonempty_string(gpu["capability"], f"{context} runtime GPU {expected_index}.capability")
    memory = _exact_int(
        gpu["total_memory_bytes"], f"{context} runtime GPU {expected_index}.total_memory_bytes"
    )
    if memory < 1:
        raise ValueError(f"{context} runtime GPU memory must be positive")


def _require_mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a mapping")
    return value


def _require_fields(value: dict[str, Any], fields: set[str], context: str) -> None:
    missing = fields - set(value)
    if missing:
        raise ValueError(f"{context} is missing fields: {', '.join(sorted(missing))}")


def _nonempty_string(value: Any, context: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{context} must be a non-empty string")


def _optional_string(value: Any, context: str) -> None:
    if value is not None:
        _nonempty_string(value, context)


def _validate_json_value(value: Any, context: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{context} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_value(item, context)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{context} contains a non-string mapping key")
            _validate_json_value(item, context)
        return
    raise TypeError(f"{context} is not JSON-serializable")


def _validate_response(record: dict[str, Any], prompt: Any, position: int) -> None:
    inference_error = record["inference_error"]
    parse_error = record["parse_error"]
    if inference_error is not None:
        if not isinstance(inference_error, str) or not inference_error:
            raise ValueError(f"Prediction record {position} has an invalid inference_error")
        if any(
            record[field] is not None
            for field in ("score", "reasoning", "parse_error", "raw_response")
        ):
            raise ValueError(f"Prediction record {position} mixes an error with model output")
        return
    if not isinstance(record["raw_response"], str):
        raise TypeError(f"Prediction record {position} has no text response")
    if record["reasoning"] is not None and not isinstance(record["reasoning"], str):
        raise TypeError(f"Prediction record {position} has non-text reasoning")
    if parse_error is not None:
        if not isinstance(parse_error, str) or not parse_error:
            raise ValueError(f"Prediction record {position} has an invalid parse_error")
        if record["score"] is not None:
            _finite_number(record["score"], f"record {position} invalid parsed score")
        return
    score = _finite_number(record["score"], f"record {position} score")
    if not prompt.score_min <= score <= prompt.score_max:
        raise ValueError(f"Prediction record {position} has an out-of-range valid score")


def _exact_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Prediction {context} must be an integer")
    return value


def _finite_number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Prediction {context} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Prediction {context} must be finite")
    return numeric


def expected_prediction_keys(
    config: ExperimentConfig, manifest: pd.DataFrame
) -> set[PredictionKey]:
    return {
        (model.id, prompt.id, str(image_id), repeat)
        for model, prompt, image_id, repeat in product(
            config.models,
            config.prompts,
            manifest["image_id"],
            range(config.run.repeats),
        )
    }


def prediction_generation_seed(
    run_seed: int, model_id: str, prompt_id: str, image_id: str, repeat: int
) -> int:
    key = f"{run_seed}\0{model_id}\0{prompt_id}\0{image_id}\0{repeat}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
