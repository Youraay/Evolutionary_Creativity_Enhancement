from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import yaml

from .backends import create_backend
from .config import ExperimentConfig
from .data import image_sha256, load_manifest, manifest_image_hashes
from .parsing import parse_rating
from .prediction_records import (
    ensure_current_execution_compatible,
    ensure_runtime_compatible,
    is_inference_complete,
    prediction_generation_seed,
    read_prediction_attempts,
    validate_and_index_attempts,
)
from .prompts import render_prompts_for_manifest
from .utils import append_jsonl, environment_metadata, read_jsonl, utc_now


def evaluate(
    config: ExperimentConfig,
    model_ids: set[str] | None = None,
    prompt_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")
    full_manifest = load_manifest(
        config.manifest, config.human_rating_column, require_human_ratings=False
    )
    rendered_prompts = render_prompts_for_manifest(config.prompts, full_manifest)
    manifest = full_manifest
    if limit is not None:
        manifest = manifest.iloc[:limit]
    models = _select(config.models, model_ids, "model")
    prompts = _select(config.prompts, prompt_ids, "prompt")
    # Validate the entire immutable dataset even when --limit selects only a smoke-test subset.
    image_hashes = manifest_image_hashes(full_manifest)
    _initialize_run(config)
    all_existing = read_prediction_attempts(config.run_dir / "predictions")
    # Validate all shards together so model/software changes across prompt jobs are detected.
    validate_and_index_attempts(
        all_existing, config, full_manifest, current_image_hashes=image_hashes
    )
    ensure_current_execution_compatible(all_existing)

    counts = {
        "scheduled": 0,
        "completed": 0,
        "attempted": 0,
        "inference_succeeded": 0,
        "valid_responses": 0,
        "parse_invalid": 0,
        "inference_failed": 0,
        "skipped": 0,
        "failed": 0,
        "retried": 0,
    }

    for model in models:
        backend = None
        backend_provenance = None
        backend_initialized = False
        for prompt in prompts:
            result_path = config.run_dir / "predictions" / f"{model.id}__{prompt.id}.jsonl"
            existing = read_jsonl(result_path)
            latest, attempts = validate_and_index_attempts(
                existing,
                config,
                full_manifest,
                current_image_hashes=image_hashes,
            )
            if any(key[0] != model.id or key[1] != prompt.id for key in latest):
                raise ValueError(f"Prediction shard {result_path} contains another model/prompt")
            for repeat in range(config.run.repeats):
                for row in manifest.itertuples(index=False):
                    key = (model.id, prompt.id, str(row.image_id), repeat)
                    counts["scheduled"] += 1
                    if key in latest and is_inference_complete(latest[key]):
                        counts["skipped"] += 1
                        continue
                    if key in latest:
                        counts["retried"] += 1
                    if not backend_initialized:
                        try:
                            backend = create_backend(model, config.run.seed)
                            backend_provenance = backend.runtime_provenance()
                            ensure_runtime_compatible(all_existing, backend_provenance, model)
                        except Exception as exc:
                            raise RuntimeError(
                                f"Failed to initialize model backend '{model.id}': {exc}"
                            ) from exc
                        backend_initialized = True
                    if backend is None:
                        raise RuntimeError(f"Backend '{model.id}' initialized without an instance")
                    if backend_provenance is None:
                        raise RuntimeError(f"Backend '{model.id}' has no runtime provenance")
                    started = time.perf_counter()
                    response = None
                    error = None
                    parsed = None
                    system_text, user_text = rendered_prompts[(prompt.id, str(row.image_id))]
                    generation_seed = prediction_generation_seed(config.run.seed, *key)
                    try:
                        generated = backend.generate(
                            Path(row.resolved_image_path),
                            system_text,
                            user_text,
                            generation_seed,
                        )
                        if not isinstance(generated, str):
                            raise TypeError(
                                f"Backend '{model.id}' returned {type(generated).__name__}, "
                                "expected str"
                            )
                    except Exception as exc:  # noqa: BLE001 - persist backend failures for diagnosis.
                        error = f"{type(exc).__name__}: {exc}"
                    else:
                        response = generated
                        parsed = parse_rating(response, prompt.score_min, prompt.score_max)
                    latency = time.perf_counter() - started
                    record = {
                        "schema_version": 3,
                        "run_name": config.run.name,
                        "config_fingerprint": config.fingerprint,
                        "model_id": model.id,
                        "model_name": model.model,
                        "backend": model.backend,
                        "prompt_id": prompt.id,
                        "rendered_system_prompt": system_text,
                        "rendered_user_prompt": user_text,
                        "image_id": str(row.image_id),
                        "image_sha256": image_hashes[str(row.image_id)],
                        "repeat": repeat,
                        "attempt": len(attempts.get(key, [])) + 1,
                        "run_seed": config.run.seed,
                        "generation_seed": generation_seed,
                        "score": parsed.score if parsed else None,
                        "reasoning": parsed.reasoning if parsed else None,
                        "parse_error": parsed.error if parsed else None,
                        "inference_error": error,
                        "raw_response": response,
                        "latency_seconds": round(latency, 6),
                        "created_at": utc_now(),
                        "runtime_provenance": backend_provenance,
                    }
                    append_jsonl(result_path, record)
                    all_existing.append(record)
                    attempts.setdefault(key, []).append(record)
                    latest[key] = record
                    counts["completed"] += 1
                    counts["attempted"] += 1
                    if error is not None:
                        counts["inference_failed"] += 1
                        counts["failed"] += 1
                    else:
                        counts["inference_succeeded"] += 1
                        if parsed and parsed.error is None:
                            counts["valid_responses"] += 1
                        else:
                            counts["parse_invalid"] += 1
    return counts


def _select(items: Iterable, selected: set[str] | None, label: str):
    items = tuple(items)
    if not selected:
        return items
    known = {item.id for item in items}
    unknown = selected - known
    if unknown:
        raise ValueError(f"Unknown {label} id(s): {', '.join(sorted(unknown))}")
    return tuple(item for item in items if item.id in selected)


def _initialize_run(config: ExperimentConfig) -> None:
    config.run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = config.run_dir / "run_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["config_fingerprint"] != config.fingerprint:
            raise ValueError(
                f"Run directory {config.run_dir} was created with a different config. "
                "Use a new run.name to avoid mixing experiments."
            )
        if metadata.get("manifest_sha256") != image_sha256(config.manifest):
            raise ValueError(
                f"Manifest {config.manifest} changed after this run started. "
                "Restore it or use a new run.name."
            )
        return

    random.seed(config.run.seed)
    np.random.seed(config.run.seed)
    metadata = environment_metadata() | {
        "config_fingerprint": config.fingerprint,
        "source_config": str(config.source_path),
        "manifest": str(config.manifest),
        "manifest_sha256": image_sha256(config.manifest),
    }
    # Atomic replacement keeps concurrent cluster tasks from observing partial files.
    metadata_tmp = metadata_path.with_suffix(f".{os.getpid()}.tmp")
    metadata_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(metadata_tmp, metadata_path)
    resolved_path = config.run_dir / "resolved_config.yaml"
    resolved_tmp = resolved_path.with_suffix(f".{os.getpid()}.tmp")
    resolved_tmp.write_text(yaml.safe_dump(config.raw, sort_keys=False), encoding="utf-8")
    os.replace(resolved_tmp, resolved_path)
