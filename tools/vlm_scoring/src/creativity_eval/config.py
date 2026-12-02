from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PromptVariableConfig:
    manifest_column: str
    value_map: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PromptConfig:
    id: str
    system: str
    user: str
    score_min: float = 1.0
    score_max: float = 5.0
    human_rating_column: str | None = None
    variables: dict[str, PromptVariableConfig] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelConfig:
    id: str
    backend: str
    model: str
    generation: dict[str, Any] = field(default_factory=dict)
    backend_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int = 2025
    repeats: int = 1


@dataclass(frozen=True)
class AnalysisConfig:
    bootstrap_samples: int = 2000
    confidence_level: float = 0.95
    bootstrap_unit: str = "image_id"
    duplicate_policy: str = "retain"
    split_column: str = "split"
    primary_split: str | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    source_path: Path
    manifest: Path
    output_dir: Path
    human_rating_column: str
    run: RunConfig
    models: tuple[ModelConfig, ...]
    prompts: tuple[PromptConfig, ...]
    analysis: AnalysisConfig
    raw: dict[str, Any]

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run.name

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key '{context}.{key}'")
    return mapping[key]


_COLUMN_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_PROMPT_VARIABLES = {"score_min", "score_max"}


def _load_prompt_variables(item: dict[str, Any], prompt_id: str) -> dict[str, PromptVariableConfig]:
    raw_variables = item.get("variables", {})
    if not isinstance(raw_variables, dict):
        raise TypeError(f"Prompt '{prompt_id}' variables must be a mapping")

    variables: dict[str, PromptVariableConfig] = {}
    for name, raw_variable in raw_variables.items():
        if not isinstance(name, str) or not _COLUMN_NAME.fullmatch(name):
            raise ValueError(
                f"Prompt '{prompt_id}' variable names must contain only letters, digits, "
                "and underscores and cannot start with a digit"
            )
        if name in _RESERVED_PROMPT_VARIABLES:
            raise ValueError(f"Prompt '{prompt_id}' variable '{name}' is reserved")
        if not isinstance(raw_variable, dict):
            raise TypeError(f"Prompt '{prompt_id}' variable '{name}' must be a mapping")
        unknown_keys = set(raw_variable) - {"manifest_column", "value_map"}
        if unknown_keys:
            raise ValueError(
                f"Prompt '{prompt_id}' variable '{name}' has unknown keys: "
                f"{', '.join(sorted(map(str, unknown_keys)))}"
            )
        manifest_column = _require(raw_variable, "manifest_column", f"prompts[].variables.{name}")
        if not isinstance(manifest_column, str):
            raise TypeError(
                f"Prompt '{prompt_id}' variable '{name}' manifest_column must be a string"
            )
        if not _COLUMN_NAME.fullmatch(manifest_column):
            raise ValueError(
                f"Prompt '{prompt_id}' variable '{name}' manifest_column must be a valid "
                "column name"
            )
        raw_value_map = raw_variable.get("value_map", {})
        if not isinstance(raw_value_map, dict):
            raise TypeError(f"Prompt '{prompt_id}' variable '{name}' value_map must be a mapping")
        if any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in raw_value_map.items()
        ):
            raise TypeError(
                f"Prompt '{prompt_id}' variable '{name}' value_map keys and values must be strings"
            )
        variables[name] = PromptVariableConfig(
            manifest_column=manifest_column,
            value_map=dict(raw_value_map),
        )
    return variables


def load_config(path: str | Path) -> ExperimentConfig:
    source_path = Path(path).expanduser().resolve()
    with source_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise TypeError("Experiment config must be a YAML mapping")

    base = source_path.parent
    data_cfg = raw.get("data", {})
    run_cfg = raw.get("run", {})
    analysis_cfg = raw.get("analysis", {})

    def resolve(value: str) -> Path:
        candidate = Path(value).expanduser()
        return (base / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    models = tuple(
        ModelConfig(
            id=str(_require(item, "id", "models[]")),
            backend=str(_require(item, "backend", "models[]")),
            model=str(_require(item, "model", "models[]")),
            generation=dict(item.get("generation", {})),
            backend_options=dict(item.get("backend_options", {})),
        )
        for item in _require(raw, "models", "config")
    )
    prompts_list = []
    for item in _require(raw, "prompts", "config"):
        prompt_id = str(_require(item, "id", "prompts[]"))
        human_rating_column = item.get("human_rating_column")
        if human_rating_column is not None:
            if not isinstance(human_rating_column, str):
                raise TypeError(
                    f"Prompt '{prompt_id}' human_rating_column must be a string or null"
                )
            if not _COLUMN_NAME.fullmatch(human_rating_column):
                raise ValueError(
                    f"Prompt '{prompt_id}' human_rating_column must be a valid column name"
                )
        prompts_list.append(
            PromptConfig(
                id=prompt_id,
                system=str(item.get("system", "")),
                user=str(_require(item, "user", "prompts[]")),
                score_min=float(item.get("score_min", 1)),
                score_max=float(item.get("score_max", 5)),
                human_rating_column=human_rating_column,
                variables=_load_prompt_variables(item, prompt_id),
            )
        )
    prompts = tuple(prompts_list)

    if not models or not prompts:
        raise ValueError("At least one model and one prompt are required")
    if len({model.id for model in models}) != len(models):
        raise ValueError("Model ids must be unique")
    supported_backends = {"mock", "transformers"}
    unsupported_backends = {model.backend for model in models} - supported_backends
    if unsupported_backends:
        raise ValueError(f"Unsupported model backend(s): {', '.join(sorted(unsupported_backends))}")
    if len({prompt.id for prompt in prompts}) != len(prompts):
        raise ValueError("Prompt ids must be unique")
    mapped_prompts = [prompt.id for prompt in prompts if prompt.human_rating_column is not None]
    if mapped_prompts and len(mapped_prompts) != len(prompts):
        unmapped = [prompt.id for prompt in prompts if prompt.human_rating_column is None]
        raise ValueError(
            "Either every prompt or no prompts must define human_rating_column; missing for: "
            + ", ".join(unmapped)
        )
    safe_id = re.compile(r"^[A-Za-z0-9_.-]+$")
    for item_id in [item.id for item in models] + [item.id for item in prompts]:
        if not safe_id.fullmatch(item_id):
            raise ValueError(
                f"Id '{item_id}' may only contain letters, digits, dots, underscores, and hyphens"
            )
    for prompt in prompts:
        if prompt.score_min >= prompt.score_max:
            raise ValueError(f"Prompt '{prompt.id}' has an invalid score range")

    run = RunConfig(
        name=str(_require(run_cfg, "name", "run")),
        seed=int(run_cfg.get("seed", 2025)),
        repeats=int(run_cfg.get("repeats", 1)),
    )
    if run.repeats < 1:
        raise ValueError("run.repeats must be at least 1")
    safe_run_name = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?$")
    windows_reserved = {"con", "prn", "aux", "nul"} | {
        f"{prefix}{number}" for prefix in ("com", "lpt") for number in range(1, 10)
    }
    if not safe_run_name.fullmatch(run.name) or run.name.casefold() in windows_reserved:
        raise ValueError(
            "run.name must start and end with a letter or digit and contain only letters, "
            "digits, dots, underscores, and hyphens"
        )
    primary_split_value = analysis_cfg.get("primary_split")
    analysis = AnalysisConfig(
        bootstrap_samples=int(analysis_cfg.get("bootstrap_samples", 2000)),
        confidence_level=float(analysis_cfg.get("confidence_level", 0.95)),
        bootstrap_unit=str(analysis_cfg.get("bootstrap_unit", "image_id")),
        duplicate_policy=str(analysis_cfg.get("duplicate_policy", "retain")),
        split_column=str(analysis_cfg.get("split_column", "split")),
        primary_split=(str(primary_split_value) if primary_split_value is not None else None),
    )
    if analysis.bootstrap_samples < 0:
        raise ValueError("analysis.bootstrap_samples cannot be negative")
    if not 0 < analysis.confidence_level < 1:
        raise ValueError("analysis.confidence_level must be between 0 and 1")
    if not _COLUMN_NAME.fullmatch(analysis.bootstrap_unit):
        raise ValueError("analysis.bootstrap_unit must be a valid manifest column name")
    if not _COLUMN_NAME.fullmatch(analysis.split_column):
        raise ValueError("analysis.split_column must be a valid manifest column name")
    if analysis.primary_split is not None and not analysis.primary_split.strip():
        raise ValueError("analysis.primary_split cannot be empty")
    supported_duplicate_policies = {"retain", "collapse_within_experiment"}
    if analysis.duplicate_policy not in supported_duplicate_policies:
        choices = ", ".join(sorted(supported_duplicate_policies))
        raise ValueError(f"analysis.duplicate_policy must be one of: {choices}")

    return ExperimentConfig(
        source_path=source_path,
        manifest=resolve(str(_require(data_cfg, "manifest", "data"))),
        output_dir=resolve(str(raw.get("output_dir", "../runs"))),
        human_rating_column=str(data_cfg.get("human_rating_column", "human_rating")),
        run=run,
        models=models,
        prompts=prompts,
        analysis=analysis,
        raw=raw,
    )
