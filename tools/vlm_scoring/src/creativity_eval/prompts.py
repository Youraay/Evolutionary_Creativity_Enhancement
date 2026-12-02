from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from .config import PromptConfig

_PLACEHOLDER_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_STATIC_VALUES = {"score_min", "score_max"}


def render_prompt(
    prompt: PromptConfig, manifest_row: Mapping[str, Any] | None = None
) -> tuple[str, str]:
    """Render one prompt, optionally using values from one manifest row."""
    placeholders = set(_PLACEHOLDER_PATTERN.findall(prompt.system + "\n" + prompt.user))
    available = _STATIC_VALUES | set(prompt.variables)
    unknown = placeholders - available
    if unknown:
        raise ValueError(
            f"Unknown placeholder(s) in prompt '{prompt.id}': {', '.join(sorted(unknown))}"
        )

    unused = set(prompt.variables) - placeholders
    if unused:
        raise ValueError(f"Unused variable(s) in prompt '{prompt.id}': {', '.join(sorted(unused))}")

    values: dict[str, object] = {
        "score_min": prompt.score_min,
        "score_max": prompt.score_max,
    }
    if prompt.variables:
        if manifest_row is None:
            raise ValueError(f"Prompt '{prompt.id}' requires a manifest row for its variables")
        image_id = _row_image_id(manifest_row)
        for name, variable in prompt.variables.items():
            column = variable.manifest_column
            if column not in manifest_row:
                raise ValueError(
                    f"Prompt '{prompt.id}' variable '{name}' requires missing manifest "
                    f"column '{column}'{image_id}"
                )
            raw_value = manifest_row[column]
            if _is_missing(raw_value):
                raise ValueError(
                    f"Prompt '{prompt.id}' variable '{name}' has a missing value in manifest "
                    f"column '{column}'{image_id}"
                )
            source_value = str(raw_value)
            if variable.value_map:
                if source_value not in variable.value_map:
                    raise ValueError(
                        f"Prompt '{prompt.id}' variable '{name}' has unmapped value "
                        f"{source_value!r} in manifest column '{column}'{image_id}"
                    )
                values[name] = variable.value_map[source_value]
            else:
                values[name] = source_value

    def substitute(template: str) -> str:
        # Substitute against the original template in one pass so braces in manifest-derived
        # values are treated as literal text rather than as a second template expression.
        return _PLACEHOLDER_PATTERN.sub(
            lambda match: str(values[match.group(1)]),
            template,
        )

    return substitute(prompt.system), substitute(prompt.user)


def render_prompts_for_manifest(
    prompts: Iterable[PromptConfig], manifest: pd.DataFrame
) -> dict[tuple[str, str], tuple[str, str]]:
    """Validate and pre-render every prompt for every row of an immutable manifest."""
    if "image_id" not in manifest.columns:
        raise ValueError("Manifest is missing column 'image_id' required for prompt rendering")

    prompt_configs = tuple(prompts)
    rendered: dict[tuple[str, str], tuple[str, str]] = {}
    for row in manifest.to_dict(orient="records"):
        if _is_missing(row["image_id"]):
            raise ValueError("Manifest has a missing image_id during prompt rendering")
        image_id = str(row["image_id"])
        for prompt in prompt_configs:
            key = (prompt.id, image_id)
            if key in rendered:
                raise ValueError(
                    f"Manifest has duplicate image_id '{image_id}' during prompt rendering"
                )
            rendered[key] = render_prompt(prompt, row)
    return rendered


def _row_image_id(manifest_row: Mapping[str, Any]) -> str:
    value = manifest_row.get("image_id")
    if value is None or _is_missing(value):
        return ""
    return f" for image '{value}'"


def _is_missing(value: object) -> bool:
    missing = pd.isna(value)
    try:
        return bool(missing)
    except (TypeError, ValueError) as exc:
        raise TypeError("Prompt manifest variables must be scalar values") from exc
