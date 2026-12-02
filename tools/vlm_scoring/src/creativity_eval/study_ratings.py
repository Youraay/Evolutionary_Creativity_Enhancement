from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .data import IMAGE_SUFFIXES, image_sha256
from .utils import utc_now

STUDY_RATING_FILES = {
    "creativity": "rating_data_creativity.csv",
    "uncommonness": "rating_data_uncommonness.csv",
    "suitability_to_prompt": "rating_data_suitabilityToPrompt.csv",
    "boredom": "rating_data_boredom.csv",
    "affect": "rating_data_affect.csv",
    "arousal": "rating_data_arousal.csv",
}
STUDY_PROMPTS_FILE = "prompts_teilnehmer_study.txt"


def import_study_ratings(
    ratings_dir: str | Path,
    output_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    participant_column: str = "subjID",
    score_min: float = 0.0,
    score_max: float = 1.0,
    target_score_min: float = 1.0,
    target_score_max: float = 5.0,
) -> pd.DataFrame:
    """Convert validated participant-by-image matrices into one long-form rating table."""
    ratings_root = Path(ratings_dir).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not ratings_root.is_dir():
        raise FileNotFoundError(f"Ratings directory not found: {ratings_root}")
    if not math.isfinite(score_min) or not math.isfinite(score_max) or score_min >= score_max:
        raise ValueError("score_min and score_max must be finite with score_min < score_max")
    if (
        not math.isfinite(target_score_min)
        or not math.isfinite(target_score_max)
        or target_score_min >= target_score_max
    ):
        raise ValueError(
            "target_score_min and target_score_max must be finite with minimum < maximum"
        )

    participant_order: list[str] | None = None
    stimulus_filenames: list[str] | None = None
    stimulus_image_ids: list[str] | None = None
    result: pd.DataFrame | None = None
    input_metadata: dict[str, dict[str, object]] = {}
    measure_summaries: dict[str, dict[str, object]] = {}

    for measure, filename in STUDY_RATING_FILES.items():
        source = ratings_root / filename
        if not source.is_file():
            raise FileNotFoundError(f"Required study rating file not found: {source}")
        header = _csv_header(source)
        if len(header) != len(set(header)):
            duplicates = sorted({column for column in header if header.count(column) > 1})
            raise ValueError(f"{source.name} has duplicate columns: {duplicates}")
        if participant_column not in header:
            raise ValueError(f"{source.name} is missing participant column '{participant_column}'")
        image_columns = [column for column in header if column != participant_column]
        if not image_columns:
            raise ValueError(f"{source.name} has no stimulus columns")
        image_ids = _stimulus_image_ids(image_columns, source.name)

        frame = pd.read_csv(source, dtype={participant_column: "string"})
        participants = frame[participant_column]
        if participants.isna().any() or participants.str.strip().eq("").any():
            raise ValueError(f"{source.name} has missing participant identifiers")
        if participants.duplicated().any():
            raise ValueError(f"{source.name} has duplicate participant identifiers")
        current_participants = participants.astype(str).tolist()

        if participant_order is None:
            participant_order = current_participants
            stimulus_filenames = image_columns
            stimulus_image_ids = image_ids
        else:
            if set(current_participants) != set(participant_order):
                raise ValueError(f"{source.name} has a different participant set")
            if image_columns != stimulus_filenames:
                raise ValueError(f"{source.name} has different or reordered stimulus columns")
            frame = frame.set_index(participant_column).loc[participant_order].reset_index()

        numeric = _validated_scores(
            frame[image_columns],
            context=source.name,
            score_min=score_min,
            score_max=score_max,
        )
        frame.loc[:, image_columns] = numeric
        measure_long = frame.melt(
            id_vars=[participant_column],
            value_vars=image_columns,
            var_name="stimulus_filename",
            value_name=measure,
        ).rename(columns={participant_column: "rater_id"})
        measure_long["rater_id"] = measure_long["rater_id"].astype(str)
        measure_long["image_id"] = measure_long["stimulus_filename"].map(
            lambda value: Path(value).stem
        )

        if result is None:
            result = measure_long[["rater_id", "image_id", "stimulus_filename", measure]]
        else:
            result = result.merge(
                measure_long[["rater_id", "stimulus_filename", measure]],
                on=["rater_id", "stimulus_filename"],
                how="inner",
                validate="one_to_one",
            )

        values = numeric.stack().dropna()
        response_counts = numeric.notna().sum(axis=1)
        unique_response_counts = numeric.nunique(axis=1, dropna=True)
        input_metadata[measure] = {
            "path": str(source),
            "sha256": image_sha256(source),
        }
        measure_summaries[measure] = {
            "nonmissing": int(numeric.notna().sum().sum()),
            "missing": int(numeric.isna().sum().sum()),
            "observed_min": float(values.min()) if not values.empty else None,
            "observed_max": float(values.max()) if not values.empty else None,
            "all_missing_rater_ids": frame.loc[response_counts.eq(0), participant_column]
            .astype(str)
            .tolist(),
            "constant_response_rater_ids": frame.loc[
                response_counts.gt(0) & unique_response_counts.le(1), participant_column
            ]
            .astype(str)
            .tolist(),
        }

    if result is None or participant_order is None or stimulus_image_ids is None:
        raise RuntimeError("Study rating import produced no rows")
    comparison_columns = {}
    for measure in STUDY_RATING_FILES:
        comparison_column = f"{measure}_vlm_scale"
        result[comparison_column] = target_score_min + (
            (result[measure] - score_min)
            * (target_score_max - target_score_min)
            / (score_max - score_min)
        )
        comparison_columns[comparison_column] = {
            "source_column": measure,
            "source_range": {"minimum": score_min, "maximum": score_max},
            "target_range": {
                "minimum": target_score_min,
                "maximum": target_score_max,
            },
            "transformation": (
                "target_min + (value - source_min) * "
                "(target_max - target_min) / (source_max - source_min)"
            ),
        }
    if manifest_path is not None:
        _validate_manifest_image_ids(manifest_path, stimulus_image_ids)

    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    metadata_path = destination.with_name(f"{destination.stem}.metadata.json")
    prompts_path = ratings_root / STUDY_PROMPTS_FILE
    prompts_metadata = (
        {"path": str(prompts_path), "sha256": image_sha256(prompts_path)}
        if prompts_path.is_file()
        else None
    )
    manifest_metadata = None
    if manifest_path is not None:
        resolved_manifest = Path(manifest_path).expanduser().resolve()
        manifest_metadata = {
            "path": str(resolved_manifest),
            "sha256": image_sha256(resolved_manifest),
        }
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "created_at": utc_now(),
                "participant_column": participant_column,
                "participants": len(participant_order),
                "images": len(stimulus_image_ids),
                "participant_image_rows": len(result),
                "complete_participant_image_rows": int(
                    result[list(STUDY_RATING_FILES)].notna().all(axis=1).sum()
                ),
                "all_measures_missing_participant_image_rows": int(
                    result[list(STUDY_RATING_FILES)].isna().all(axis=1).sum()
                ),
                "expected_score_range": {"minimum": score_min, "maximum": score_max},
                "comparison_columns": comparison_columns,
                "measures": measure_summaries,
                "inputs": input_metadata,
                "study_prompts": prompts_metadata,
                "manifest": manifest_metadata,
                "output": {"path": str(destination), "sha256": image_sha256(destination)},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


def _csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        try:
            return next(csv.reader(handle))
        except StopIteration as exc:
            raise ValueError(f"Study rating file is empty: {path}") from exc


def _stimulus_image_ids(columns: list[str], context: str) -> list[str]:
    image_ids = []
    for column in columns:
        stimulus_path = Path(column)
        if stimulus_path.name != column or stimulus_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"{context} has an invalid stimulus filename column: {column!r}")
        image_ids.append(stimulus_path.stem)
    folded = [image_id.casefold() for image_id in image_ids]
    if len(folded) != len(set(folded)):
        raise ValueError(f"{context} has duplicate stimulus ids after removing extensions")
    return image_ids


def _validated_scores(
    values: pd.DataFrame,
    *,
    context: str,
    score_min: float,
    score_max: float,
) -> pd.DataFrame:
    numeric = values.apply(pd.to_numeric, errors="coerce")
    text = values.astype("string")
    nonblank = text.notna() & text.apply(lambda column: column.str.strip().ne(""))
    malformed = nonblank & numeric.isna()
    if malformed.any().any():
        raise ValueError(f"{context} contains {int(malformed.sum().sum())} non-numeric ratings")
    nonfinite = numeric.notna() & ~np.isfinite(numeric)
    if nonfinite.any().any():
        raise ValueError(f"{context} contains non-finite ratings")
    outside = numeric.notna() & ((numeric < score_min) | (numeric > score_max))
    if outside.any().any():
        raise ValueError(
            f"{context} contains {int(outside.sum().sum())} ratings outside "
            f"[{score_min}, {score_max}]"
        )
    return numeric


def _validate_manifest_image_ids(manifest_path: str | Path, image_ids: list[str]) -> None:
    resolved = Path(manifest_path).expanduser().resolve()
    manifest = pd.read_csv(resolved, dtype={"image_id": "string"})
    if "image_id" not in manifest.columns:
        raise ValueError(f"Manifest {resolved} is missing image_id")
    ids = manifest["image_id"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"Manifest {resolved} has missing or duplicate image_id values")
    manifest_ids = set(ids.astype(str))
    rating_ids = set(image_ids)
    if manifest_ids != rating_ids:
        missing = sorted(manifest_ids - rating_ids)[:5]
        unexpected = sorted(rating_ids - manifest_ids)[:5]
        raise ValueError(
            "Study rating image ids do not match the manifest; "
            f"missing examples={missing}, unexpected examples={unexpected}"
        )
