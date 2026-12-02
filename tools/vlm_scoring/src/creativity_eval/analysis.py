from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from .config import ExperimentConfig
from .data import image_sha256, join_human_ratings, load_manifest, manifest_image_hashes
from .prediction_records import (
    ensure_current_execution_compatible,
    expected_prediction_keys,
    is_inference_complete,
    is_valid_response,
    read_prediction_attempts,
    validate_and_index_attempts,
)
from .utils import utc_now

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyze(
    config: ExperimentConfig,
    *,
    allow_partial: bool = False,
    ratings_csv: str | Path | None = None,
    rating_id_column: str = "image_id",
    rating_column: str = "human_rating",
    rating_join_column: str = "image_id",
    allow_partial_ratings: bool = False,
) -> pd.DataFrame:
    metadata_path = config.run_dir / "run_metadata.json"
    if not metadata_path.exists():
        raise ValueError(f"Run metadata not found at {metadata_path}; run evaluation first")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("config_fingerprint") != config.fingerprint:
        raise ValueError("The analysis config does not match the config used for inference")
    if metadata.get("manifest_sha256") != image_sha256(config.manifest):
        raise ValueError("The manifest changed after inference; restore it or use a new run name")
    ratings_path = Path(ratings_csv).expanduser().resolve() if ratings_csv is not None else None
    prompt_rating_columns = {
        prompt.id: (
            prompt.human_rating_column
            or (rating_column if ratings_path is not None else config.human_rating_column)
        )
        for prompt in config.prompts
    }
    rating_columns = tuple(dict.fromkeys(prompt_rating_columns.values()))
    if ratings_path is None and set(rating_columns) != {config.human_rating_column}:
        raise ValueError(
            "Prompt-specific human_rating_column values require --ratings-csv; embedded "
            f"manifest analysis only supports data.human_rating_column "
            f"'{config.human_rating_column}'"
        )
    manifest = load_manifest(
        config.manifest,
        config.human_rating_column,
        require_human_ratings=ratings_path is None,
    )
    if ratings_path is not None:
        for source_column in rating_columns:
            manifest = join_human_ratings(
                manifest,
                ratings_path,
                rating_id_column=rating_id_column,
                rating_column=source_column,
                manifest_join_column=rating_join_column,
                output_column=source_column,
            )
        rated_images_by_column = {
            column: int(manifest[column].notna().sum()) for column in rating_columns
        }
        for source_column, count in rated_images_by_column.items():
            if count < 2:
                raise ValueError(
                    f"External human rating column '{source_column}' must match at least two "
                    "manifest images for analysis"
                )
            if count != len(manifest) and not allow_partial_ratings:
                raise ValueError(
                    f"External human ratings in column '{source_column}' cover {count} of "
                    f"{len(manifest)} images; provide complete ratings or explicitly use "
                    "--allow-partial-ratings"
                )
        ratings_metadata_path = ratings_path.with_name(f"{ratings_path.stem}.metadata.json")
        ratings_sha256 = image_sha256(ratings_path)
        ratings_metadata = None
        if ratings_metadata_path.is_file():
            ratings_metadata_payload = json.loads(ratings_metadata_path.read_text(encoding="utf-8"))
            recorded_output_hash = ratings_metadata_payload.get("output", {}).get("sha256")
            if recorded_output_hash is not None and recorded_output_hash != ratings_sha256:
                raise ValueError(
                    f"Ratings metadata {ratings_metadata_path} does not match {ratings_path}"
                )
            ratings_metadata = {
                "path": str(ratings_metadata_path),
                "sha256": image_sha256(ratings_metadata_path),
            }
        ratings_input = {
            "source": "external_csv",
            "path": str(ratings_path),
            "sha256": ratings_sha256,
            "metadata": ratings_metadata,
            "rating_id_column": rating_id_column,
            "rating_column": rating_columns[0] if len(rating_columns) == 1 else None,
            "rating_columns": list(rating_columns),
            "rating_columns_by_prompt": prompt_rating_columns,
            "manifest_join_column": rating_join_column,
            "output_column": config.human_rating_column,
        }
    else:
        rated_images_by_column = {
            config.human_rating_column: int(manifest[config.human_rating_column].notna().sum())
        }
        ratings_input = {
            "source": "manifest",
            "path": None,
            "sha256": None,
            "metadata": None,
            "rating_id_column": None,
            "rating_column": config.human_rating_column,
            "rating_columns": [config.human_rating_column],
            "rating_columns_by_prompt": prompt_rating_columns,
            "manifest_join_column": None,
            "output_column": config.human_rating_column,
        }
    rated_images = int(manifest[list(rating_columns)].notna().all(axis=1).sum())

    prediction_dir = config.run_dir / "predictions"
    records = read_prediction_attempts(prediction_dir)
    if not records:
        raise ValueError(f"No prediction shards found below {prediction_dir}")
    image_hashes = manifest_image_hashes(manifest)
    manifest = manifest.copy()
    # Use hashes verified from the actual files for duplicate handling. Imported manifests
    # already carry this column; generic manifests gain it here without changing their source.
    manifest["content_sha256"] = manifest["image_id"].map(image_hashes)
    latest, _ = validate_and_index_attempts(
        records, config, manifest, current_image_hashes=image_hashes
    )
    ensure_current_execution_compatible(records)
    expected_keys = expected_prediction_keys(config, manifest)
    missing_keys = expected_keys - set(latest)
    inference_failed_keys = {
        key for key, record in latest.items() if not is_inference_complete(record)
    }
    parse_invalid_keys = {
        key
        for key, record in latest.items()
        if is_inference_complete(record) and not is_valid_response(record)
    }
    if not allow_partial and (missing_keys or inference_failed_keys):
        raise ValueError(
            f"Prediction matrix is incomplete: {len(missing_keys)} missing and "
            f"{len(inference_failed_keys)} inference-failed keys. Resume evaluation or use "
            "--allow-partial "
            "for an explicitly partial exploratory analysis."
        )

    raw = pd.DataFrame(records)
    latest_frame = pd.DataFrame(list(latest.values()))

    valid = latest_frame.loc[
        latest_frame["inference_error"].isna()
        & latest_frame["parse_error"].isna()
        & latest_frame["score"].notna()
    ].copy()
    valid["score"] = pd.to_numeric(valid["score"], errors="coerce")
    averaged = valid.groupby(["model_id", "prompt_id", "image_id"], as_index=False).agg(
        vlm_score=("score", "mean"), vlm_score_sd=("score", "std"), valid_repeats=("score", "count")
    )
    manifest_for_merge = manifest.drop(columns=["resolved_image_path"])
    merged = averaged.merge(manifest_for_merge, on="image_id", how="left", validate="many_to_one")
    merged = _attach_prompt_human_ratings(
        merged,
        prompt_rating_columns,
        output_column=config.human_rating_column,
    )
    metric_manifest, metric_merged = _primary_metric_subset(manifest, merged, config)

    metric_observations, headline_units = _headline_metric_units(
        metric_merged,
        config.human_rating_column,
        bootstrap_unit=config.analysis.bootstrap_unit,
        duplicate_policy=config.analysis.duplicate_policy,
    )
    rows = []
    rng = np.random.default_rng(config.run.seed)
    expected_per_combination = len(metric_manifest) * config.run.repeats
    metric_image_ids = set(metric_manifest["image_id"].astype(str))
    for model in config.models:
        for prompt in config.prompts:
            model_id, prompt_id = model.id, prompt.id
            source_column = prompt_rating_columns[prompt_id]
            rated_in_subset = int(metric_manifest[source_column].notna().sum())
            if rated_in_subset < 2:
                raise ValueError(
                    f"Prompt '{prompt_id}' needs at least two ratings from "
                    f"'{source_column}' in the headline subset"
                )
            expected_observations, expected_analysis_units = _expected_metric_counts(
                metric_manifest,
                source_column,
                duplicate_policy=config.analysis.duplicate_policy,
            )
            bootstrap_unit = config.analysis.bootstrap_unit
            observation_pair = metric_observations.loc[
                (metric_observations["model_id"] == model_id)
                & (metric_observations["prompt_id"] == prompt_id)
            ]
            pair = headline_units.loc[
                (headline_units["model_id"] == model_id)
                & (headline_units["prompt_id"] == prompt_id)
            ]
            pair = pair[["vlm_score", config.human_rating_column, bootstrap_unit]].dropna(
                subset=["vlm_score", config.human_rating_column, bootstrap_unit]
            )
            metrics = _metrics(
                pair["vlm_score"].to_numpy(), pair[config.human_rating_column].to_numpy()
            )
            ci = _bootstrap_correlations(
                pair[["vlm_score", config.human_rating_column]].to_numpy(),
                units=pair[bootstrap_unit].to_numpy(),
                samples=config.analysis.bootstrap_samples,
                confidence_level=config.analysis.confidence_level,
                rng=rng,
            )
            total_rows = latest_frame.loc[
                (latest_frame.model_id == model_id)
                & (latest_frame.prompt_id == prompt_id)
                & latest_frame.image_id.astype(str).isin(metric_image_ids)
            ]
            successful_responses = int(
                (total_rows["inference_error"].isna() & total_rows["parse_error"].isna()).sum()
            )
            rows.append(
                {
                    "model_id": model_id,
                    "prompt_id": prompt_id,
                    "human_rating_column": source_column,
                    "n_images": len(pair),
                    "n_observations": len(observation_pair),
                    "n_analysis_units": len(pair),
                    "collapsed_observations": len(observation_pair) - len(pair),
                    "expected_observations": expected_observations,
                    "expected_analysis_units": expected_analysis_units,
                    "coverage": (
                        len(observation_pair) / expected_observations
                        if expected_observations
                        else np.nan
                    ),
                    "analysis_unit_coverage": (
                        len(pair) / expected_analysis_units if expected_analysis_units else np.nan
                    ),
                    "valid_response_rate": successful_responses / expected_per_combination,
                    "split_column": config.analysis.split_column,
                    "primary_split": config.analysis.primary_split,
                    "duplicate_policy": config.analysis.duplicate_policy,
                    "bootstrap_unit": bootstrap_unit,
                    "bootstrap_units": int(pair[bootstrap_unit].nunique()),
                    **metrics,
                    **ci,
                    "mean_latency_seconds": pd.to_numeric(
                        total_rows["latency_seconds"], errors="coerce"
                    ).mean(),
                }
            )
    metrics_frame = pd.DataFrame(rows)
    metrics_frame["selection_eligible"] = _selection_eligibility(metrics_frame)
    if metrics_frame["human_rating_column"].nunique() > 1:
        metrics_frame = metrics_frame.sort_values(
            ["prompt_id", "spearman_r", "coverage", "model_id"],
            ascending=[True, False, False, True],
            na_position="last",
            kind="mergesort",
        )
    else:
        metrics_frame = metrics_frame.sort_values(
            ["spearman_r", "coverage", "prompt_id", "model_id"],
            ascending=[False, False, True, True],
            na_position="last",
            kind="mergesort",
        )

    analysis_dir = config.run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "analysis_inputs.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "run_name": config.run.name,
                "config_fingerprint": config.fingerprint,
                "manifest": {
                    "path": str(config.manifest),
                    "sha256": image_sha256(config.manifest),
                },
                "ratings": ratings_input,
                "matched_images": rated_images,
                "unrated_images": int(len(manifest) - rated_images),
                "matched_images_by_rating_column": rated_images_by_column,
                "unrated_images_by_rating_column": {
                    column: int(len(manifest) - count)
                    for column, count in rated_images_by_column.items()
                },
                "partial_ratings_allowed": allow_partial_ratings,
                "created_at": utc_now(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    raw.to_csv(analysis_dir / "all_responses.csv", index=False)
    latest_frame.to_csv(analysis_dir / "latest_responses.csv", index=False)
    merged.to_csv(analysis_dir / "image_level_scores.csv", index=False)
    headline_units.to_csv(analysis_dir / "headline_analysis_units.csv", index=False)
    metrics_frame.to_csv(analysis_dir / "metrics.csv", index=False)
    _best_models_by_prompt(metrics_frame).to_csv(
        analysis_dir / "best_model_by_prompt.csv", index=False
    )
    subgroups = dict.fromkeys(("generation", config.analysis.split_column, "experiment_id"))
    for subgroup in subgroups:
        if subgroup in merged.columns:
            _subgroup_metrics(
                merged,
                config.human_rating_column,
                subgroup,
                headline_duplicate_policy=config.analysis.duplicate_policy,
            ).to_csv(analysis_dir / f"metrics_by_{subgroup}.csv", index=False)
    _dataset_summary(
        manifest,
        prompt_rating_columns,
        duplicate_policy=config.analysis.duplicate_policy,
        metric_manifest=metric_manifest,
        split_column=config.analysis.split_column,
        primary_split=config.analysis.primary_split,
    ).to_json(analysis_dir / "dataset_summary.json", indent=2)
    (analysis_dir / "prediction_completeness.json").write_text(
        json.dumps(
            {
                "expected": len(expected_keys),
                "latest_records": len(latest),
                "attempts": len(records),
                "inference_complete": len(latest) - len(inference_failed_keys),
                "valid_responses": len(latest)
                - len(inference_failed_keys)
                - len(parse_invalid_keys),
                "parse_invalid": len(parse_invalid_keys),
                "inference_failed": len(inference_failed_keys),
                "missing": len(missing_keys),
                "partial_analysis": allow_partial,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _plot_heatmap(metrics_frame, analysis_dir / "spearman_heatmap.png")
    _plot_best_scatter(
        headline_units,
        metrics_frame,
        config.human_rating_column,
        analysis_dir / "best_scatter.png",
    )
    if metrics_frame["human_rating_column"].nunique() > 1:
        for prompt_id in metrics_frame["prompt_id"].unique():
            _plot_best_scatter(
                headline_units.loc[headline_units["prompt_id"] == prompt_id],
                metrics_frame.loc[metrics_frame["prompt_id"] == prompt_id],
                config.human_rating_column,
                analysis_dir / f"best_scatter__{prompt_id}.png",
            )
    _write_report(metrics_frame, analysis_dir / "report.md", config)
    return metrics_frame


def _attach_prompt_human_ratings(
    merged: pd.DataFrame,
    rating_columns_by_prompt: dict[str, str],
    *,
    output_column: str,
) -> pd.DataFrame:
    """Attach one canonical human target selected independently for each prompt."""
    missing = set(rating_columns_by_prompt.values()) - set(merged.columns)
    if missing:
        raise ValueError(
            "Human rating columns are absent after joining ratings: " + ", ".join(sorted(missing))
        )

    result = merged.copy()
    source_values = {
        column: result[column].copy() for column in set(rating_columns_by_prompt.values())
    }
    source_sd = {
        column: result.get(f"{column}_sd", pd.Series(np.nan, index=result.index)).copy()
        for column in source_values
    }
    source_n = {
        column: result.get(f"{column}_n", pd.Series(np.nan, index=result.index)).copy()
        for column in source_values
    }
    result["human_rating_source_column"] = result["prompt_id"].map(rating_columns_by_prompt)
    if result["human_rating_source_column"].isna().any():
        unknown = sorted(
            result.loc[result["human_rating_source_column"].isna(), "prompt_id"]
            .astype(str)
            .unique()
        )
        raise ValueError(f"No human rating mapping for prompt(s): {', '.join(unknown)}")

    matched = pd.Series(np.nan, index=result.index, dtype=float)
    matched_sd = pd.Series(np.nan, index=result.index, dtype=float)
    matched_n = pd.Series(np.nan, index=result.index, dtype=float)
    for prompt_id, source_column in rating_columns_by_prompt.items():
        selected = result["prompt_id"].eq(prompt_id)
        matched.loc[selected] = source_values[source_column].loc[selected]
        matched_sd.loc[selected] = source_sd[source_column].loc[selected]
        matched_n.loc[selected] = source_n[source_column].loc[selected]
    result[output_column] = matched
    result[f"{output_column}_sd"] = matched_sd
    result[f"{output_column}_n"] = matched_n
    return result


def _selection_eligibility(metrics: pd.DataFrame) -> pd.Series:
    """Return combinations safe to label as winners in automatic summaries."""
    required = {
        "spearman_r",
        "coverage",
        "analysis_unit_coverage",
        "valid_response_rate",
    }
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(
            "Cannot determine model-selection eligibility without metric column(s): "
            + ", ".join(sorted(missing))
        )
    spearman = pd.to_numeric(metrics["spearman_r"], errors="coerce")
    return pd.Series(
        np.isfinite(spearman)
        & np.isclose(pd.to_numeric(metrics["coverage"], errors="coerce"), 1.0)
        & np.isclose(pd.to_numeric(metrics["analysis_unit_coverage"], errors="coerce"), 1.0)
        & np.isclose(pd.to_numeric(metrics["valid_response_rate"], errors="coerce"), 1.0),
        index=metrics.index,
        dtype=bool,
    )


def _best_models_by_prompt(metrics: pd.DataFrame) -> pd.DataFrame:
    """Select one deterministic, fully observed finite-correlation winner per prompt."""
    eligible = metrics.loc[_selection_eligibility(metrics)].copy()
    return (
        eligible.sort_values(
            ["prompt_id", "spearman_r", "model_id"],
            ascending=[True, False, True],
            na_position="last",
            kind="mergesort",
        )
        .groupby("prompt_id", sort=False, as_index=False)
        .head(1)
        .reset_index(drop=True)
    )


def _primary_metric_subset(
    manifest: pd.DataFrame, merged: pd.DataFrame, config: ExperimentConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary_split = config.analysis.primary_split
    if primary_split is None:
        return manifest, merged
    split_column = config.analysis.split_column
    if split_column not in manifest.columns:
        raise ValueError(
            f"Configured analysis.split_column '{split_column}' is absent from the manifest"
        )
    split_values = manifest[split_column].astype("string")
    unassigned = split_values.isna() | split_values.str.strip().eq("")
    if unassigned.any():
        raise ValueError(
            f"Configured analysis.split_column '{split_column}' has {int(unassigned.sum())} "
            "unassigned manifest rows"
        )
    if "experiment_id" in manifest.columns:
        experiment_values = manifest["experiment_id"].astype("string")
        assigned_experiments = manifest.loc[
            experiment_values.notna() & experiment_values.str.strip().ne("")
        ].assign(_analysis_split=split_values)
        experiment_splits = assigned_experiments.groupby("experiment_id")[
            "_analysis_split"
        ].nunique()
        mixed = experiment_splits[experiment_splits > 1]
        if not mixed.empty:
            examples = mixed.index.astype(str).tolist()[:5]
            raise ValueError(
                "Development/test labels must keep each experiment_id in one split; "
                f"mixed examples: {examples}"
            )
    available = sorted(split_values.dropna().unique().astype(str).tolist())
    metric_manifest = manifest.loc[(split_values == primary_split).fillna(False)].copy()
    if metric_manifest.empty:
        raise ValueError(
            f"analysis.primary_split '{primary_split}' has no rows in '{split_column}'; "
            f"available values: {available}"
        )
    metric_ids = set(metric_manifest["image_id"].astype(str))
    metric_merged = merged.loc[merged["image_id"].astype(str).isin(metric_ids)].copy()
    return metric_manifest, metric_merged


def _headline_metric_units(
    merged: pd.DataFrame,
    human_col: str,
    *,
    bootstrap_unit: str,
    duplicate_policy: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"model_id", "prompt_id", "image_id", "vlm_score", human_col, bootstrap_unit}
    if duplicate_policy == "collapse_within_experiment":
        required.update({"experiment_id", "content_sha256"})
    missing = required - set(merged.columns)
    if missing:
        if bootstrap_unit in missing:
            raise ValueError(
                f"Configured analysis.bootstrap_unit '{bootstrap_unit}' is absent from the manifest"
            )
        raise ValueError(
            f"analysis.duplicate_policy '{duplicate_policy}' requires manifest column(s): "
            f"{', '.join(sorted(missing))}"
        )

    observations = merged.dropna(subset=["vlm_score", human_col]).copy()
    if duplicate_policy == "collapse_within_experiment":
        _validate_collapse_keys(observations, "rated observations")
    observations = observations.dropna(subset=[bootstrap_unit]).copy()

    retained_columns = list(
        dict.fromkeys(
            [
                "model_id",
                "prompt_id",
                "image_id",
                "experiment_id",
                "content_sha256",
                "vlm_score",
                human_col,
                "human_rating_source_column",
                bootstrap_unit,
            ]
        )
    )
    retained_columns = [column for column in retained_columns if column in observations.columns]
    if duplicate_policy == "retain":
        units = observations[retained_columns].copy()
        units["analysis_unit_id"] = units["image_id"].astype(str)
        units["analysis_observation_count"] = 1
        units["member_image_ids"] = units["image_id"].map(lambda value: json.dumps([str(value)]))
        return observations, units

    records = []
    collapse_columns = ["model_id", "prompt_id", "experiment_id", "content_sha256"]
    for keys, duplicates in observations.groupby(collapse_columns, sort=False, dropna=False):
        bootstrap_values = pd.unique(duplicates[bootstrap_unit])
        if len(bootstrap_values) != 1:
            experiment_id, content_hash = keys[2], keys[3]
            raise ValueError(
                f"analysis.bootstrap_unit '{bootstrap_unit}' varies within collapsed content "
                f"for experiment '{experiment_id}' and hash '{content_hash}'. Use a unit that "
                "is constant within duplicate groups, normally experiment_id."
            )
        model_id, prompt_id, experiment_id, content_hash = keys
        record = {
            "model_id": model_id,
            "prompt_id": prompt_id,
            "experiment_id": experiment_id,
            "content_sha256": content_hash,
            "vlm_score": duplicates["vlm_score"].mean(),
            human_col: duplicates[human_col].mean(),
            bootstrap_unit: bootstrap_values[0],
            "analysis_unit_id": f"{experiment_id}::{content_hash}",
            "analysis_observation_count": len(duplicates),
            "member_image_ids": json.dumps(sorted(duplicates["image_id"].astype(str).tolist())),
        }
        if "human_rating_source_column" in duplicates:
            record["human_rating_source_column"] = duplicates["human_rating_source_column"].iloc[0]
        records.append(record)
    unit_columns = list(
        dict.fromkeys(
            collapse_columns
            + [
                "vlm_score",
                human_col,
                "human_rating_source_column",
                bootstrap_unit,
                "analysis_unit_id",
                "analysis_observation_count",
                "member_image_ids",
            ]
        )
    )
    return observations, pd.DataFrame.from_records(records, columns=unit_columns)


def _expected_metric_counts(
    manifest: pd.DataFrame, human_col: str, *, duplicate_policy: str
) -> tuple[int, int]:
    rated = manifest.loc[manifest[human_col].notna()].copy()
    expected_observations = len(rated)
    if duplicate_policy == "retain":
        return expected_observations, expected_observations
    _validate_collapse_keys(rated, "human-rated manifest rows")
    expected_units = len(rated.drop_duplicates(["experiment_id", "content_sha256"]))
    return expected_observations, expected_units


def _validate_collapse_keys(frame: pd.DataFrame, context: str) -> None:
    required = {"experiment_id", "content_sha256"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "analysis.duplicate_policy 'collapse_within_experiment' requires manifest "
            f"column(s): {', '.join(sorted(missing))}"
        )
    for column in sorted(required):
        values = frame[column]
        invalid = values.isna() | values.astype(str).str.strip().eq("")
        if invalid.any():
            raise ValueError(
                "analysis.duplicate_policy 'collapse_within_experiment' requires non-empty "
                f"'{column}' values for all {context}"
            )


def _subgroup_metrics(
    merged: pd.DataFrame,
    human_col: str,
    subgroup: str,
    *,
    headline_duplicate_policy: str,
) -> pd.DataFrame:
    rows = []
    for (model_id, prompt_id, subgroup_value), group in merged.groupby(
        ["model_id", "prompt_id", subgroup], dropna=False
    ):
        pair = group[["vlm_score", human_col]].dropna()
        rows.append(
            {
                "model_id": model_id,
                "prompt_id": prompt_id,
                "human_rating_column": (
                    group["human_rating_source_column"].iloc[0]
                    if "human_rating_source_column" in group
                    else human_col
                ),
                subgroup: subgroup_value,
                "n_images": len(pair),
                "analysis_level": "observation",
                "duplicate_policy": "retain",
                "headline_duplicate_policy": headline_duplicate_policy,
                **_metrics(pair["vlm_score"].to_numpy(), pair[human_col].to_numpy()),
                "mean_vlm_score": pair["vlm_score"].mean(),
                "mean_human_rating": pair[human_col].mean(),
            }
        )
    return pd.DataFrame(rows)


def _dataset_summary(
    manifest: pd.DataFrame,
    rating_columns_by_prompt: dict[str, str],
    *,
    duplicate_policy: str,
    metric_manifest: pd.DataFrame,
    split_column: str,
    primary_split: str | None,
) -> pd.Series:
    content_hashes = manifest.get("content_sha256", pd.Series(dtype=str)).dropna()
    rating_columns = tuple(dict.fromkeys(rating_columns_by_prompt.values()))
    rated_images_by_column = {
        column: int(manifest[column].notna().sum()) for column in rating_columns
    }
    expected_by_column = {
        column: _expected_metric_counts(metric_manifest, column, duplicate_policy=duplicate_policy)
        for column in rating_columns
    }
    observation_counts = {column: counts[0] for column, counts in expected_by_column.items()}
    unit_counts = {column: counts[1] for column, counts in expected_by_column.items()}
    collapsed_counts = {
        column: observation_counts[column] - unit_counts[column] for column in rating_columns
    }

    def common_or_none(values: dict[str, int]) -> int | None:
        unique = set(values.values())
        return next(iter(unique)) if len(unique) == 1 else None

    summary = {
        "images": len(manifest),
        "human_rated_images": int(manifest[list(rating_columns)].notna().all(axis=1).sum()),
        "human_rated_images_by_column": rated_images_by_column,
        "human_rating_columns_by_prompt": rating_columns_by_prompt,
        "unique_image_content": int(content_hashes.nunique()) if len(content_hashes) else None,
        "duplicate_content_observations": (
            int(len(content_hashes) - content_hashes.nunique()) if len(content_hashes) else None
        ),
        "headline_duplicate_policy": duplicate_policy,
        "headline_expected_observations": common_or_none(observation_counts),
        "headline_expected_analysis_units": common_or_none(unit_counts),
        "headline_collapsed_observations": common_or_none(collapsed_counts),
        "headline_expected_observations_by_column": observation_counts,
        "headline_expected_analysis_units_by_column": unit_counts,
        "headline_collapsed_observations_by_column": collapsed_counts,
        "headline_split_column": split_column,
        "headline_primary_split": primary_split,
    }
    if {"experiment_id", "content_sha256"}.issubset(manifest.columns):
        within_experiment = manifest.dropna(subset=["experiment_id", "content_sha256"])
        unique_within_experiment = within_experiment.drop_duplicates(
            ["experiment_id", "content_sha256"]
        )
        summary["unique_content_within_experiment"] = len(unique_within_experiment)
        summary["duplicate_content_observations_within_experiment"] = len(within_experiment) - len(
            unique_within_experiment
        )
    for column in ("experiment_id", "generation", "generation_prompt"):
        if column in manifest.columns:
            summary[f"unique_{column}"] = int(manifest[column].nunique(dropna=True))
    return pd.Series(summary)


def _metrics(predicted: np.ndarray, human: np.ndarray) -> dict[str, float]:
    if len(predicted) < 2:
        return {"pearson_r": np.nan, "spearman_r": np.nan, "mae": np.nan, "rmse": np.nan}
    pearson = (
        stats.pearsonr(predicted, human).statistic
        if np.std(predicted) and np.std(human)
        else np.nan
    )
    spearman = (
        stats.spearmanr(predicted, human).statistic
        if np.std(predicted) and np.std(human)
        else np.nan
    )
    error = predicted - human
    return {
        "pearson_r": float(pearson),
        "spearman_r": float(spearman),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }


def _bootstrap_correlations(
    pairs: np.ndarray,
    units: np.ndarray,
    samples: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    unique_units = pd.unique(units)
    if len(pairs) < 3 or len(unique_units) < 2 or samples <= 0:
        return {
            "pearson_ci_low": np.nan,
            "pearson_ci_high": np.nan,
            "spearman_ci_low": np.nan,
            "spearman_ci_high": np.nan,
        }
    values = {"pearson": [], "spearman": []}
    unit_indices = {unit: np.flatnonzero(units == unit) for unit in unique_units}
    for _ in range(samples):
        sampled_units = rng.choice(unique_units, size=len(unique_units), replace=True)
        sample_indices = np.concatenate([unit_indices[unit] for unit in sampled_units])
        sample = pairs[sample_indices]
        result = _metrics(sample[:, 0], sample[:, 1])
        if np.isfinite(result["pearson_r"]):
            values["pearson"].append(result["pearson_r"])
        if np.isfinite(result["spearman_r"]):
            values["spearman"].append(result["spearman_r"])
    alpha = (1 - confidence_level) / 2

    def interval(name: str) -> tuple[float, float]:
        if not values[name]:
            return np.nan, np.nan
        return tuple(np.quantile(values[name], [alpha, 1 - alpha]))

    pearson_low, pearson_high = interval("pearson")
    spearman_low, spearman_high = interval("spearman")
    return {
        "pearson_ci_low": pearson_low,
        "pearson_ci_high": pearson_high,
        "spearman_ci_low": spearman_low,
        "spearman_ci_high": spearman_high,
    }


def _plot_heatmap(metrics: pd.DataFrame, path: Path) -> None:
    table = metrics.pivot(index="model_id", columns="prompt_id", values="spearman_r")
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(table.columns)), max(3.5, 0.8 * len(table))))
    image = ax.imshow(table.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_title("Spearman correlation with corresponding human ratings")
    for row in range(len(table.index)):
        for col in range(len(table.columns)):
            value = table.iloc[row, col]
            ax.text(col, row, "NA" if pd.isna(value) else f"{value:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Spearman r")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_best_scatter(
    merged: pd.DataFrame, metrics: pd.DataFrame, human_col: str, path: Path
) -> None:
    valid_metrics = metrics.loc[_selection_eligibility(metrics)]
    if valid_metrics.empty:
        path.unlink(missing_ok=True)
        return
    best = valid_metrics.sort_values(
        ["spearman_r", "model_id", "prompt_id"],
        ascending=[False, True, True],
        kind="mergesort",
    ).iloc[0]
    subset = merged.loc[
        (merged.model_id == best.model_id) & (merged.prompt_id == best.prompt_id)
    ].dropna(subset=["vlm_score", human_col])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(subset[human_col], subset["vlm_score"], alpha=0.75)
    ax.set_xlabel(f"Mean human rating ({best.human_rating_column})")
    ax.set_ylabel("Mean VLM rating")
    ax.set_title(f"Best rank correlation: {best.model_id} / {best.prompt_id}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_report(metrics: pd.DataFrame, path: Path, config: ExperimentConfig) -> None:
    subset_note = (
        f"Headline subset: `{config.analysis.split_column} == {config.analysis.primary_split}`."
        if config.analysis.primary_split is not None
        else "Headline subset: all human-rated manifest rows (pooled exploratory analysis)."
    )
    columns = [
        "model_id",
        "prompt_id",
        "human_rating_column",
        "duplicate_policy",
        "n_observations",
        "n_analysis_units",
        "collapsed_observations",
        "coverage",
        "analysis_unit_coverage",
        "valid_response_rate",
        "selection_eligible",
        "bootstrap_unit",
        "bootstrap_units",
        "pearson_r",
        "spearman_r",
        "mae",
        "rmse",
        "mean_latency_seconds",
    ]
    multiple_targets = metrics["human_rating_column"].nunique() > 1
    ordered = (
        metrics.sort_values(
            ["prompt_id", "spearman_r", "coverage"],
            ascending=[True, False, False],
            na_position="last",
        )
        if multiple_targets
        else metrics
    )
    display = ordered[columns].copy()
    numeric = display.select_dtypes(include="number").columns
    display[numeric] = display[numeric].round(4)
    lines = [
        f"# Analysis: {config.run.name}",
        "",
        (
            "Combinations are grouped by prompt and ordered by Spearman rank correlation within "
            "each prompt. Bootstrap confidence intervals are available in `metrics.csv`."
            if multiple_targets
            else (
                "Combinations are ordered by Spearman rank correlation, then coverage. "
                "Bootstrap confidence intervals are available in `metrics.csv`."
            )
        ),
        (
            "Each prompt is compared only with its configured `human_rating_column`. When rows "
            "target different constructs, compare models within a prompt rather than treating "
            "rows across prompt groups as a single prompt competition."
        ),
        subset_note,
        (
            f"Headline duplicate policy: `{config.analysis.duplicate_policy}`. Observation-level "
            "scores remain in `image_level_scores.csv`; the exact rows used for headline metrics "
            "are in `headline_analysis_units.csv`."
        ),
        "",
        display.to_markdown(index=False),
        "",
        "## Interpretation notes",
        "",
        "- Prefer combinations with high correlation *and* high coverage/valid response rate.",
        (
            "- Automatic winner files require finite Spearman correlation, complete available-"
            "pair coverage, complete analysis-unit coverage, and a 100% valid-response rate; "
            "this is recorded in `selection_eligible`."
        ),
        (
            "- `n_observations` counts rated image observations; `n_analysis_units` counts rows "
            "after the configured duplicate policy."
        ),
        (
            "- Generation, split, and experiment subgroup tables retain observation-level rows; "
            "their policy columns make that distinction explicit."
        ),
        "- Pearson measures linear agreement; Spearman measures agreement in ranking.",
        "- The human-rating target used for every row is recorded in `human_rating_column`.",
        "- MAE/RMSE are scale-dependent and are most useful when human and VLM scales match.",
        "- Use a held-out image subset before making a final model/prompt selection.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
