from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from .data import IMAGE_SUFFIXES, image_sha256, join_human_ratings

GENERATION_STATE_COLUMNS = {
    "generation",
    "candidate_id",
    "start_gen",
    "end_gen",
    "parent_1",
    "parent_2",
    "fitness",
    "global_score",
    "prompt_fidelty",  # Spelling in Image_generation's persisted CSV contract.
    "diversity_score",
    "score_name",
    "score_value",
    "caption",
    "file_name",
}

REQUIRED_CONFIG_FIELDS = {
    "num_generations",
    "population_size",
    "prompt",
    "generative_model",
    "random_seed",
}

CONFIG_FIELDS = {
    "num_generations": "generation_num_generations",
    "population_size": "generation_population_size",
    "batch_size": "generation_batch_size",
    "prompt": "generation_prompt",
    "generative_model": "generation_model",
    "selector": "generation_selector",
    "mutator": "generation_mutator",
    "crossover_function": "generation_crossover_function",
    "initial_mutation_rate": "generation_initial_mutation_rate",
    "crossover_rate": "generation_crossover_rate",
    "elitism_count": "generation_elitism_count",
    "evaluator": "generation_evaluator",
    "random_seed": "experiment_seed",
    "timestamp": "generation_timestamp",
    "result_path": "generation_result_path",
    "stat_path": "generation_stat_path",
}

MAX_IMAGE_MEMBER_BYTES = 100 * 1024 * 1024
WINDOWS_RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {
    f"{prefix}{number}" for prefix in ("com", "lpt") for number in range(1, 10)
}


def import_generation_results(
    generation_root: str | Path,
    output_path: str | Path,
    *,
    images_output_dir: str | Path | None = None,
    ratings_csv: str | Path | None = None,
    rating_id_column: str = "image_id",
    rating_column: str = "human_rating",
    rating_join_column: str = "image_id",
    allow_incomplete: bool = False,
    generation_code_commit: str | None = None,
) -> pd.DataFrame:
    """Convert Image_generation ZIP/CSV/JSON artifacts into the evaluation manifest."""
    root = Path(generation_root).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    images_dir = (
        Path(images_output_dir).expanduser().resolve()
        if images_output_dir
        else output.parent / "generation_images"
    )
    archives = _discover_archives(root)
    images_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    experiment_ids: set[str] = set()
    for archive in archives:
        experiment_id = archive.stem
        if experiment_id in experiment_ids:
            raise ValueError(
                f"Experiment id '{experiment_id}' occurs in more than one archive below {root}"
            )
        experiment_ids.add(experiment_id)
        rows.extend(
            _import_experiment(
                archive,
                experiment_id,
                images_dir,
                output.parent,
                allow_incomplete=allow_incomplete,
            )
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No generated images were imported from {root}")
    if frame["image_id"].duplicated().any():
        duplicated = frame.loc[frame["image_id"].duplicated(), "image_id"].tolist()[:5]
        raise ValueError(f"Imported image ids are not unique; examples: {duplicated}")
    frame["content_duplicate_count"] = frame.groupby("content_sha256")["image_id"].transform("size")
    if generation_code_commit:
        frame["generation_code_commit"] = generation_code_commit

    if ratings_csv:
        frame = join_human_ratings(
            frame,
            ratings_csv,
            rating_id_column=rating_id_column,
            rating_column=rating_column,
            manifest_join_column=rating_join_column,
        )
    else:
        frame["human_rating"] = pd.NA

    preferred = [
        "image_id",
        "image_path",
        "human_rating",
        "human_rating_sd",
        "human_rating_n",
        "experiment_id",
        "generation",
        "candidate_id",
        "start_generation",
        "end_generation",
        "parent_1",
        "parent_2",
        "generator_fitness",
        "generation_prompt",
        "experiment_seed",
        "content_sha256",
        "content_duplicate_count",
    ]
    ordered = [column for column in preferred if column in frame.columns]
    ordered.extend(column for column in frame.columns if column not in ordered)
    frame = frame[ordered].sort_values(
        ["experiment_id", "generation", "candidate_id", "image_id"], kind="stable"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f".{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, output)
    return frame


def _discover_archives(root: Path) -> list[Path]:
    if root.is_file():
        archives = [root] if root.suffix.lower() == ".zip" else []
    elif root.is_dir():
        archives = sorted(root.rglob("*.zip"))
    else:
        raise FileNotFoundError(f"Generation result path not found: {root}")
    if not archives:
        raise ValueError(f"No generation ZIP archives found at {root}")
    missing_companions = [
        str(archive)
        for archive in archives
        if not archive.with_suffix(".csv").is_file() or not archive.with_suffix(".json").is_file()
    ]
    if missing_companions:
        raise FileNotFoundError(
            "Every generation ZIP needs sibling CSV and JSON files; incomplete archives: "
            + ", ".join(missing_companions[:5])
        )
    return archives


def _import_experiment(
    archive: Path,
    experiment_id: str,
    images_dir: Path,
    manifest_dir: Path,
    *,
    allow_incomplete: bool,
) -> list[dict[str, Any]]:
    state_path = archive.with_suffix(".csv")
    config_path = archive.with_suffix(".json")
    state = pd.read_csv(
        state_path,
        dtype={"candidate_id": str, "parent_1": str, "parent_2": str, "file_name": str},
        keep_default_na=False,
    )
    missing = GENERATION_STATE_COLUMNS - set(state.columns)
    if missing:
        raise ValueError(
            f"Generation state {state_path} is missing columns: {', '.join(sorted(missing))}"
        )
    if state.empty:
        raise ValueError(f"Generation state is empty: {state_path}")
    _normalize_state_numbers(state, state_path)
    if state["file_name"].duplicated().any():
        duplicated = state.loc[state["file_name"].duplicated(), "file_name"].tolist()[:5]
        raise ValueError(f"Duplicate file_name values in {state_path}: {duplicated}")

    with config_path.open("r", encoding="utf-8") as handle:
        generation_config = json.load(handle)
    if not isinstance(generation_config, dict):
        raise TypeError(f"Generation config must be a JSON object: {config_path}")
    missing_config = REQUIRED_CONFIG_FIELDS - set(generation_config)
    if missing_config:
        raise ValueError(
            f"Generation config {config_path} is missing fields: "
            f"{', '.join(sorted(missing_config))}"
        )
    _validate_expected_count(
        state, generation_config, experiment_id, allow_incomplete=allow_incomplete
    )

    archive_hash = image_sha256(archive)
    state_hash = image_sha256(state_path)
    config_hash = image_sha256(config_path)
    safe_experiment = _safe_path_component(experiment_id)
    experiment_output = images_dir / safe_experiment
    experiment_output.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive) as bundle:
        image_members = _image_members(bundle, archive)
        state_names = set(state["file_name"])
        member_names = set(image_members)
        if state_names != member_names:
            missing_images = sorted(state_names - member_names)[:5]
            missing_state = sorted(member_names - state_names)[:5]
            raise ValueError(
                f"CSV/ZIP mismatch for {experiment_id}: missing images={missing_images}, "
                f"images without state rows={missing_state}"
            )

        imported: list[dict[str, Any]] = []
        for state_index, source_row in state.iterrows():
            file_name = str(source_row["file_name"])
            _validate_filename_component(file_name, f"generation file_name in {state_path}")
            member = image_members[file_name]
            suffix = Path(PurePosixPath(member.filename).name).suffix.lower()
            destination = (experiment_output / f"{file_name}{suffix}").resolve()
            if not destination.is_relative_to(experiment_output.resolve()):
                raise ValueError(f"Generation file_name '{file_name}' escapes {experiment_output}")
            content = bundle.read(member)
            content_hash = hashlib.sha256(content).hexdigest()
            if destination.exists():
                if image_sha256(destination) != content_hash:
                    raise ValueError(f"Refusing to overwrite changed imported image: {destination}")
            else:
                temporary = destination.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_bytes(content)
                os.replace(temporary, destination)

            record: dict[str, Any] = {
                "image_id": f"{experiment_id}/{file_name}",
                "image_path": _manifest_image_path(destination, manifest_dir),
                "experiment_id": experiment_id,
                "generation": source_row["generation"],
                "candidate_id": source_row["candidate_id"],
                "start_generation": source_row["start_gen"],
                "end_generation": source_row["end_gen"],
                "parent_1": source_row["parent_1"],
                "parent_2": source_row["parent_2"],
                "generator_fitness": source_row["fitness"],
                "generator_global_score": source_row["global_score"],
                "generator_prompt_fidelity": source_row["prompt_fidelty"],
                "generator_diversity_score": source_row["diversity_score"],
                "generator_score_name": source_row["score_name"],
                "generator_score_value": source_row["score_value"],
                "generator_caption": source_row["caption"],
                "generator_file_name": file_name,
                "content_sha256": content_hash,
                "source_archive": str(archive),
                "source_archive_sha256": archive_hash,
                "source_archive_member": member.filename,
                "source_state_csv": str(state_path),
                "source_state_sha256": state_hash,
                "source_state_row": int(state_index) + 2,
                "source_config_json": str(config_path),
                "source_config_sha256": config_hash,
            }
            record.update(
                {
                    manifest_name: generation_config.get(source_name)
                    for source_name, manifest_name in CONFIG_FIELDS.items()
                }
            )
            imported.append(record)
    return imported


def _validate_expected_count(
    state: pd.DataFrame,
    generation_config: dict[str, Any],
    experiment_id: str,
    *,
    allow_incomplete: bool,
) -> None:
    population_size = _exact_config_int(
        generation_config["population_size"], "population_size", experiment_id
    )
    maximum_generation = _exact_config_int(
        generation_config["num_generations"], "num_generations", experiment_id
    )
    experiment_seed = _exact_config_int(
        generation_config["random_seed"], "random_seed", experiment_id
    )
    if population_size < 1 or maximum_generation < 0 or experiment_seed < 0:
        raise ValueError(
            f"Experiment '{experiment_id}' has invalid population, generation, or seed values"
        )
    counts = state.groupby("generation").size()
    invalid_generations = [
        int(generation)
        for generation in counts.index
        if generation < 0 or generation > maximum_generation
    ]
    if invalid_generations:
        raise ValueError(
            f"Experiment '{experiment_id}' contains out-of-range generations: {invalid_generations}"
        )
    if allow_incomplete:
        oversized = counts[counts > population_size]
        if not oversized.empty:
            raise ValueError(
                f"Experiment '{experiment_id}' exceeds population_size in generations: "
                f"{oversized.to_dict()}"
            )
        return

    expected_counts = pd.Series(
        population_size, index=pd.Index(range(maximum_generation + 1), name="generation")
    )
    actual_counts = counts.reindex(expected_counts.index, fill_value=0)
    if not actual_counts.equals(expected_counts):
        raise ValueError(
            f"Experiment '{experiment_id}' generation counts {actual_counts.to_dict()} do not "
            f"match population_size={population_size} across generations 0..{maximum_generation}. "
            "Use --allow-incomplete only when intentionally importing a partial run."
        )


def _normalize_state_numbers(state: pd.DataFrame, state_path: Path) -> None:
    for column in ("generation", "start_gen", "end_gen"):
        numeric = pd.to_numeric(state[column], errors="coerce")
        if numeric.isna().any() or (numeric % 1 != 0).any():
            raise ValueError(f"Generation state {state_path} has non-integer '{column}' values")
        state[column] = numeric.astype(int)
    if (state["start_gen"] < 0).any() or (state["start_gen"] > state["end_gen"]).any():
        raise ValueError(f"Generation state {state_path} has invalid start_gen/end_gen values")
    if (state["generation"] != state["end_gen"]).any():
        raise ValueError(f"Generation state {state_path} has generation/end_gen mismatches")


def _exact_config_int(value: Any, field: str, experiment_id: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Experiment '{experiment_id}' config field '{field}' must be an integer")
    return value


def _image_members(bundle: zipfile.ZipFile, archive: Path) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    for info in bundle.infolist():
        if info.is_dir():
            continue
        if "\\" in info.filename:
            raise ValueError(f"Unsafe backslash in archive member '{info.filename}' in {archive}")
        normalized = PurePosixPath(info.filename.lstrip("/"))
        if not normalized.parts or normalized.parts[0] != "images":
            continue
        if ".." in normalized.parts or len(normalized.parts) != 2:
            raise ValueError(f"Unsafe image archive member '{info.filename}' in {archive}")
        member_path = Path(normalized.name)
        _validate_filename_component(normalized.name, f"image archive member in {archive}")
        if member_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image archive member '{info.filename}' in {archive}")
        file_name = member_path.stem
        if not file_name or file_name in {".", ".."} or "/" in file_name or "\\" in file_name:
            raise ValueError(f"Unsafe image archive member '{info.filename}' in {archive}")
        if info.file_size <= 0 or info.file_size > MAX_IMAGE_MEMBER_BYTES:
            raise ValueError(
                f"Image archive member '{info.filename}' has invalid uncompressed size "
                f"{info.file_size} bytes in {archive}"
            )
        if file_name in members:
            raise ValueError(f"Duplicate image member '{file_name}' in {archive}")
        members[file_name] = info
    if not members:
        raise ValueError(f"No /images/* members found in generation archive {archive}")
    return members


def _safe_path_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    if not cleaned:
        cleaned = "experiment"
    if cleaned.split(".", 1)[0].casefold() in WINDOWS_RESERVED_NAMES:
        cleaned = f"experiment_{cleaned}"
    if cleaned != value:
        digest = hashlib.sha256(value.encode()).hexdigest()[:8]
        cleaned = f"{cleaned}-{digest}"
    return cleaned


def _validate_filename_component(value: str, context: str) -> None:
    if (
        not value
        or PurePosixPath(value).name != value
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
        or value.endswith((" ", "."))
        or value.split(".", 1)[0].casefold() in WINDOWS_RESERVED_NAMES
    ):
        raise ValueError(f"Unsafe {context} '{value}'")


def _manifest_image_path(image_path: Path, manifest_dir: Path) -> str:
    if image_path.is_relative_to(manifest_dir):
        return image_path.relative_to(manifest_dir).as_posix()
    return str(image_path)
