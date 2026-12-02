from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pandas as pd
from PIL import Image

REQUIRED_COLUMNS = {"image_id", "image_path"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
EVOLUTION_STIMULUS_NAME = re.compile(
    r"^(?P<prompt>.+)_g(?P<generation>\d+)_id(?P<candidate_id>.+)_f"
    r"(?P<fitness>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$"
)


def load_manifest(
    path: str | Path,
    human_rating_column: str = "human_rating",
    *,
    require_human_ratings: bool = True,
) -> pd.DataFrame:
    manifest_path = Path(path).resolve()
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    frame = pd.read_csv(manifest_path, dtype={"image_id": str, "image_path": str})
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("Manifest contains no images")
    if frame["image_id"].isna().any() or frame["image_id"].duplicated().any():
        raise ValueError("image_id values must be present and unique")
    if human_rating_column not in frame.columns:
        if require_human_ratings:
            raise ValueError(f"Human rating column '{human_rating_column}' not found in manifest")
        frame[human_rating_column] = pd.NA
    frame[human_rating_column] = _validated_numeric_ratings(
        frame[human_rating_column], f"manifest column '{human_rating_column}'"
    )
    if require_human_ratings and frame[human_rating_column].notna().sum() < 2:
        raise ValueError(f"'{human_rating_column}' needs at least two numeric ratings")

    base = manifest_path.parent
    frame["resolved_image_path"] = frame["image_path"].map(
        lambda value: str(_resolve_image_path(value, base))
    )
    missing_files = frame.loc[
        ~frame["resolved_image_path"].map(lambda value: Path(value).is_file()),
        ["image_id", "image_path"],
    ]
    if not missing_files.empty:
        preview = missing_files.head(5).to_dict("records")
        raise FileNotFoundError(
            f"{len(missing_files)} image files are missing; examples: {preview}"
        )
    return frame


def _resolve_image_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def validate_images(frame: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    for row in frame.itertuples(index=False):
        try:
            with Image.open(row.resolved_image_path) as image:
                image.verify()
            declared_hash = getattr(row, "content_sha256", None)
            if (
                isinstance(declared_hash, str)
                and declared_hash
                and image_sha256(row.resolved_image_path) != declared_hash
            ):
                errors.append(f"{row.image_id}: content_sha256 mismatch")
        except Exception as exc:  # noqa: BLE001 - validation must report every PIL/plugin error.
            errors.append(f"{row.image_id}: {exc}")
    return errors


def manifest_image_hashes(frame: pd.DataFrame) -> dict[str, str]:
    """Hash manifest images and enforce imported content hashes when present."""
    hashes: dict[str, str] = {}
    for row in frame.itertuples(index=False):
        current_hash = image_sha256(row.resolved_image_path)
        declared_hash = getattr(row, "content_sha256", None)
        if isinstance(declared_hash, str) and declared_hash and declared_hash != current_hash:
            raise ValueError(
                f"Image '{row.image_id}' no longer matches its manifest content_sha256"
            )
        hashes[str(row.image_id)] = current_hash
    return hashes


def image_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    images_dir: str | Path,
    output_path: str | Path,
    ratings_csv: str | Path | None = None,
    rating_id_column: str = "image_id",
    rating_column: str = "human_rating",
    parse_evolution_filenames: bool = False,
) -> pd.DataFrame:
    images_dir = Path(images_dir).resolve()
    output_path = Path(output_path).resolve()
    image_paths = sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValueError(f"No supported images found below {images_dir}")

    rows = []
    seen: set[str] = set()
    for image_path in image_paths:
        relative = image_path.relative_to(images_dir).as_posix()
        image_id = Path(relative).with_suffix("").as_posix()
        if image_id in seen:
            raise ValueError(f"Duplicate image id after removing extensions: {image_id}")
        seen.add(image_id)
        row = {"image_id": image_id, "image_path": relative}
        if parse_evolution_filenames:
            row.update(parse_evolution_stimulus_name(Path(relative).stem))
        rows.append(row)
    frame = pd.DataFrame(rows)

    if ratings_csv:
        frame = join_human_ratings(
            frame,
            ratings_csv,
            rating_id_column=rating_id_column,
            rating_column=rating_column,
            manifest_join_column="image_id",
        )
    else:
        frame["human_rating"] = pd.NA

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Paths are stored relative to the manifest, not to the process working directory.
    frame["image_path"] = frame["image_path"].map(
        lambda rel: (
            Path(Path(images_dir, rel)).relative_to(output_path.parent).as_posix()
            if Path(images_dir, rel).is_relative_to(output_path.parent)
            else str(Path(images_dir, rel))
        )
    )
    frame.to_csv(output_path, index=False)
    return frame


def parse_evolution_stimulus_name(stem: str) -> dict[str, object]:
    """Parse `<prompt>_g<generation>_id<candidate>_f<fitness>` stimulus filenames."""
    match = EVOLUTION_STIMULUS_NAME.fullmatch(stem)
    if match is None:
        raise ValueError(
            f"Stimulus filename '{stem}' does not match "
            "<prompt>_g<generation>_id<candidate>_f<fitness>"
        )
    fitness = float(match.group("fitness"))
    if not math.isfinite(fitness):
        raise ValueError(f"Stimulus filename '{stem}' has non-finite fitness")
    candidate_id = match.group("candidate_id")
    return {
        "generation_prompt": match.group("prompt"),
        "generation": int(match.group("generation")),
        "candidate_id": candidate_id,
        "generator_fitness": fitness,
        "stimulus_identifier": f"id{candidate_id}_f{match.group('fitness')}",
    }


def join_human_ratings(
    manifest: pd.DataFrame,
    ratings_csv: str | Path,
    *,
    rating_id_column: str = "image_id",
    rating_column: str = "human_rating",
    manifest_join_column: str = "image_id",
    output_column: str = "human_rating",
) -> pd.DataFrame:
    """Aggregate long-form ratings and join them through an explicit stable identifier."""
    if manifest_join_column not in manifest.columns:
        raise ValueError(f"Manifest join column '{manifest_join_column}' not found")
    if (
        manifest[manifest_join_column].isna().any()
        or manifest[manifest_join_column].duplicated().any()
    ):
        raise ValueError(
            f"Manifest join column '{manifest_join_column}' must be present and unique"
        )

    ratings = pd.read_csv(ratings_csv, dtype={rating_id_column: str})
    required = {rating_id_column, rating_column}
    missing = required - set(ratings.columns)
    if missing:
        raise ValueError(f"Ratings CSV is missing columns: {', '.join(sorted(missing))}")
    ratings[rating_column] = _validated_numeric_ratings(
        ratings[rating_column], f"ratings column '{rating_column}'"
    )
    ratings = ratings.dropna(subset=[rating_id_column, rating_column])
    if ratings.empty:
        raise ValueError(f"Ratings CSV contains no numeric values in '{rating_column}'")
    summary = (
        ratings.groupby(rating_id_column, as_index=False)[rating_column]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(
            columns={
                rating_id_column: manifest_join_column,
                "mean": output_column,
                "std": f"{output_column}_sd",
                "count": f"{output_column}_n",
            }
        )
    )
    result = manifest.drop(
        columns=[output_column, f"{output_column}_sd", f"{output_column}_n"], errors="ignore"
    ).merge(summary, on=manifest_join_column, how="left", validate="one_to_one")
    if not result[output_column].notna().any():
        raise ValueError(
            f"Ratings CSV has no ids matching manifest column '{manifest_join_column}'"
        )
    return result


def _validated_numeric_ratings(series: pd.Series, context: str) -> pd.Series:
    """Allow missing ratings while rejecting malformed or non-finite observations."""
    numeric = pd.to_numeric(series, errors="coerce")
    nonblank = series.notna() & series.astype(str).str.strip().ne("")
    malformed = nonblank & numeric.isna()
    if malformed.any():
        examples = series.loc[malformed].astype(str).drop_duplicates().head(5).tolist()
        raise ValueError(f"{context} contains non-numeric ratings; examples: {examples}")
    finite = numeric.dropna().map(lambda value: math.isfinite(float(value)))
    if not finite.all():
        examples = numeric.dropna().loc[~finite].drop_duplicates().head(5).tolist()
        raise ValueError(f"{context} contains non-finite ratings; examples: {examples}")
    return numeric
