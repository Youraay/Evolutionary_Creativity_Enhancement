from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .data import (
    build_manifest,
    image_sha256,
    load_manifest,
    manifest_image_hashes,
    validate_images,
)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="creativity-eval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare-manifest", help="Scan images and optionally join ratings"
    )
    prepare.add_argument("--images-dir", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--ratings-csv")
    prepare.add_argument("--rating-id-column", default="image_id")
    prepare.add_argument("--rating-column", default="human_rating")
    prepare.add_argument(
        "--parse-evolution-filenames",
        action="store_true",
        help="Parse <prompt>_g<generation>_id<candidate>_f<fitness> filenames",
    )

    generation = subparsers.add_parser(
        "prepare-generation-manifest",
        help="Import Image_generation ZIP/CSV/JSON experiment artifacts",
    )
    generation.add_argument("--generation-root", required=True)
    generation.add_argument("--output", required=True)
    generation.add_argument("--images-output-dir")
    generation.add_argument("--ratings-csv")
    generation.add_argument("--rating-id-column", default="image_id")
    generation.add_argument("--rating-column", default="human_rating")
    generation.add_argument("--rating-join-column", default="image_id")
    generation.add_argument("--allow-incomplete", action="store_true")
    generation.add_argument("--generation-code-commit")

    study_ratings = subparsers.add_parser(
        "prepare-study-ratings",
        help="Convert the six participant-by-image study matrices to validated long form",
    )
    study_ratings.add_argument("--ratings-dir", required=True)
    study_ratings.add_argument("--output", required=True)
    study_ratings.add_argument("--manifest")
    study_ratings.add_argument("--participant-column", default="subjID")
    study_ratings.add_argument("--score-min", type=float, default=0.0)
    study_ratings.add_argument("--score-max", type=float, default=1.0)
    study_ratings.add_argument("--target-score-min", type=float, default=1.0)
    study_ratings.add_argument("--target-score-max", type=float, default=5.0)

    validate = subparsers.add_parser("validate", help="Validate config, manifest, and image files")
    validate.add_argument("--config", required=True)
    validate.add_argument("--verify-images", action="store_true")

    run = subparsers.add_parser("evaluate", help="Run or resume VLM evaluation")
    run.add_argument("--config", required=True)
    run.add_argument("--model", action="append", dest="models")
    run.add_argument("--prompt", action="append", dest="prompts")
    run.add_argument("--limit", type=int)

    analysis = subparsers.add_parser("analyze", help="Compare VLM predictions with human ratings")
    analysis.add_argument("--config", required=True)
    analysis.add_argument("--allow-partial", action="store_true")
    analysis.add_argument("--ratings-csv")
    analysis.add_argument("--rating-id-column", default="image_id")
    analysis.add_argument("--rating-column", default="human_rating")
    analysis.add_argument("--rating-join-column", default="image_id")
    analysis.add_argument("--allow-partial-ratings", action="store_true")

    status = subparsers.add_parser("status", help="Summarize progress of a run")
    status.add_argument("--config", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    if args.command == "prepare-manifest":
        frame = build_manifest(
            args.images_dir,
            args.output,
            args.ratings_csv,
            args.rating_id_column,
            args.rating_column,
            parse_evolution_filenames=args.parse_evolution_filenames,
        )
        print(f"Wrote {len(frame)} images to {Path(args.output).resolve()}")
        return 0
    if args.command == "prepare-generation-manifest":
        from .generation_import import import_generation_results

        frame = import_generation_results(
            args.generation_root,
            args.output,
            images_output_dir=args.images_output_dir,
            ratings_csv=args.ratings_csv,
            rating_id_column=args.rating_id_column,
            rating_column=args.rating_column,
            rating_join_column=args.rating_join_column,
            allow_incomplete=args.allow_incomplete,
            generation_code_commit=args.generation_code_commit,
        )
        rated = int(frame["human_rating"].notna().sum())
        print(
            f"Imported {len(frame)} generated images ({rated} with human ratings) to "
            f"{Path(args.output).resolve()}"
        )
        return 0
    if args.command == "prepare-study-ratings":
        from .study_ratings import import_study_ratings

        frame = import_study_ratings(
            args.ratings_dir,
            args.output,
            manifest_path=args.manifest,
            participant_column=args.participant_column,
            score_min=args.score_min,
            score_max=args.score_max,
            target_score_min=args.target_score_min,
            target_score_max=args.target_score_max,
        )
        rated = int(frame["creativity"].notna().sum())
        print(
            f"Wrote {len(frame)} participant-image rows ({rated} creativity ratings) to "
            f"{Path(args.output).resolve()}"
        )
        return 0

    config = load_config(args.config)
    if args.command == "validate":
        from .prompts import render_prompts_for_manifest

        frame = load_manifest(
            config.manifest,
            config.human_rating_column,
            require_human_ratings=False,
        )
        errors = validate_images(frame) if args.verify_images else []
        render_prompts_for_manifest(config.prompts, frame)
        if errors:
            print("Image validation failed:\n" + "\n".join(errors[:20]))
            return 1
        rated = int(frame[config.human_rating_column].notna().sum())
        print(
            f"Valid configuration with {len(frame)} images, {len(config.models)} models, "
            f"{len(config.prompts)} prompts, and {rated} human-rated images."
        )
        return 0
    if args.command == "evaluate":
        from .evaluate import evaluate

        counts = evaluate(
            config,
            set(args.models) if args.models else None,
            set(args.prompts) if args.prompts else None,
            args.limit,
        )
        print(json.dumps(counts, indent=2))
        return 1 if counts["failed"] else 0
    if args.command == "analyze":
        from .analysis import analyze

        metrics = analyze(
            config,
            allow_partial=args.allow_partial,
            ratings_csv=args.ratings_csv,
            rating_id_column=args.rating_id_column,
            rating_column=args.rating_column,
            rating_join_column=args.rating_join_column,
            allow_partial_ratings=args.allow_partial_ratings,
        )
        print(metrics.to_string(index=False))
        return 0
    if args.command == "status":
        from .prediction_records import (
            ensure_current_execution_compatible,
            expected_prediction_keys,
            is_inference_complete,
            is_valid_response,
            read_prediction_attempts,
            validate_and_index_attempts,
        )

        manifest = load_manifest(
            config.manifest,
            config.human_rating_column,
            require_human_ratings=False,
        )
        records = read_prediction_attempts(config.run_dir / "predictions")
        metadata_path = config.run_dir / "run_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("config_fingerprint") != config.fingerprint:
                raise ValueError("Run metadata belongs to a different experiment config")
            if metadata.get("manifest_sha256") != image_sha256(config.manifest):
                raise ValueError("The manifest changed after this run started")
        elif records:
            raise ValueError("Prediction records exist without run_metadata.json")
        current_hashes = manifest_image_hashes(manifest) if records else None
        latest, _ = validate_and_index_attempts(
            records, config, manifest, current_image_hashes=current_hashes
        )
        ensure_current_execution_compatible(records)
        expected = expected_prediction_keys(config, manifest)
        inference_complete = {
            key for key, record in latest.items() if is_inference_complete(record)
        }
        valid = {key for key, record in latest.items() if is_valid_response(record)}
        parse_invalid = inference_complete - valid
        inference_failed = set(latest) - inference_complete
        missing = expected - set(latest)
        print(
            json.dumps(
                {
                    "expected": len(expected),
                    "attempts": len(records),
                    "latest_records": len(latest),
                    "inference_complete": len(inference_complete),
                    "valid_responses": len(valid),
                    "parse_invalid": len(parse_invalid),
                    "inference_failed": len(inference_failed),
                    "missing": len(missing),
                    "completion_fraction": (
                        len(inference_complete) / len(expected) if expected else 0
                    ),
                },
                indent=2,
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
