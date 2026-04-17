import argparse
from pathlib import Path

from pipeline import (
    BASE_DIR,
    PipelineArtifacts,
    build_dataset,
    build_hotel_summary,
    load_reviews,
    predict_all,
    run_pipeline,
    train_and_evaluate,
    train_aspect_classifier,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a sentiment and aspect baseline on hotel reviews.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "outputs",
        help="Directory used to store the generated CSV and JSON files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = run_pipeline(args.output_dir)
    print(f"Processed reviews: {len(artifacts.reviews)}")
    print(f"Best model: {artifacts.metrics['best_model']}")
    print(f"Weighted F1: {artifacts.metrics['validation_f1_weighted']:.4f}")
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()