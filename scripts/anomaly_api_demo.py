"""Small demo script for the packaged EMBER anomaly-detection API."""

from __future__ import annotations

import argparse
from pathlib import Path

from ember.anomaly import (
    build_feature_bank,
    prepare_anomaly_dataset,
    run_classical_anomaly_workflow,
    run_default_case_analysis,
)
from ember.datasets import load_labeled_spectrogram_dataframe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the EMBER improved anomaly workflow from packaged APIs."
    )
    parser.add_argument(
        "dataset", type=Path, help="Path to the labeled spectrogram pickle file"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use reduced epochs/augmentations for a fast smoke test run",
    )
    parser.add_argument(
        "--include-oracle",
        action="store_true",
        help="Also evaluate the oracle label-aware zero-FP ordering for comparison",
    )
    parser.add_argument(
        "--lightgbm",
        action="store_true",
        help="Include the LightGBM leave-one-out meta-learner in the detector summary",
    )
    parser.add_argument(
        "--legacy-eval",
        action="store_true",
        help="Use the older faster-but-optimistic AE/meta evaluation instead of strict LOO scoring",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    df = load_labeled_spectrogram_dataframe(args.dataset)
    dataset = prepare_anomaly_dataset(df)
    feature_bank = build_feature_bank(dataset)

    workflow = run_classical_anomaly_workflow(
        dataset,
        feature_bank=feature_bank,
        k_aug=4 if args.quick else 15,
        ae_epochs=20 if args.quick else 400,
        n_pca=20 if args.quick else 25,
        include_lightgbm=args.lightgbm,
        strict_evaluation=not args.legacy_eval,
        verbose=not args.quick,
    )

    case_bundle = run_default_case_analysis(
        dataset,
        all_methods=workflow["all_methods"],
        results_df=workflow["results_df"],
        include_oracle=args.include_oracle,
    )

    print("\nTop detector summary:")
    print(
        workflow["results_df"][["method", "auc", "ap", "tpr_1", "tpr_5"]]
        .head(10)
        .to_string(index=False)
    )

    print("\nDetector-combination cases:")
    print(case_bundle["comparison_df"].to_string(index=False))


if __name__ == "__main__":
    main()
