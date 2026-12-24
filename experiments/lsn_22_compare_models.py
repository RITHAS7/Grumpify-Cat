from pathlib import Path

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


EXPERIMENTS = {
    "Baseline": "grumpifycat_256_baseline",
    "Identity 2.5": "grumpifycat_256_baseline_identity_2_5",
    "Cycle 5": "grumpifycat_256_baseline_cycle_5"
}

METRIC_NAMES = [
    "cycle_mae",
    "cycle_psnr",
    "cycle_ssim",
    "identity_mae",
    "identity_psnr",
    "identity_ssim"
]


def load_image(image_path):
    with Image.open(image_path) as image:
        return image.convert("RGB")


def get_experiment_dirs(eval_root, checkpoint_name):
    experiment_dirs = {}

    for label, experiment_name in EXPERIMENTS.items():
        experiment_dir = (
            eval_root / experiment_name / checkpoint_name
        )

        if not experiment_dir.is_dir():
            raise FileNotFoundError(experiment_dir)

        experiment_dirs[label] = experiment_dir

    return experiment_dirs


def get_sample_names(experiment_dirs, direction):
    sample_sets = {}

    for label, experiment_dir in experiment_dirs.items():
        direction_dir = experiment_dir / direction

        sample_sets[label] = {
            path.name
            for path in direction_dir.iterdir()
            if path.is_dir()
        }

    reference_samples = sample_sets["Baseline"]

    for label, samples in sample_sets.items():
        if samples != reference_samples:
            raise ValueError(
                f"Sample mismatch for {label} in {direction}"
            )

    return sorted(reference_samples)


def generate_comparison_grids(
    experiment_dirs,
    direction,
    output_dir,
    rows_per_grid=5
):
    sample_names = get_sample_names(
        experiment_dirs, direction
    )

    column_names = [
        "Original",
        *experiment_dirs.keys()
    ]

    direction_title = (
        "Russian Blue to Grumpy Cat"
        if direction == "A2B"
        else "Grumpy Cat to Russian Blue"
    )

    for start in range(0, len(sample_names), rows_per_grid):
        samples = sample_names[start:start + rows_per_grid]

        num_rows = len(samples)
        num_cols = len(column_names)

        fig, axes = plt.subplots(
            num_rows,
            num_cols,
            figsize=(3.5 * num_cols, 3.5 * num_rows),
            squeeze=False
        )

        for row, sample_name in enumerate(samples):

            original_path = (
                experiment_dirs["Baseline"]
                / direction
                / sample_name
                / "original.png"
            )

            axes[row, 0].imshow(
                load_image(original_path)
            )

            axes[row, 0].set_ylabel(
                sample_name,
                fontsize=9
            )

            for col, experiment_dir in enumerate(
                experiment_dirs.values(),
                start=1
            ):
                translated_path = (
                    experiment_dir
                    / direction
                    / sample_name
                    / "translated.png"
                )

                axes[row, col].imshow(
                    load_image(translated_path)
                )

            for col in range(num_cols):
                ax = axes[row, col]

                ax.set_xticks([])
                ax.set_yticks([])

                for spine in ax.spines.values():
                    spine.set_visible(False)

        for col, title in enumerate(column_names):
            axes[0, col].set_title(
                title,
                fontsize=13,
                fontweight="bold"
            )

        page = start // rows_per_grid + 1

        fig.suptitle(
            f"{direction_title} — Page {page}",
            fontsize=16,
            fontweight="bold"
        )

        fig.tight_layout(rect=(0, 0, 1, 0.96))

        save_path = (
            output_dir / f"{direction}_{page:02d}.png"
        )

        fig.savefig(
            save_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {save_path}")


def load_metrics(experiment_dirs):
    dataframes = []

    for label, experiment_dir in experiment_dirs.items():
        df = pd.read_csv(
            experiment_dir / "metrics.csv"
        )

        df["experiment"] = label

        dataframes.append(df)

    return pd.concat(
        dataframes,
        ignore_index=True
    )


def compare_metrics(df, output_dir):
    clean_df = df.copy()

    clean_df[METRIC_NAMES] = (
        clean_df[METRIC_NAMES].replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    for domain in ["A", "B"]:
        domain_df = clean_df[
            clean_df["domain"] == domain
        ]

        grouped = domain_df.groupby("experiment")[
            METRIC_NAMES
        ]

        means = grouped.mean().T
        stds = grouped.std().T
        counts = grouped.count().T

        means = means.reindex(
            columns=EXPERIMENTS.keys()
        )

        stds = stds.reindex(
            columns=EXPERIMENTS.keys()
        )

        counts = counts.reindex(
            columns=EXPERIMENTS.keys()
        )

        direction = "A2B" if domain == "A" else "B2A"

        means.to_csv(
            output_dir / f"{direction}_means.csv",
            index_label="metric"
        )

        stds.to_csv(
            output_dir / f"{direction}_stds.csv",
            index_label="metric"
        )

        counts.to_csv(
            output_dir / f"{direction}_counts.csv",
            index_label="metric"
        )

        print(f"\n{'=' * 60}")
        print(f"{direction} — Mean metrics")
        print(f"{'=' * 60}")

        print(means.round(5).to_string())

        print(f"\n{direction} — Standard deviations")
        print(stds.round(5).to_string())

        print(f"\n{direction} — Finite observation counts")
        print(counts.to_string())


def main():
    parser = argparse.ArgumentParser(
        description="Compare trained CycleGAN models"
    )

    parser.add_argument(
        "--eval-root",
        type=Path,
        default=Path("outputs/evaluation/validation")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/evaluation/comparisons/validation"
        )
    )

    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default="latest"
    )

    parser.add_argument(
        "--rows-per-grid",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.rows_per_grid <= 0:
        parser.error("--rows-per-grid must be positive")

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    experiment_dirs = get_experiment_dirs(
        args.eval_root,
        args.checkpoint_name
    )

    for direction in ["A2B", "B2A"]:
        generate_comparison_grids(
            experiment_dirs,
            direction,
            args.output_dir,
            args.rows_per_grid
        )

    df = load_metrics(experiment_dirs)

    df.to_csv(
        args.output_dir / "all_metrics.csv",
        index=False
    )

    compare_metrics(df, args.output_dir)

    print("\nModel comparison completed.")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()