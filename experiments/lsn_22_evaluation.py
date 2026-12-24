from pathlib import Path

from PIL import Image
import argparse
import pandas as pd
import numpy as np
import json
from tqdm import tqdm
from src.data.transforms import tensor_to_image
import torch
from src.evaluation.metrics import calculate_mae, calculate_psnr, calculate_ssim
from src.data.splits import load_split_manifest
from src.inference.translator import CycleGANTranslator
import matplotlib.pyplot as plt

METRIC_NAMES = [
    "cycle_mae",
    "cycle_psnr",
    "cycle_ssim",
    "identity_mae",
    "identity_psnr",
    "identity_ssim"
]

def save_images(output_dir, images):
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, image in images.items():
        plt.imsave(output_dir / f"{name}.png", image)

def compute_metrics(original, output, prefix):
    return {
        f"{prefix}_mae": calculate_mae(original, output),
        f"{prefix}_psnr": calculate_psnr(original, output),
        f"{prefix}_ssim": calculate_ssim(original, output)
    }

def save_metrics(results, output_path):
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)

def compute_summary(results):
    df = pd.DataFrame(results)

    summary = {}

    for domain, group in df.groupby("domain"):
        summary[domain] = {
            "num_images": len(group)
        }

        for metric in METRIC_NAMES:
            values = group[metric].replace(
                [np.inf, -np.inf], np.nan
            )

            mean = values.mean()
            std = values.std()

            summary[domain][metric] = {
                "mean": float(mean) if pd.notna(mean) else None,
                "std": float(std) if pd.notna(std) else None,
                "count": int(values.count()),
                "nonfinite_count": int(values.isna().sum())
            }

    return summary

def save_summary(summary, output_path):
    with open(output_path, "w") as f:
        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False
        )

def evaluate_domain(
    translator,
    image_paths,
    domain,
    output_dir
):
    direction = "A2B" if domain == "A" else "B2A"

    domain_output_dir = output_dir / direction
    domain_output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for image_path in tqdm(
        image_paths,
        desc=f"Evaluating {direction}",
        unit="image"
    ):
        image_path = Path(image_path)

        with Image.open(image_path) as image:
            original = translator.transform(
                image.convert("RGB")
            ).unsqueeze(0)

        translated = translator.translate_tensor(
            original, direction
        )

        reconstructed = translator.reconstruct_tensor(
            original, domain
        )

        identity = translator.identity_tensor(
            original, domain
        )

        original_img = tensor_to_image(original[0])
        translated_img = tensor_to_image(translated[0])
        reconstructed_img = tensor_to_image(reconstructed[0])
        identity_img = tensor_to_image(identity[0])

        metrics = {
            "filename": image_path.name,
            "domain": domain,
            "direction": direction
        }

        metrics.update(
            compute_metrics(original_img, reconstructed_img, "cycle")
        )

        metrics.update(
            compute_metrics(original_img, identity_img, "identity")
        )

        results.append(metrics)

        image_output_dir = domain_output_dir / image_path.stem

        save_images(
            image_output_dir,
            {
                "original": original_img,
                "translated": translated_img,
                "reconstructed": reconstructed_img,
                "identity": identity_img
            }
        )

    return results

def main():
    arg_parser = argparse.ArgumentParser(description="CycleGAN Image Translator")
    arg_parser.add_argument(
        "--split", type=str, choices=["train", "val", "test"], default="val", help="Dataset split to use for evaluation"
    )
    arg_parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/grumpifycat_256_baseline/latest.pth", help="Path to the model checkpoint"
    )

    args = arg_parser.parse_args()

    split = args.split
    checkpoint_path = args.checkpoint

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    config = checkpoint["config"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    experiment_name = config["experiment"]["name"]
    split_name = "validation" if split == "val" else split

    output_dir = (
        Path(config["logging"]["output_dir"])
        / "evaluation"
        / split_name
        / experiment_name
        / Path(checkpoint_path).stem
    )

    metrics_path = output_dir / "metrics.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_split_manifest(
        config["data"]["manifest_path"],
        config["data"]["dataset_root"]
    )

    paths = splits[split_name]

    translator = CycleGANTranslator(
        checkpoint_path=checkpoint_path,
        device=device
    )

    all_results = []

    for domain in ["A", "B"]:
        results = evaluate_domain(
            translator=translator,
            image_paths=paths[domain],
            domain=domain,
            output_dir=output_dir
        )

        all_results.extend(results)

    save_metrics(all_results, metrics_path)

    summary = compute_summary(all_results)
    summary_path = output_dir / "summary.json"
    save_summary(summary, summary_path)

    print(json.dumps(summary, indent=4))

if __name__ == "__main__":
    main()