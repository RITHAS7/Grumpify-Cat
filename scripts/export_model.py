import argparse
from pathlib import Path

import torch
from src.inference.translator import CycleGANTranslator



def export_model(checkpoint_path, output_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    state_dict = checkpoint["model"]

    generator_weights = {
        key: value
        for key, value in state_dict.items()
        if key.startswith(("G_AB.", "G_BA."))
    }

    for prefix in ("G_AB.", "G_BA."):
        if not any(
            key.startswith(prefix)
            for key in generator_weights
        ):
            raise ValueError(
                f"Missing generator: {prefix}"
            )

    exported_model = {
        "format_version": 1,

        "model": generator_weights,

        "config": {
            "model": checkpoint["config"]["model"],

            "data": {
                "image_size": checkpoint["config"]["data"]["image_size"]
            },

            "experiment": {
                "name": checkpoint["config"]["experiment"]["name"]
            }
        },

        "epoch": checkpoint["epoch"]
    }

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(exported_model, output_path)

    original_size = (
        Path(checkpoint_path).stat().st_size / 1024**2
    )

    exported_size = (
        output_path.stat().st_size / 1024**2
    )

    print(f"Original: {original_size:.2f} MiB")
    print(f"Exported: {exported_size:.2f} MiB")

    print(
        f"Reduction: "
        f"{100 * (1 - exported_size / original_size):.2f}%"
    )

    print("Saved to:", output_path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--output",
        default="artifacts/grumpifycat_256.pth"
    )

    args = parser.parse_args()

    export_model(
        args.checkpoint,
        args.output
    )


    original = CycleGANTranslator(
        checkpoint_path=args.checkpoint,
        device="cpu"
    )

    exported = CycleGANTranslator(
        checkpoint_path=args.output,
        device="cpu",
        exported=True
    )

    x = torch.rand(1, 3, 256, 256) * 2 - 1

    for direction in ["A2B", "B2A"]:

        y1 = original.translate_tensor(
            x, direction
        )

        y2 = exported.translate_tensor(
            x, direction
        )

        print(
            direction,
            "Maximum difference:",
            (y1 - y2).abs().max().item()
        )

        assert torch.allclose(y1, y2)

    print("Export verification passed.")


if __name__ == "__main__":
    main()