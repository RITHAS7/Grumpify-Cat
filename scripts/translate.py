import argparse
from pathlib import Path

from PIL import Image, ImageOps

from src.inference.translator import CycleGANTranslator


def main():

    parser = argparse.ArgumentParser(
        description="Grumpify Cat Image Translator"
    )

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output",
        default="generated.png"
    )

    parser.add_argument(
        "--direction",
        choices=["A2B", "B2A"],
        default="A2B"
    )

    parser.add_argument(
        "--model",
        default="artifacts/grumpifycat_256.pth"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None
    )

    args = parser.parse_args()

    translator = CycleGANTranslator(
        checkpoint_path=args.model,
        device=args.device,
        exported=True
    )

    with Image.open(args.input) as image:

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

    generated = translator.translate_image(
        image,
        args.direction
    )

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    generated.save(output_path)

    print("Generated image saved to:", output_path)


if __name__ == "__main__":
    main()