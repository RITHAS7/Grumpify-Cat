import torch
from src.data.transforms import tensor_to_image
from pathlib import Path
from src.models.discriminator import PatchGANDiscriminator
from src.models.generator import ResNetGenerator
from src.training.losses import (
    compute_generator_losses,
    discriminator_lsgan_loss,
    generator_lsgan_loss
)
import matplotlib.pyplot as plt
from PIL import Image

from src.data.transforms import get_eval_transform
from src.data.splits import get_image_paths
from src.models.blocks import init_weights

# def visualize_cyclegan_outputs(real_a, real_b, fake_b, fake_a, reconstructed_a, reconstructed_b, identity_a, identity_b, save_path=None):
#     fig, axes = plt.subplots(3, 3, figsize=(12, 12))

#     axes[0, 0].imshow(real_a.squeeze(0).permute(1, 2, 0).cpu().numpy())
#     axes[0, 0].set_title("Real A")

#     axes[0, 1].imshow(fake_b.squeeze(0).permute(1, 2, 0).cpu().numpy())
#     axes[0, 1].set_title("Fake B")

#     axes[0, 2].imshow(reconstructed_a.squeeze(0).permute(1, 2, 0).cpu().numpy())
#     axes[0, 2].set_title("Reconstructed A")

#     axes[1, 0].imshow(real_b.squeeze(0).permute(1, 2, 0).cpu().numpy())
#     axes[1, 0].set_title("Real B")

#     axes[1, 1].imshow(fake_a.squeeze(0).permute(1, 2, 0).cpu().numpy())
#     axes[1, 1].set_title("Fake A")

#     axes[1, 2].imshow(reconstructed_b.squeeze(0).permute(1, 2, 0).cpu().numpy())
#     axes[1, 2].set_title("Reconstructed B")

#     axes[2, 0].imshow(identity_a.squeeze(0).permute(1, 2, 0).cpu().numpy())
#     axes[2, 0].set_title("Identity A")

#     axes[2, 1].imshow(identity_b.squeeze(0).permute(1, 2, 0).cpu().numpy())
#     axes[2, 1].set_title("Identity B")

#     plt.tight_layout()

#     if save_path:
#         plt.savefig(save_path)
#     else:
#         plt.show()

def load_real_images(device, image_size=128):
    root = Path(__file__).resolve().parent.parent

    dataset_root = root / "data" / "grumpifycat"

    paths_a = get_image_paths(
        dataset_root / "trainA"
    )

    paths_b = get_image_paths(
        dataset_root / "trainB"
    )

    transform = get_eval_transform(image_size)

    with Image.open(paths_a[0]) as img:
        real_a = transform(img.convert("RGB"))

    with Image.open(paths_b[0]) as img:
        real_b = transform(img.convert("RGB"))

    return (
        real_a.unsqueeze(0).to(device),
        real_b.unsqueeze(0).to(device)
    )

def visualize_cyclegan_outputs(
    real_a,
    real_b,
    fake_b,
    fake_a,
    reconstructed_a,
    reconstructed_b,
    identity_a,
    identity_b,
    save_path=None
):
    fig, axes = plt.subplots(
        2, 4, figsize=(16, 8)
    )

    images = [
        real_a,
        fake_b,
        reconstructed_a,
        identity_a,
        real_b,
        fake_a,
        reconstructed_b,
        identity_b
    ]

    titles = [
        "Real A",
        "Fake B",
        "Reconstructed A",
        "Identity A",
        "Real B",
        "Fake A",
        "Reconstructed B",
        "Identity B"
    ]

    for ax, image, title in zip(
        axes.flat, images, titles
    ):
        ax.imshow(tensor_to_image(image[0]))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            save_path,
            dpi=150,
            bbox_inches="tight"
        )
    else:
        plt.show()

    plt.close(fig)

def create_models(device):
    G_AB = ResNetGenerator().to(device)
    G_BA = ResNetGenerator().to(device)

    D_A = PatchGANDiscriminator().to(device)
    D_B = PatchGANDiscriminator().to(device)

    models = [G_AB, G_BA, D_A, D_B]

    for model in models:
        model.apply(init_weights)

    return G_AB, G_BA, D_A, D_B

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this test")

    device = torch.device("cuda")

    torch.manual_seed(42)

    G_AB, G_BA, D_A, D_B = create_models(device)

    real_a, real_b = load_real_images(device)

    D_A.requires_grad_(False)
    D_B.requires_grad_(False)

    for model in [G_AB, G_BA, D_A, D_B]:
        model.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    baseline = torch.cuda.memory_allocated()

    results = compute_generator_losses(
        G_AB,
        G_BA,
        D_A,
        D_B,
        real_a,
        real_b,
        lambda_cycle=10.0,
        lambda_identity=5.0
    )

    torch.cuda.synchronize()
    forward_peak = torch.cuda.max_memory_allocated()

    results["loss_G"].backward()

    torch.cuda.synchronize()
    total_peak = torch.cuda.max_memory_allocated()

    mib = 1024 ** 2

    print(f"Baseline: {baseline / mib:.2f} MiB")
    print(f"Forward peak: {forward_peak / mib:.2f} MiB")
    print(f"Total peak: {total_peak / mib:.2f} MiB")
    print(f"Additional peak: {(total_peak - baseline) / mib:.2f} MiB")

    print("\nGenerator loss report")
    print("---------------------")

    for key, value in results.items():
        if key.startswith("loss_"):
            print(f"{key}: {value.item():.4f}")

    visualize_cyclegan_outputs(
        real_a,
        real_b,
        results["fake_b"],
        results["fake_a"],
        results["reconstructed_a"],
        results["reconstructed_b"],
        results["identity_a"],
        results["identity_b"],
        save_path="experiments/outputs/lesson19/cyclegan_outputs.png"
    )

    D_A.requires_grad_(True)
    D_B.requires_grad_(True)


if __name__ == "__main__":
    main()