from pathlib import Path
from src.data.transforms import tensor_to_image
import matplotlib.pyplot as plt
import torch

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


def save_validation_samples(
    model,
    fixed_batch,
    device,
    save_path
):
    was_training = model.training

    try:
        model.eval()
        
        real_a = fixed_batch["A"].to(device)
        real_b = fixed_batch["B"].to(device)

        with torch.no_grad():
            fake_b = model.G_AB(real_a)
            fake_a = model.G_BA(real_b)

            reconstructed_a = model.G_BA(fake_b)
            reconstructed_b = model.G_AB(fake_a)

            identity_a = model.G_BA(real_a)
            identity_b = model.G_AB(real_b)
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("Warning: Out of memory during validation visualization. Skipping visualization.")
            return
        else:
            raise e
    finally:
        model.train(was_training)

    visualize_cyclegan_outputs(
        real_a,
        real_b,
        fake_b,
        fake_a,
        reconstructed_a,
        reconstructed_b,
        identity_a,
        identity_b,
        save_path=save_path
    )