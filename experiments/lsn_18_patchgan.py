from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
from src.data.splits import get_image_paths
from src.models.blocks import init_weights
from src.data.transforms import get_eval_transform, tensor_to_image
from src.models.discriminator import PatchGANDiscriminator
from src.models.generator import ResNetGenerator
from experiments.lsn_15_gan_fundamentals import (
    discriminator_lsgan_loss,
    generator_lsgan_loss
)
import matplotlib.pyplot as plt


def calculate_receptive_field(kernels, strides):
    receptive_field = 1
    jump = 1

    for i in range(len(kernels)):
        receptive_field = receptive_field + (kernels[i] - 1) * jump
        jump = jump * strides[i]
    return receptive_field, jump

kernels = [4, 4, 4, 4, 4]
strides = [2, 2, 2, 1, 1]

print("Receptive Field:", calculate_receptive_field(kernels, strides))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

G_AB = ResNetGenerator()
G_BA = ResNetGenerator()

D_A = PatchGANDiscriminator()
D_B = PatchGANDiscriminator()

G_AB.apply(init_weights)
G_BA.apply(init_weights)

D_A.apply(init_weights)
D_B.apply(init_weights)

G_AB = G_AB.to(device)
G_BA = G_BA.to(device)

D_A = D_A.to(device)
D_B = D_B.to(device)


project_root = Path(__file__).resolve().parent.parent
dataset_root = project_root / "data" / "grumpifycat"

image_paths_a = get_image_paths(dataset_root / "trainA")
image_paths_b = get_image_paths(dataset_root / "trainB")

eval_transform = get_eval_transform()
real_a = eval_transform(Image.open(image_paths_a[0])).unsqueeze(0)
real_b = eval_transform(Image.open(image_paths_b[0])).unsqueeze(0)

real_a = real_a.to(device)
real_b = real_b.to(device)

with torch.no_grad():
    fake_B = G_AB(real_a)
    fake_A = G_BA(real_b)

    real_A_scores = D_A(real_a)
    real_B_scores = D_B(real_b)

    fake_A_scores = D_A(fake_A)
    fake_B_scores = D_B(fake_B)

D_A_loss = discriminator_lsgan_loss(real_A_scores, fake_A_scores)
D_B_loss = discriminator_lsgan_loss(real_B_scores, fake_B_scores)

G_BA_loss = generator_lsgan_loss(fake_A_scores)
G_AB_loss = generator_lsgan_loss(fake_B_scores)



# print("Output shape from D_A:", real_A_scores.shape)
# print("Output shape from D_B:", real_B_scores.shape)
# print("Output shape from D_A (fake):", fake_A_scores.shape)
# print("Output shape from D_B (fake):", fake_B_scores.shape)
# print("shape of fake_B:", fake_B.shape)
# print("shape of fake_A:", fake_A.shape)
# print("shape of real_a:", real_a.shape)
# print("shape of real_b:", real_b.shape)

# print("Output shape from D_A:", output_A.shape)

# print("max output value from D_A:", output_A.max().item())
# print("min output value from D_A:", output_A.min().item())


# Challenge H — Score map visualization

def tensor_to_rgb(image):
    image = image[0].detach().cpu().permute(1, 2, 0).numpy()
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    return image


A_min = min(real_A_scores.min().item(), fake_A_scores.min().item())
A_max = max(real_A_scores.max().item(), fake_A_scores.max().item())
B_min = min(real_B_scores.min().item(), fake_B_scores.min().item())
B_max = max(real_B_scores.max().item(), fake_B_scores.max().item())

real_A_map = real_A_scores[0, 0].detach().cpu().numpy()
fake_A_map = fake_A_scores[0, 0].detach().cpu().numpy()
real_B_map = real_B_scores[0, 0].detach().cpu().numpy()
fake_B_map = fake_B_scores[0, 0].detach().cpu().numpy()

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

axes[0, 0].imshow(tensor_to_rgb(real_a))
axes[0, 0].set_title("Real A")
axes[0, 1].imshow(tensor_to_rgb(fake_A))
axes[0, 1].set_title("Fake A")
im = axes[0, 2].imshow(real_A_map, cmap="coolwarm", vmin=A_min, vmax=A_max)
axes[0, 2].set_title("D_A(Real A)")
fig.colorbar(im, ax=axes[0, 2])
im = axes[0, 3].imshow(fake_A_map, cmap="coolwarm", vmin=A_min, vmax=A_max)
axes[0, 3].set_title("D_A(Fake A)")
fig.colorbar(im, ax=axes[0, 3])

axes[1, 0].imshow(tensor_to_rgb(real_b))
axes[1, 0].set_title("Real B")
axes[1, 1].imshow(tensor_to_rgb(fake_B))
axes[1, 1].set_title("Fake B")
im = axes[1, 2].imshow(real_B_map, cmap="coolwarm", vmin=B_min, vmax=B_max)
axes[1, 2].set_title("D_B(Real B)")
fig.colorbar(im, ax=axes[1, 2])
im = axes[1, 3].imshow(fake_B_map, cmap="coolwarm", vmin=B_min, vmax=B_max)
axes[1, 3].set_title("D_B(Fake B)")
fig.colorbar(im, ax=axes[1, 3])

for row in axes:
    for ax in row:
        ax.axis("off")

fig.tight_layout()
fig.savefig("experiments/outputs/lesson18/patchgan_scores.png", dpi=150)
plt.close(fig)