from src.models.generator import ResNetGenerator
import torch
import torch.nn as nn

from src.models.blocks import ResidualBlock, init_weights
from src.data.transforms import (
    get_eval_transform,
    tensor_to_image
)
from src.data.splits import get_image_paths
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

G_AB = ResNetGenerator(
    num_residual_blocks=6
)

G_BA = ResNetGenerator(
    num_residual_blocks=6
)

G_AB.apply(init_weights)
G_BA.apply(init_weights)

G_AB.to(device)
G_BA.to(device)

eval_transform = get_eval_transform(
    image_size=128
)

project_root = Path(__file__).resolve().parent.parent.parent
dataset_root = project_root / "data" / "grumpifycat"

image_paths_a = get_image_paths(dataset_root / "trainA")
image_paths_b = get_image_paths(dataset_root / "trainB")

image_a = Image.open(image_paths_a[0])
image_b = Image.open(image_paths_b[0])

real_a = eval_transform(image_a)
real_b = eval_transform(image_b)

real_a = real_a.unsqueeze(0)
real_b = real_b.unsqueeze(0)

real_a = real_a.to(device)
real_b = real_b.to(device)

G_AB.eval()
G_BA.eval()

with torch.no_grad():
    fake_b = G_AB(real_a)
    fake_a = G_BA(real_b)

fake_b = tensor_to_image(fake_b.squeeze(0))
fake_a = tensor_to_image(fake_a.squeeze(0))

fig,axes = plt.subplots(2, 2, figsize=(8, 8))

axes[0, 0].imshow(image_a)
axes[0, 0].set_title("Real A")
axes[0, 1].imshow(fake_b)
axes[0, 1].set_title("Fake B")
axes[1, 0].imshow(image_b)
axes[1, 0].set_title("Real B")
axes[1, 1].imshow(fake_a)
axes[1, 1].set_title("Fake A")

plt.tight_layout()
plt.savefig("experiments/outputs/lesson17/untrained_translations.png")

G = ResNetGenerator().to(device)

x = torch.randn(
    1, 3, 128, 128,
    device=device,
    requires_grad=True
)

output = G(x)

loss = output.square().mean()

loss.backward()

assert x.grad is not None

assert torch.isfinite(x.grad).all()

for name, param in G.named_parameters():
    if param.requires_grad:
        assert param.grad is not None, name

        assert torch.isfinite(
            param.grad
        ).all(), name

torch.cuda.reset_peak_memory_stats()

G_AB.zero_grad()
G_BA.zero_grad()

fake_b = G_AB(real_a)

reconstructed_a = G_BA(fake_b)

cycle_loss = torch.nn.functional.l1_loss(
    reconstructed_a,
    real_a
)

cycle_loss.backward()

peak_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**2
)

print(f"Peak memory: {peak_memory:.2f} MiB")