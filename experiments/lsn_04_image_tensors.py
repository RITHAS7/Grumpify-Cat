from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parent.parent

domain_a = project_root / "data" / "grumpifycat" / "trainA"

image_path = sorted(domain_a.glob("*.jpg"))[0]

# with Image.open(image_path) as img:
#     image = np.array(img.convert("RGB"))

# print("Original shape:", image.shape)
# print("Original dtype:", image.dtype)
# print("Original range:", image.min(), image.max())

# image_float = image.astype(np.float32)

# print("Float dtype:", image_float.dtype)

# normalized = image_float / 127.5 - 1.0

# print("Normalized shape:", normalized.shape)
# print("Normalized range:", normalized.min(), normalized.max())

# chw = np.transpose(normalized, (2, 0, 1))

# print("CHW shape:", chw.shape)

# batched = np.expand_dims(chw, axis=0)

# print("Batched shape:", batched.shape)
# print("Final dtype:", batched.dtype)

def preprocess_image(image_path):
    with Image.open(image_path) as img:
        image = np.array(img.convert("RGB"))

    image_float = image.astype(np.float32)
    normalized = image_float / 127.5 - 1.0
    chw = np.transpose(normalized, (2, 0, 1))
    tensor = np.expand_dims(chw, axis=0)

    return tensor

def postprocess_image(tensor):
    chw = np.squeeze(tensor, axis=0)
    normalized = np.transpose(chw, (1,2,0))
    image_float = (normalized + 1.0) * 127.5
    image = np.round(image_float).clip(0, 255).astype(np.uint8)

    return image

def l1_loss(original, reconstructed):
    difference = original - reconstructed

    absolute_error = np.abs(difference)

    cycle_loss = np.mean(absolute_error)

    return cycle_loss

with Image.open(image_path) as img:
        original = np.array(img.convert("RGB"))

reconstructed = postprocess_image(preprocess_image(image_path))

fig, axes = plt.subplots(1, 2, figsize=(12, 8))

axes[0].imshow(original)
axes[0].axis("off")

axes[1].imshow(reconstructed)
axes[1].axis("off")

plt.tight_layout()
plt.show()

print(np.array_equal(original, reconstructed))
print("L1 loss: ", l1_loss(original.astype(np.float32), reconstructed.astype(np.float32)))