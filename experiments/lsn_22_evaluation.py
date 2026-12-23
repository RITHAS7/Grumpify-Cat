from PIL import Image

from src.inference.translator import CycleGANTranslator
import matplotlib.pyplot as plt

translator = CycleGANTranslator(
    checkpoint_path="checkpoints/grumpifycat_256_baseline/latest.pth",
    device="cuda")

input_image_path = "data/grumpifycat/trainA/Russian_Blue_13_cat0.jpg"

with Image.open(input_image_path) as image:
    output_image = translator.translate_image(image, direction="A2B")

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image)
axes[0].set_title("Input Image")
axes[0].axis('off')
axes[1].imshow(output_image)
axes[1].set_title("Translated Image")
axes[1].axis('off')

plt.tight_layout()
plt.show()