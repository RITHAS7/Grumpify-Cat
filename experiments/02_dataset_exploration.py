from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

project_root = Path(__file__).resolve().parent.parent

dataset_path = project_root / "data" / "grumpifycat"

print("Project root:", project_root)
print("Dataset path:", dataset_path)
print("Dataset exists:", dataset_path.exists())

domain_a = dataset_path / "trainA"
domain_b = dataset_path / "trainB"

print("Domain A exists:", domain_a.exists())
print("Domain B exists:", domain_b.exists())

images_a = list(domain_a.glob("*.jpg"))
images_b = list(domain_b.glob("*.jpg"))

print("Number of JPG images in A:", len(images_a))
print("Number of JPG images in B:", len(images_b))

def get_image_paths(folder):
    valid_extensions = [".jpg", ".jpeg", ".png"]
    all_files = folder.iterdir()

    images = []
    for file in all_files:
        if file.is_file() and file.suffix.lower() in valid_extensions:
            images.append(file)
    return sorted(images)

images_a = get_image_paths(domain_a)
images_b = get_image_paths(domain_b)

print("Number of images in A:", len(images_a))
print("Number of images in B:", len(images_b))


sample_path = images_a[0]

with Image.open(sample_path) as img:
    print("Filename:", sample_path.name)
    print("Image size:", img.size)
    print("Image mode:", img.mode)
    print("Image format:", img.format)

    image_array = np.array(img)

print("Array shape:", image_array.shape)
print("Array dtype:", image_array.dtype)
print("Minimum pixel value:", image_array.min())
print("Maximum pixel value:", image_array.max())

print("First pixel:", image_array[0, 0])
print("First 3 rows and columns:")
print(image_array[:3, :3])

plt.imshow(image_array)
plt.title("Sample from Domain A")
plt.axis("off")
plt.show()

def analyze_images(image_paths):
    widths = []
    heights = []
    modes = Counter()
    corrupted = []

    for path in image_paths:
        try:
            with Image.open(path) as img:
                img.load()

                width, height = img.size

                widths.append(width)
                heights.append(height)

                modes[img.mode] += 1

        except (OSError, ValueError):
            corrupted.append(path)

    return widths, heights, modes, corrupted

def print_dataset_stats(image_paths):
    widths, heights, modes, corrupted = analyze_images(image_paths)

    print(f"Min width: {np.min(widths)}, Max width: {np.max(widths)}, Mean width: {np.mean(widths):.2f}")
    print(f"Min height: {np.min(heights)}, Max height: {np.max(heights)}, Mean height: {np.mean(heights):.2f}")
    print(f"Image modes: {dict(modes)}")
    print(f"Corrupted images: {len(corrupted)}")

print_dataset_stats(images_a)
print_dataset_stats(images_b)

images_array_a = []
images_array_b = []

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for path in images_a:
    if len(images_array_a) >= 3:
        break
    with Image.open(path) as img:
        image_array = np.array(img)
        axes[0, len(images_array_a)].imshow(image_array)
        axes[0, len(images_array_a)].axis("off")
        images_array_a.append(image_array)


for path in images_b:
    if len(images_array_b) >= 3:
        break
    with Image.open(path) as img:
        image_array = np.array(img)
        axes[1, len(images_array_b)].imshow(image_array)
        axes[1, len(images_array_b)].axis("off")
        images_array_b.append(image_array)

    

plt.tight_layout()
plt.show()