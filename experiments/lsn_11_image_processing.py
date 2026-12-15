import random
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from src.data.dataset import UnpairedImageDataset
from src.data.splits import (
    find_duplicate_groups,
    get_image_paths,
    load_split_manifest,
    resolve_duplicate_leakage,
    save_split_manifest,
    split_dataset,
    verify_split_integrity,
)
from src.data.transforms import (
    get_eval_transform,
    get_train_transform,
    tensor_to_image,
)

def resize_nearest(image, new_height, new_width):
    old_height, old_width = image.shape[:2]

    y_coords = np.linspace(0, old_height - 1, new_height)
    x_coords = np.linspace(0, old_width - 1, new_width)

    y_indices = np.floor(y_coords + 0.5).astype(int)
    x_indices = np.floor(x_coords + 0.5).astype(int)

    y_clipped = np.clip(y_indices, 0, old_height - 1)
    x_clipped = np.clip(x_indices, 0, old_width - 1)

    resized = np.zeros((new_height, new_width) + image.shape[2:], dtype=image.dtype)
    for r,c in np.ndindex(new_height, new_width):
        resized[r, c] = image[y_clipped[r], x_clipped[c]]

    return resized

# fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# axes[0, 0].imshow(original)
# axes[0, 0].axis("off")
# axes[0, 1].imshow(resizedhalf)
# axes[0, 1].axis("off")

# axes[1, 0].imshow(resizedquarter)
# axes[1, 0].axis("off")
# axes[1, 1].imshow(resizedeighth)
# axes[1, 1].axis("off")

# plt.tight_layout()
# plt.show()


def resize_bilinear(image, new_height, new_width):
    old_height, old_width = image.shape[:2]

    float_image = image.astype(np.float32)

    y_coords = np.linspace(0, old_height - 1, new_height)
    x_coords = np.linspace(0, old_width - 1, new_width)
    resized = np.zeros((new_height, new_width) + image.shape[2:], dtype=np.float32)

    for r,c in np.ndindex(new_height, new_width):
        x = x_coords[c]
        y = y_coords[r]

        x0 = int(np.floor(x))
        y0 = int(np.floor(y))

        x1 = min(x0 + 1, old_width - 1)
        y1 = min(y0 + 1, old_height - 1)

        dx = x - x0
        dy = y - y0

        p00 = float_image[y0, x0]
        p01 = float_image[y0, x1]
        p10 = float_image[y1, x0]
        p11 = float_image[y1, x1]

        top = (1 - dx) * p00 + dx * p01
        bottom = (1 - dx) * p10 + dx * p11
        resized[r, c] = (1 - dy) * top + dy * bottom

    return resized

def verify_interpolation():
    grayscale = np.array([
        [0, 100, 30, 240],
        [150, 250, 80, 10],
        [20, 40, 200, 120],
    ], dtype=np.uint8)
    rgb = np.stack(
        (grayscale, np.flipud(grayscale), np.fliplr(grayscale)),
        axis=-1
    )
    test_images = (
        grayscale,
        rgb,
        grayscale[:1, :],
        rgb[:, :1, :],
    )

    checked_cases = 0
    maximum_bilinear_error = 0.0
    for image in test_images:
        height, width = image.shape[:2]
        target_sizes = {
            (height, width),
            (1, 1),
            (1, width),
            (height, 1),
            (max(1, height - 1), max(1, width - 1)),
        }

        for new_height, new_width in target_sizes:
            nearest = resize_nearest(image, new_height, new_width)
            bilinear = resize_bilinear(image, new_height, new_width)
            expected_shape = (new_height, new_width) + image.shape[2:]

            assert nearest.shape == expected_shape
            assert bilinear.shape == expected_shape
            if (new_height, new_width) == (height, width):
                assert np.array_equal(nearest, image)
                assert np.allclose(bilinear, image.astype(np.float32))

            image_tensor = torch.as_tensor(image.astype(np.float32))
            if image.ndim == 2:
                image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
            else:
                image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)

            torch_bilinear = F.interpolate(
                image_tensor,
                size=(new_height, new_width),
                mode="bilinear",
                align_corners=True,
            )
            expected = torch_bilinear.squeeze(0)
            if image.ndim == 2:
                expected = expected.squeeze(0).numpy()
            else:
                expected = expected.permute(1, 2, 0).numpy()

            error = float(np.max(np.abs(bilinear - expected)))
            maximum_bilinear_error = max(maximum_bilinear_error, error)
            assert np.allclose(bilinear, expected, atol=1e-4, rtol=1e-5)
            checked_cases += 1

    return checked_cases, maximum_bilinear_error


def main():
    seed = 42
    image_size = 128
    batch_size = 4
    split_names = ("train", "validation", "test")
    domains = ("A", "B")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    project_root = Path(__file__).resolve().parent.parent
    dataset_root = project_root / "data" / "grumpifycat"
    manifest_path = project_root / "configs" / "dataset_splits.json"
    domain_paths = {
        "A": get_image_paths(dataset_root / "trainA"),
        "B": get_image_paths(dataset_root / "trainB"),
    }
    all_images = domain_paths["A"] + domain_paths["B"]

    if manifest_path.exists():
        assignments = load_split_manifest(manifest_path, dataset_root)
        for domain in domains:
            assigned_paths = {
                path
                for split_name in split_names
                for path in assignments[split_name][domain]
            }
            if assigned_paths != set(domain_paths[domain]):
                raise ValueError(
                    f"Manifest image coverage changed for domain {domain}; "
                    "review dataset_splits.json before continuing."
                )
    else:
        assignments = {
            split_name: {domain: [] for domain in domains}
            for split_name in split_names
        }
        for domain in domains:
            domain_splits = split_dataset(domain_paths[domain], seed=seed)
            for split_name, paths in zip(split_names, domain_splits):
                assignments[split_name][domain] = paths

    original_assignments = {
        split_name: {
            domain: list(assignments[split_name][domain])
            for domain in domains
        }
        for split_name in split_names
    }
    original_path_split = {
        path: split_name
        for split_name in split_names
        for domain in domains
        for path in assignments[split_name][domain]
    }

    split_paths = {
        split_name: [
            path
            for domain in domains
            for path in assignments[split_name][domain]
        ]
        for split_name in split_names
    }
    duplicate_groups = find_duplicate_groups(split_paths)
    resolved_paths, changed_assignments = resolve_duplicate_leakage(
        split_paths,
        duplicate_groups,
    )
    resolved_path_split = {
        path: split_name
        for split_name, paths in resolved_paths.items()
        for path in paths
    }

    assignments = {
        split_name: {domain: [] for domain in domains}
        for split_name in split_names
    }
    for old_split in split_names:
        for domain in domains:
            for path in original_assignments[old_split][domain]:
                assignments[resolved_path_split[path]][domain].append(path)

    def split_counts(split_assignments):
        return {
            split_name: {
                domain: len(split_assignments[split_name][domain])
                for domain in domains
            }
            for split_name in split_names
        }

    previous_counts = split_counts(original_assignments)
    current_counts = split_counts(assignments)

    print(f"Duplicate groups: {len(duplicate_groups)}")
    for kind in ("exact-file", "decoded-rgb-pixel"):
        kind_groups = [group for group in duplicate_groups if group["kind"] == kind]
        print(f"  {kind}: {len(kind_groups)} group(s)")
        for group in kind_groups:
            members = []
            for path in group["paths"]:
                split_name = original_path_split[path]
                relative_path = path.relative_to(dataset_root).as_posix()
                members.append(f"{split_name}/{relative_path}")
            print(f"    {group['hash'][:12]}: " + " | ".join(members))

    if changed_assignments:
        print(f"Leakage resolution moved {len(changed_assignments)} image(s):")
        for split_name in split_names:
            previous = previous_counts[split_name]
            current = current_counts[split_name]
            previous_total = sum(previous.values())
            current_total = sum(current.values())
            print(
                f"  {split_name}: total {previous_total}->{current_total}; "
                f"A {previous['A']}->{current['A']}, "
                f"B {previous['B']}->{current['B']}"
            )
    else:
        print("Split assignments unchanged; no duplicate leakage required correction.")

    for domain in domains:
        domain_assignments = {
            split_name: assignments[split_name][domain]
            for split_name in split_names
        }
        assert verify_split_integrity(domain_assignments, domain_paths[domain])

    final_split_paths = {
        split_name: [
            path
            for domain in domains
            for path in assignments[split_name][domain]
        ]
        for split_name in split_names
    }
    assert verify_split_integrity(final_split_paths, all_images)

    save_split_manifest(manifest_path, dataset_root, assignments, seed=seed)
    restored_assignments = load_split_manifest(manifest_path, dataset_root)
    assert restored_assignments == assignments
    print(f"Manifest round-trip passed: {manifest_path.relative_to(project_root)}")
    print("Split disjointness and full image coverage: passed")

    train_dataset = UnpairedImageDataset(
        assignments["train"]["A"],
        assignments["train"]["B"],
        get_train_transform(image_size),
        unpaired=True,
    )
    validation_dataset = UnpairedImageDataset(
        assignments["validation"]["A"],
        assignments["validation"]["B"],
        get_eval_transform(image_size),
        unpaired=False,
    )
    test_dataset = UnpairedImageDataset(
        assignments["test"]["A"],
        assignments["test"]["B"],
        get_eval_transform(image_size),
        unpaired=False,
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    loaders = {
        "train": train_loader,
        "validation": validation_loader,
        "test": test_loader,
    }

    loader_batches = {}
    for split_name, loader in loaders.items():
        assert len(loader) == ceil(len(loader.dataset) / batch_size)
        assert len(loader) > 0
        if split_name == "train":
            assert isinstance(loader.sampler, RandomSampler)
        else:
            assert isinstance(loader.sampler, SequentialSampler)

        batch = next(iter(loader))
        expected_batch_size = min(batch_size, len(loader.dataset))
        for domain in ("A", "B"):
            tensor = batch[domain]
            assert tensor.shape == (
                expected_batch_size,
                3,
                image_size,
                image_size,
            )
            assert tensor.dtype == torch.float32
            assert tensor.min().item() >= -1.00001
            assert tensor.max().item() <= 1.00001
        loader_batches[split_name] = batch
        print(
            f"{split_name} loader: {len(loader)} batch(es), "
            f"shape={tuple(batch['A'].shape)}, dtype={batch['A'].dtype}"
        )

    for evaluation_dataset in (validation_dataset, test_dataset):
        first = evaluation_dataset[0]
        second = evaluation_dataset[0]
        assert torch.equal(first["A"], second["A"])
        assert torch.equal(first["B"], second["B"])
    print("Validation/test transforms deterministic: passed")

    if len(train_dataset.paths_b) > 1:
        sampling_dataset = UnpairedImageDataset(
            train_dataset.paths_a,
            train_dataset.paths_b,
            transform=None,
            unpaired=True,
        )
        random.seed(seed)
        sampled_paths = {
            sampling_dataset[0]["B_path"]
            for _ in range(24)
        }
        assert len(sampled_paths) > 1
        print(f"Random unpaired sampling: passed ({len(sampled_paths)} B images sampled)")
    else:
        print("Random unpaired sampling: not applicable (one training image in domain B)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_batch = loader_batches["train"]["A"]
    if device.type == "cuda":
        cuda_batch = cpu_batch.to(device)
        assert cuda_batch.device.type == "cuda"
        assert torch.equal(cuda_batch.cpu(), cpu_batch)
        print("CUDA transfer round-trip: passed")
    else:
        assert cpu_batch.to(torch.device("cpu")).device.type == "cpu"
        print("CUDA transfer: skipped (CUDA unavailable)")

    interpolation_cases, max_interpolation_error = verify_interpolation()
    print(
        f"Interpolation checks: {interpolation_cases} passed; "
        f"max bilinear error vs PyTorch={max_interpolation_error:.6g}"
    )

    source_path = train_dataset.paths_a[0]
    with Image.open(source_path) as image:
        original = np.asarray(image.convert("RGB"))

    height, width = original.shape[:2]
    preview_size = (max(1, height // 2), max(1, width // 2))
    nearest = resize_nearest(original, *preview_size)
    bilinear = np.clip(
        resize_bilinear(original, *preview_size), 0, 255
    ).astype(np.uint8)

    output_dir = project_root / "experiments" / "outputs" / "lesson11"
    output_dir.mkdir(parents=True, exist_ok=True)

    interpolation_figure, interpolation_axes = plt.subplots(1, 3, figsize=(12, 4))
    for axis, image, title in zip(
        interpolation_axes,
        (original, nearest, bilinear),
        ("Original", "Nearest", "Bilinear"),
    ):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    interpolation_figure.tight_layout()
    interpolation_figure.savefig(output_dir / "interpolation_comparison.png", dpi=140)

    train_transform = get_train_transform(image_size)
    augmentation_figure, augmentation_axes = plt.subplots(2, 3, figsize=(9, 6))
    for axis in augmentation_axes.flat:
        augmented = train_transform(Image.fromarray(original))
        axis.imshow(tensor_to_image(augmented))
        axis.axis("off")
    augmentation_figure.tight_layout()
    augmentation_figure.savefig(output_dir / "augmentation_grid.png", dpi=140)

    unpaired_figure, unpaired_axes = plt.subplots(2, 4, figsize=(12, 6))
    for column in range(4):
        sample = train_dataset[column % len(train_dataset)]
        unpaired_axes[0, column].imshow(tensor_to_image(sample["A"]))
        unpaired_axes[1, column].imshow(tensor_to_image(sample["B"]))
        unpaired_axes[0, column].axis("off")
        unpaired_axes[1, column].axis("off")
    unpaired_axes[0, 0].set_ylabel("Domain A")
    unpaired_axes[1, 0].set_ylabel("Domain B")
    unpaired_figure.tight_layout()
    unpaired_figure.savefig(output_dir / "unpaired_samples.png", dpi=140)
    plt.close("all")

    print(f"Visualizations saved under {output_dir.relative_to(project_root)}")
    print(
        "Verification summary: split coverage, duplicate leakage, manifest, "
        "interpolation, loaders, transforms, and unpaired sampling passed."
    )


if __name__ == "__main__":
    main()