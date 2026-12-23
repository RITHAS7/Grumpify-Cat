import torch

from src.data.dataset import UnpairedImageDataset

from src.data.transforms import (
    get_train_transform,
    get_eval_transform
)
from src.data.splits import (
    load_split_manifest
)
from torch.utils.data import DataLoader

def create_dataloaders(
    dataset_root,
    manifest_path,
    image_size=128,
    batch_size=1,
    num_workers=0,
    seed=42
):
    splits = load_split_manifest(
        manifest_path,
        dataset_root
    )

    train_paths = splits["train"]
    val_paths = splits["validation"]
    test_paths = splits["test"]

    train_transform = get_train_transform(image_size)

    eval_transform = get_eval_transform(image_size)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_dataset = UnpairedImageDataset(
        paths_a=train_paths["A"],
        paths_b=train_paths["B"],
        transform=train_transform,
        unpaired=True
    )

    val_dataset = UnpairedImageDataset(
        paths_a=val_paths["A"],
        paths_b=val_paths["B"],
        transform=eval_transform,
        unpaired=False
    )

    test_dataset = UnpairedImageDataset(
        paths_a=test_paths["A"],
        paths_b=test_paths["B"],
        transform=eval_transform,
        unpaired=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader