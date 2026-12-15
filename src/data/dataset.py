import random

from PIL import Image
from torch.utils.data import Dataset

class UnpairedImageDataset(Dataset):
    def __init__(
        self,
        paths_a,
        paths_b,
        transform,
        unpaired=True
    ):
        self.paths_a = list(paths_a)
        self.paths_b = list(paths_b)
        self.transform = transform
        self.unpaired = unpaired
        if not self.paths_a or not self.paths_b:
            raise ValueError("Both domains must have at least one image.")

    def __len__(self):
        return max(len(self.paths_a), len(self.paths_b))

    def __getitem__(self, index):
        index_a = index % len(self.paths_a)

        if self.unpaired:
            index_b = random.randrange(len(self.paths_b))
        else:
            index_b = index % len(self.paths_b)

        path_a = self.paths_a[index_a]
        path_b = self.paths_b[index_b]

        with Image.open(path_a) as img_a:
            image_a = img_a.convert("RGB")
        with Image.open(path_b) as img_b:
            image_b = img_b.convert("RGB")

        if self.transform is not None:
            image_a = self.transform(image_a)
            image_b = self.transform(image_b)

        return {
            "A": image_a,
            "B": image_b,
            "A_path": str(path_a),
            "B_path": str(path_b)
        }

class ImageDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image