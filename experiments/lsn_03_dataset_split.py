from pathlib import Path
from src.data.splits import get_image_paths, split_dataset

def verify_split(train_paths, val_paths, test_paths):
    all_paths = set(train_paths + val_paths + test_paths)
    total_count = len(all_paths)

    if total_count != len(train_paths) + len(val_paths) + len(test_paths):
        print("Error: Overlapping paths detected.")
        return False

    print("Total unique paths:", total_count)
    print("Train paths:", len(train_paths))
    print("Validation paths:", len(val_paths))
    print("Test paths:", len(test_paths))

    return True

def unpaired_sampling(a,b):
    max_len = max(len(a), len(b))

    for i in range(max_len):
        print(a[i % len(a)],b[i % len(b)])

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "data" / "grumpifycat"
    domain_a = dataset_path / "trainA"
    domain_b = dataset_path / "trainB"

    train_paths_a, val_paths_a, test_paths_a = split_dataset(get_image_paths(domain_a))
    train_paths_b, val_paths_b, test_paths_b = split_dataset(get_image_paths(domain_b))

    print("Domain A - Train:", len(train_paths_a), "Validation:", len(val_paths_a), "Test:", len(test_paths_a))
    print("Domain B - Train:", len(train_paths_b), "Validation:", len(val_paths_b), "Test:", len(test_paths_b))

    assert set(train_paths_a + val_paths_a + test_paths_a) == set(get_image_paths(domain_a))
    assert set(train_paths_b + val_paths_b + test_paths_b) == set(get_image_paths(domain_b))

    print("Verifying split for Domain A:")
    verify_split(train_paths_a, val_paths_a, test_paths_a)

    print("Verifying split for Domain B:")
    verify_split(train_paths_b, val_paths_b, test_paths_b)

    unpaired_sampling(["A0", "A1", "A2"], ["B0", "B1", "B2", "B3", "B4"])
    unpaired_sampling(["A0", "A1", "A2", "A3", "A4"], ["B0", "B1", "B2"])