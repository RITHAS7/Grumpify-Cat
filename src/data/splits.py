import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def get_image_paths(folder):
	valid_extensions = [".jpg", ".jpeg", ".png"]
	all_files = folder.iterdir()

	images = []
	for file in all_files:
		if file.is_file() and file.suffix.lower() in valid_extensions:
			images.append(file)
	return sorted(images)


def split_dataset(image_paths, train_ratio=0.8,
				  val_ratio=0.1, seed=42):
	paths = image_paths.copy()

	rng = random.Random(seed)
	rng.shuffle(paths)

	total = len(paths)

	train_size = int(total * train_ratio)
	val_size = int(total * val_ratio)

	train_paths = paths[:train_size]
	val_paths = paths[train_size:train_size + val_size]
	test_paths = paths[train_size + val_size:]

	return train_paths, val_paths, test_paths


def file_hash(path, chunk_size=1024 * 1024):
	digest = hashlib.sha256()
	with open(path, "rb") as file:
		for chunk in iter(lambda: file.read(chunk_size), b""):
			digest.update(chunk)
	return digest.hexdigest()


def decoded_rgb_pixel_hash(path):
	with Image.open(path) as image:
		rgb_image = np.asarray(image.convert("RGB"))

	digest = hashlib.sha256()
	digest.update(f"{rgb_image.shape[1]}x{rgb_image.shape[0]}x3\0".encode())
	digest.update(rgb_image.tobytes())
	return digest.hexdigest()


def find_duplicate_groups(split_paths):
	path_splits = defaultdict(set)
	for split_name, paths in split_paths.items():
		for path in paths:
			path_splits[Path(path)].add(split_name)

	duplicate_groups = []
	for kind, hash_function in (
		("exact-file", file_hash),
		("decoded-rgb-pixel", decoded_rgb_pixel_hash),
	):
		hash_paths = defaultdict(list)
		for path in path_splits:
			hash_paths[hash_function(path)].append(path)

		for digest, paths in hash_paths.items():
			if len(paths) > 1:
				paths = sorted(paths)
				duplicate_groups.append({
					"kind": kind,
					"hash": digest,
					"paths": paths,
					"splits": sorted({
						split_name
						for path in paths
						for split_name in path_splits[path]
					}),
				})

	return duplicate_groups


def resolve_duplicate_leakage(split_paths, duplicate_groups):
	split_names = list(split_paths)
	split_priority = {name: index for index, name in enumerate(split_names)}
	parent = {}

	def find(path):
		parent.setdefault(path, path)
		if parent[path] != path:
			parent[path] = find(parent[path])
		return parent[path]

	def union(first, second):
		first_root = find(first)
		second_root = find(second)
		if first_root != second_root:
			parent[second_root] = first_root

	for group in duplicate_groups:
		paths = group["paths"]
		for path in paths[1:]:
			union(paths[0], path)

	path_split = {
		Path(path): split_name
		for split_name, paths in split_paths.items()
		for path in paths
	}
	components = defaultdict(list)
	for path in parent:
		components[find(path)].append(path)

	target_splits = {}
	for paths in components.values():
		counts = defaultdict(int)
		for path in paths:
			counts[path_split[path]] += 1
		if len(counts) < 2:
			continue

		target = min(
			counts,
			key=lambda split_name: (
				-counts[split_name],
				split_priority[split_name]
			)
		)
		for path in paths:
			target_splits[path] = target

	resolved_paths = {name: [] for name in split_names}
	changed = []
	for split_name, paths in split_paths.items():
		for path in paths:
			path = Path(path)
			target = target_splits.get(path, split_name)
			resolved_paths[target].append(path)
			if target != split_name:
				changed.append((path, split_name, target))

	return resolved_paths, changed


def verify_split_integrity(split_paths, all_paths):
	split_sets = {
		split_name: set(map(Path, paths))
		for split_name, paths in split_paths.items()
	}
	seen = set()
	for split_name, paths in split_sets.items():
		overlap = seen.intersection(paths)
		if overlap:
			raise AssertionError(
				f"Images occur in multiple splits ({split_name}): {sorted(overlap)}"
			)
		seen.update(paths)

	expected = set(map(Path, all_paths))
	if seen != expected:
		missing = sorted(expected - seen)
		unexpected = sorted(seen - expected)
		raise AssertionError(
			f"Split coverage mismatch; missing={missing}, unexpected={unexpected}"
		)
	return True


def save_split_manifest(manifest_path, dataset_root, assignments, seed=42):
	manifest_path = Path(manifest_path)
	dataset_root = Path(dataset_root).resolve()
	manifest = {
		"version": 1,
		"seed": seed,
		"splits": {
			split_name: {
				domain: [
					Path(path).resolve().relative_to(dataset_root).as_posix()
					for path in paths
				]
				for domain, paths in domains.items()
			}
			for split_name, domains in assignments.items()
		},
	}

	manifest_path.parent.mkdir(parents=True, exist_ok=True)
	manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def load_split_manifest(manifest_path, dataset_root):
	manifest_path = Path(manifest_path)
	dataset_root = Path(dataset_root).resolve()
	manifest = json.loads(manifest_path.read_text())
	return {
		split_name: {
			domain: [dataset_root / path for path in paths]
			for domain, paths in domains.items()
		}
		for split_name, domains in manifest["splits"].items()
	}
