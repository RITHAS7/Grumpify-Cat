"""Compare Grumpify Cat validation outputs. Run from the repository root."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

LABELS = ["Baseline", "Identity 2.5", "Cycle 5", "9 blocks / 100 ep", "9 blocks / 200 ep"]
METRICS = [f"{task}_{metric}" for task in ("cycle", "identity")
           for metric in ("mae", "psnr", "ssim")]
KEY = ["domain", "filename"]
VIEWS = ["translated", "reconstructed", "identity"]


def choose_runs(root, indices):
    if root.name not in ("validation", "val"):
        raise ValueError("Point --root to the validation folder, for example outputs/evaluation/validation.")
    runs = sorted(p.parent for p in root.glob("*/*/metrics.csv"))
    for i, run in enumerate(runs, 1):
        print(f"{i:3}  {run.relative_to(root)}")
    if len(runs) < 5:
        raise ValueError(f"Found {len(runs)} runs under {root}. Evaluate missing validation checkpoints first.")
    if indices is None:
        print("Enter five folder numbers separated by spaces in this order:")
        print(" | ".join(LABELS))
        indices = [int(i) for i in input("> ").split()]
    if len(set(indices)) != 5 or len(indices) != 5 or any(i < 1 or i > len(runs) for i in indices):
        raise ValueError("Select five distinct numbers from the list.")
    print("Repeat this selection with --runs", *indices)
    return {label: runs[i-1] for label, i in zip(LABELS, indices)}


def image_path(run, key, view):
    domain, filename = key
    direction = "A2B" if domain == "A" else "B2A"
    return run / direction / Path(filename).stem / (view + ".png")


def load_runs(runs):
    frames = []
    keys = None
    for label, run in runs.items():
        df = pd.read_csv(run / "metrics.csv", usecols=KEY + ["direction"] + METRICS)
        if df[KEY].isna().any().any() or df.duplicated(KEY).any():
            raise ValueError(f"{run}: missing or duplicate domain/filename keys")
        if df.domain.value_counts().to_dict() != {"A": 8, "B": 21}:
            raise ValueError(f"{run}: expected 8 A and 21 B validation images")
        if not df.domain.map({"A": "A2B", "B": "B2A"}).eq(df.direction).all():
            raise ValueError(f"{run}: inconsistent directions")
        frame = df.set_index(KEY)
        if keys is None:
            keys = frame.index
        mismatch = keys.symmetric_difference(frame.index)
        if len(mismatch):
            raise ValueError(f"{run}: mismatched images {mismatch.tolist()}")
        frame = frame.loc[keys].copy()
        for col in METRICS:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
        frame["experiment"] = label
        frames.append(frame.reset_index())
    return keys, pd.concat(frames, ignore_index=True)


def read_image(path):
    with Image.open(path) as im:
        im.load()
        return im.convert("RGB")


def write_grids(runs, keys, out):
    # Each sheet shows the same five inputs across all models, with one original column.
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 19)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = small = ImageFont.load_default()
    for domain, direction in [("A", "A2B"), ("B", "B2A")]:
        subset = [key for key in keys if key[0] == domain]
        for start in range(0, len(subset), 5):
            batch = subset[start:start+5]
            sheets = {}
            for view in VIEWS:
                sheet = Image.new("RGB", (6*270, 74 + 295*len(batch)), "#16191e")
                draw = ImageDraw.Draw(sheet)
                draw.text((10, 6), f"{direction}   /   {view.upper()}   /   VALIDATION", font=font, fill="#ffca80")
                for col, label in enumerate(["Original", *runs]):
                    draw.text((col*270+8, 40), label, font=font, fill="white")
                sheets[view] = sheet
            for row, key in enumerate(batch):
                y = 72 + row*295
                original = read_image(image_path(next(iter(runs.values())), key, "original"))
                for sheet in sheets.values():
                    sheet.paste(original.resize((256, 256)), (8, y))
                    ImageDraw.Draw(sheet).text((8, y+261), key[1], font=small, fill="#dce1eb")
                for col, run in enumerate(runs.values(), 1):
                    source = read_image(image_path(run, key, "original"))
                    if source.size != original.size or source.tobytes() != original.tobytes():
                        raise ValueError(f"Original pixels differ for {key} in {run}. Check preprocessing.")
                    for view, sheet in sheets.items():
                        photo = read_image(image_path(run, key, view))
                        sheet.paste(photo.resize((256, 256)), (col*270+8, y))
            for view, sheet in sheets.items():
                sheet.save(out / view / f"{direction}_{start//5+1:02}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/evaluation/validation"))
    parser.add_argument("--runs", type=int, nargs=5, help="Five indices in the displayed experiment order")
    args = parser.parse_args()
    runs = choose_runs(args.root, args.runs)
    keys, results = load_runs(runs)
    out = Path("outputs/comparisons/validation") / datetime.now().strftime("five_runs_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    for view in VIEWS:
        (out / view).mkdir()
    pd.DataFrame(list(runs.items()), columns=["experiment", "folder"]).to_csv(out / "runs.csv", index=False)
    results.to_csv(out / "all_metrics.csv", index=False)
    for direction, rows in results.groupby("direction"):
        # Match the original summaries. Keep infinite PSNR in the raw CSV only.
        grouped = rows.replace([np.inf, -np.inf], np.nan).groupby("experiment")[METRICS]
        for stat in ("mean", "std", "count"):
            table = grouped.agg(stat).T[LABELS]
            table.to_csv(out / f"{direction}_{stat}s.csv", index_label="metric")
            if stat == "mean":
                print(direction, table.round(4).to_string(), sep="\n")
    write_grids(runs, keys, out)
    print(f"Complete: {len(results)} rows, 21 grids. Saved to {out}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Comparison stopped: {exc}") from exc
