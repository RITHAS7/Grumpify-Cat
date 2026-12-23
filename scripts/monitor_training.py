#!/usr/bin/env python3
"""Live terminal dashboard for CycleGAN training metrics."""

import argparse
import csv
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import yaml
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text


LOSS_METRICS = (
    ("loss_G", "Generator"),
    ("loss_adv_ab", "Adv A → B"),
    ("loss_adv_ba", "Adv B → A"),
    ("loss_cycle_a", "Cycle A"),
    ("loss_cycle_b", "Cycle B"),
    ("loss_identity_a", "Identity A"),
    ("loss_identity_b", "Identity B"),
    ("loss_D_A", "Discriminator A"),
    ("loss_D_B", "Discriminator B"),
)
LEARNING_RATE_METRICS = (
    ("lr_G", "Generator"),
    ("lr_D_A", "Discriminator A"),
    ("lr_D_B", "Discriminator B"),
)
REQUIRED_FIELDS = {"epoch"} | {
    name for name, _ in (*LOSS_METRICS, *LEARNING_RATE_METRICS)
}
SPARK_CHARS = "▁▂▃▄▅▆▇█"


class EpochPace:
    """Track only newly completed epochs observed during this dashboard session."""

    def __init__(self) -> None:
        self.samples: deque[tuple[float, int]] = deque(maxlen=6)

    def observe(self, epoch: int, now: float) -> None:
        if self.samples and epoch < self.samples[-1][1]:
            self.samples.clear()
        if not self.samples or epoch > self.samples[-1][1]:
            self.samples.append((now, epoch))

    def remaining_seconds(self, total_epochs: int) -> float | None:
        if len(self.samples) < 3:
            return None
        elapsed = self.samples[-1][0] - self.samples[0][0]
        completed = self.samples[-1][1] - self.samples[0][1]
        if elapsed < 10 or completed < 2:
            return None
        rate = completed / elapsed
        return max(0, total_epochs - self.samples[-1][1]) / rate


def load_config(path: Path) -> tuple[str, int, Path]:
    with path.open(encoding="utf-8") as config_file:
        config: Any = yaml.safe_load(config_file)

    experiment_name = config["experiment"]["name"]
    total_epochs = int(config["training"]["epochs"])
    output_dir = Path(config["logging"]["output_dir"]) / experiment_name
    if not isinstance(experiment_name, str) or not experiment_name:
        raise ValueError("experiment.name must be a non-empty string")
    if total_epochs <= 0:
        raise ValueError("training.epochs must be greater than zero")
    return experiment_name, total_epochs, output_dir


def read_metrics(path: Path) -> tuple[list[dict[str, float]], str | None]:
    try:
        with path.open(newline="", encoding="utf-8") as metrics_file:
            reader = csv.DictReader(metrics_file)
            if not reader.fieldnames:
                return [], "Waiting for a complete metrics header."
            missing = REQUIRED_FIELDS.difference(reader.fieldnames)
            if missing:
                return [], f"Metrics header is incomplete: {', '.join(sorted(missing))}"

            rows = []
            for row in reader:
                if None in row or any(row.get(field) in (None, "") for field in REQUIRED_FIELDS):
                    continue
                try:
                    values = {field: float(row[field]) for field in REQUIRED_FIELDS}
                    if not all(math.isfinite(value) for value in values.values()):
                        continue
                    values["epoch"] = int(values["epoch"])
                except (TypeError, ValueError, OverflowError):
                    continue
                rows.append(values)
    except FileNotFoundError:
        return [], "Waiting for the metrics file."
    except (OSError, UnicodeError, csv.Error):
        return [], "Metrics file is being updated; waiting for a readable snapshot."

    if not rows:
        return [], "Waiting for a complete metrics row."
    return rows, None


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "—"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02}:{minutes:02}:{seconds:02}"
    return f"{minutes:02}:{seconds:02}"


def format_value(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    if metric.startswith("lr_"):
        return f"{value:.2e}"
    return f"{value:.4f}"


def sparkline(values: list[float]) -> str:
    values = values[-24:]
    if not values:
        return ""
    low, high = min(values), max(values)
    if low == high:
        return SPARK_CHARS[0] * len(values)
    return "".join(
        SPARK_CHARS[round((value - low) / (high - low) * (len(SPARK_CHARS) - 1))]
        for value in values
    )


def build_dashboard(
    console: Console,
    experiment_name: str,
    total_epochs: int,
    metrics_path: Path,
    rows: list[dict[str, float]],
    status: str | None,
    elapsed: float,
    eta: float | None,
) -> Group:
    latest = rows[-1] if rows else {}
    previous = rows[-2] if len(rows) > 1 else {}
    completed = int(latest.get("epoch", 0))

    summary = Table.grid(expand=True, padding=(0, 1))
    summary.add_column(ratio=2, no_wrap=True, overflow="ellipsis")
    summary.add_column(justify="right", ratio=1, no_wrap=True, overflow="ellipsis")
    summary.add_row(
        Text(experiment_name, style="bold bright_cyan"),
        Text(f"EPOCH {completed}/{total_epochs}", style="bold"),
    )
    details = status or f"Live · {metrics_path}"
    summary.add_row(
        Text(f"Elapsed (observed) {format_duration(elapsed)}", style="bright_white"),
        Text(f"ETA {format_duration(eta)}", style="bright_white"),
    )
    summary.add_row(Text(details, style="dim", overflow="ellipsis"), Text(""))

    progress = Progress(
        BarColumn(bar_width=None, complete_style="bright_cyan", finished_style="green"),
        TextColumn("[bold]{task.completed:.0f}/{task.total:.0f} epochs"),
        expand=True,
        console=console,
    )
    task = progress.add_task("training", total=total_epochs)
    progress.update(task, completed=min(completed, total_epochs))

    table = Table(
        box=box.SIMPLE_HEAD,
        expand=True,
        show_edge=False,
        header_style="bold bright_white",
        padding=(0, 1),
    )
    table.add_column("Metric", width=18, no_wrap=True)
    table.add_column("Latest", width=10, justify="right", no_wrap=True)
    table.add_column("Previous", width=10, justify="right", no_wrap=True)
    table.add_column("Change", width=10, justify="right", no_wrap=True)
    show_sparklines = console.width >= 76
    if show_sparklines:
        table.add_column("History", width=12, no_wrap=True, style="bright_cyan")

    for metric, label in (*LOSS_METRICS, *LEARNING_RATE_METRICS):
        current = latest.get(metric)
        prior = previous.get(metric)
        change = current - prior if current is not None and prior is not None else None
        table.add_row(
            label,
            Text(format_value(metric, current), style="bold cyan"),
            format_value(metric, prior),
            f"{change:+.2e}" if change is not None and metric.startswith("lr_") else (
                f"{change:+.4f}" if change is not None else "—"
            ),
            *(
                [sparkline([row[metric] for row in rows if metric in row])]
                if show_sparklines and metric.startswith("loss_")
                else ([""] if show_sparklines else [])
            ),
        )

    return Group(
        Panel(summary, title="CYCLEGAN · TRAINING MONITOR", border_style="bright_cyan"),
        Panel(progress, title="Progress", border_style="blue"),
        Panel(table, title="Metrics · changes are numerical, not quality judgments", border_style="magenta"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Live CycleGAN training dashboard.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML configuration.")
    args = parser.parse_args()

    try:
        experiment_name, total_epochs, output_dir = load_config(args.config)
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as error:
        parser.error(f"could not load a valid config: {error}")

    console = Console()
    metrics_path = output_dir / "metrics.csv"
    pace = EpochPace()
    started = time.monotonic()

    try:
        with Live(console=console, auto_refresh=False, screen=False) as live:
            while True:
                now = time.monotonic()
                rows, status = read_metrics(metrics_path)
                if rows:
                    pace.observe(int(rows[-1]["epoch"]), now)
                completed = int(rows[-1]["epoch"]) if rows else 0
                eta = pace.remaining_seconds(total_epochs) if rows else None
                if completed >= total_epochs:
                    status = "Training complete."
                    eta = 0
                elif rows and status is None:
                    status = "Live · losses are shown without a good/bad trend label."
                live.update(
                    build_dashboard(
                        console=console,
                        experiment_name=experiment_name,
                        total_epochs=total_epochs,
                        metrics_path=metrics_path,
                        rows=rows,
                        status=status,
                        elapsed=now - started,
                        eta=eta,
                    ),
                    refresh=True,
                )
                time.sleep(2)
    except KeyboardInterrupt:
        console.print("[dim]Monitor stopped.[/dim]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
