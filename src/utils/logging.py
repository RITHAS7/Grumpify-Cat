import csv
import os
from pathlib import Path
import matplotlib.pyplot as plt

def log_to_csv(history, file_path):

    if not history:
        return

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(file_path, mode="w", newline="") as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()

        writer.writerows(history)


    plot_groups = {
        "total_generator_loss": ("loss_G",),
        "generator_adversarial_losses": ("loss_adv_ab", "loss_adv_ba"),
        "cycle_consistency_losses": ("loss_cycle_a", "loss_cycle_b"),
        "identity_losses": ("loss_identity_a", "loss_identity_b"),
        "discriminator_losses": ("loss_D_A", "loss_D_B"),
        "learning_rates": ("lr_G", "lr_D_A", "lr_D_B"),
    }

    with open(file_path, mode="r", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    if not rows:
        return

    plot_dir = os.path.join(os.path.dirname(file_path) or ".", "plots")
    os.makedirs(plot_dir, exist_ok=True)

    x_field = "epoch" if "epoch" in rows[0] else "global_step"

    for plot_name, metric_names in plot_groups.items():
        available_metrics = [name for name in metric_names if name in rows[0]]
        if not available_metrics:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        x_values = []
        y_values_by_metric = {name: [] for name in available_metrics}

        for index, row in enumerate(rows):
            try:
                x_values.append(float(row.get(x_field, index)))
            except (TypeError, ValueError):
                x_values.append(index)

            for metric in available_metrics:
                try:
                    y_values_by_metric[metric].append(float(row[metric]))
                except (TypeError, ValueError):
                    y_values_by_metric[metric].append(float("nan"))

        for metric, y_values in y_values_by_metric.items():
            ax.plot(x_values, y_values, label=metric, marker="o", markersize=3)

        ax.set_xlabel(x_field)
        ax.set_ylabel("Value")
        ax.set_title(plot_name.replace("_", " ").title())
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f"{plot_name}.png"), dpi=150)
        plt.close(fig)