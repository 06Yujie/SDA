"""Training metrics and loss curves."""

import csv
import warnings
from pathlib import Path


STEP_FIELDS = ("epoch", "step", "lr", "loss", "L_pair", "L_dir", "L_margin", "L_SDA",
               "log_alpha", "alpha", "beta")
EPOCH_FIELDS = ("epoch", "step", "train_loss", "val_loss", "val_L_pair", "val_L_dir",
                "val_L_margin", "val_L_SDA", "log_alpha", "alpha", "beta")


def scalar_state(log_alpha, beta):
    return {
        "log_alpha": log_alpha.detach().item(),
        "alpha": log_alpha.detach().exp().clamp(max=100.0).item(),
        "beta": beta.detach().item(),
    }


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def plot_loss_curve(output, steps, epochs):
    if not steps or not epochs:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("Install the plots extra to save loss curves.", stacklevel=2)
        return
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot([row["step"] for row in steps], [row["loss"] for row in steps], label="Train")
    axis.plot([row["step"] for row in epochs], [row["val_loss"] for row in epochs],
              marker="o", label="Validation")
    axis.set(xlabel="Step", ylabel="Loss")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(Path(output) / "loss_curve.png", dpi=160)
    plt.close(figure)
