"""
src/finetuning/loss_plot.py
===========================
Parse an mlx-lm LoRA training log and plot train + validation loss over iters.

Why this exists:
    mlx-lm streams two kinds of loss lines while training:
      - "Iter 10: Train loss 1.958, Learning Rate ..., It/sec ..."   (every steps_per_report)
      - "Iter 100: Val loss 2.111, Val took 1.234s"                   (every steps_per_eval)
    Both carry an explicit iteration number, so we parse them directly from the
    log (ground truth, no cadence guessing) into aligned (iter, loss) series and
    render a single figure. This works on a partial log mid-training and on the
    final training_log.txt the trainer persists into the adapter directory.
"""

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Explicit iteration numbers for both series — parse them rather than assume cadence.
_TRAIN_RE = re.compile(r"Iter\s+(\d+):\s*Train loss\s+([\d.]+)")
_VAL_RE = re.compile(r"Iter\s+(\d+):\s*Val loss\s+([\d.]+)")

# Visentia palette.
_TEAL = "#1D9E75"
_NAVY = "#1B2E4B"
_AMBER = "#EF9F27"
_GRID = "#E5E7EB"


def parse_training_log(log_path: str) -> dict:
    """Return {train_iters, train_losses, val_iters, val_losses} parsed from a log file."""
    out = {"train_iters": [], "train_losses": [], "val_iters": [], "val_losses": []}
    if not os.path.exists(log_path):
        return out
    with open(log_path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            train = _TRAIN_RE.search(line)
            if train:
                out["train_iters"].append(int(train.group(1)))
                out["train_losses"].append(float(train.group(2)))
                continue
            val = _VAL_RE.search(line)
            if val:
                out["val_iters"].append(int(val.group(1)))
                out["val_losses"].append(float(val.group(2)))
    return out


def plot_training_curves(parsed: dict, out_path: str, title: str = "LoRA fine-tuning loss") -> bool:
    """Plot train + validation loss over iterations; return True if anything was drawn."""
    train_i, train_l = parsed.get("train_iters", []), parsed.get("train_losses", [])
    val_i, val_l = parsed.get("val_iters", []), parsed.get("val_losses", [])
    if not train_l and not val_l:
        print("[loss_plot] No loss data found; nothing to plot.")
        return False

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor="white")
    ax.set_facecolor("white")

    if train_l:
        ax.plot(train_i, train_l, color=_TEAL, lw=2, label="Train loss (every 10 iters)")
    if val_l:
        ax.plot(
            val_i,
            val_l,
            color=_NAVY,
            lw=2,
            marker="o",
            markersize=6,
            label="Validation loss (every 100 iters)",
        )
        # Annotate the best (lowest) validation loss.
        best = min(range(len(val_l)), key=lambda k: val_l[k])
        ax.annotate(
            f"best val {val_l[best]:.3f} @ iter {val_i[best]}",
            xy=(val_i[best], val_l[best]),
            xytext=(8, 12),
            textcoords="offset points",
            fontsize=9,
            color=_AMBER,
            fontweight="bold",
        )

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold", color=_NAVY)
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.legend(fontsize=10, framealpha=0.9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    n_t, n_v = len(train_l), len(val_l)
    last_t = f"{train_l[-1]:.3f}" if train_l else "-"
    last_v = f"{val_l[-1]:.3f}" if val_l else "-"
    print(
        f"[loss_plot] Wrote {out_path} ({n_t} train pts, {n_v} val pts; last train {last_t}, val {last_v})."
    )
    return True
