"""Shared matplotlib settings and colour palette."""
import matplotlib.pyplot as plt

PALETTE = {
    "gold": "#C9A227",
    "vix": "#B0413E",
    "blue": "#2E4057",
    "grey": "#6B6B6B",
    "green": "#4C7F4A",
    "sand": "#E6D8A8",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "lines.linewidth": 1.2,
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })
