"""Shared figure style for the experiment notebooks.

Minimal (Tufte-like) axes: no top or right spines, no gridlines, and direct labels instead of legend boxes
where possible. Colours come from the colourblind-safe Okabe-Ito palette, and each series also has its own
line style and marker, so no information is carried by colour alone.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

# Okabe-Ito colours.
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"
BLACK = "#000000"
INK = "0.2"        # Text and axes.
GREY = "0.55"      # Reference lines and shading.

# Series styles, used in this order.
SERIES = [dict(color=BLUE, linestyle="-", marker="o"),
          dict(color=VERMILION, linestyle="--", marker="s"),
          dict(color=GREEN, linestyle="-.", marker="^"),
          dict(color=PURPLE, linestyle=":", marker="D")]


def apply_style():
    """Set the shared Matplotlib defaults."""
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 1.5,
        "lines.markersize": 3.5,
        "figure.constrained_layout.use": True,
        "figure.titlesize": 12,
        "savefig.bbox": "tight",
    })


def plot_series(ax, x, y, index=0, **kwargs):
    """Plot one series in the style at position `index` of SERIES; keyword arguments override it."""
    style = dict(SERIES[index % len(SERIES)])
    style.update(kwargs)
    return ax.plot(x, y, **style)


def reference_line(ax, y, label, data=None):
    """Grey dashed horizontal reference line, labelled at its right end on the side away from `data`."""
    ax.axhline(y, color=GREY, linestyle="--", linewidth=1)
    values = np.asarray(data, dtype=float) if data is not None else np.array([])
    below = values.size > 0 and np.isfinite(values).any() and y <= np.nanmin(values)

    # Leave room for the label between the line and the axis edge on the label's side.
    low, high = ax.get_ylim()
    if below:
        low = min(low, y - 0.12 * (high - y))
    else:
        high = max(high, y + 0.12 * (y - low))
    ax.set_ylim(low, high)

    ax.annotate(label, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(-2, -3 if below else 3),
                textcoords="offset points", ha="right", va="top" if below else "bottom", color=INK, fontsize=9)


def _full_number(value, _position=None):
    """Tick label written out in full: thousands separators for large values, no separate multiplier."""
    if value == 0:
        return "0"
    return f"{value:,.0f}" if abs(value) >= 1e4 else f"{value:g}"


def em_axis(ax, label=True):
    """EM-iteration axis: integer ticks (steps of 1, 2, 5 or 10), labelled 'EM iteration' unless `label` is False.

    The y-axis tick labels are written out in full, so large values (such as log-likelihoods) never get a
    separate '1e7'-style multiplier that would collide with the panel title.
    """
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(_full_number))
    if label:
        ax.set_xlabel("EM iteration")
