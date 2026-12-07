"""Draw Fig. 03, the inequality and seasonal-contrast results."""

import pickle
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

DATA_DIR = Path("/home/climate/chaoz/project/04BioRefWater/data")
UTILS_DIR = "/home/climate/chaoz/code/utils/"
CACHE = Path("processed/Fig03/Fig03_plot_data.pkl")
OUTPUT = Path("../figures/Fig.03.Inequality.svg")
LEVELS = [-100, -60, -40, -20, -10, -5, -2, 0, 2, 5, 10, 20, 40, 60, 100]
SCENARIOS = {"226": "SSP226Lu-BIOCROP", "126": "SSP126Lu-REFOREST"}
MAP_ROWS = (
    ("gini_area", "Changes in spatial inequality"),
    ("amp_r", "Changes in seasonal contrast"),
)
BAR_COLORS = ("#1c5c9f", "#6bacd1")


def plot_country_map(ax, countries, column, cmap, norm):
    # Map country-level changes and show their distribution in an inset.
    countries.plot(
        column=column, ax=ax, cmap=cmap, norm=norm,
        edgecolor="gray", linewidth=0.5, legend=False,
        missing_kwds={"color": "lightgrey", "label": "Missing data"},
    )
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    inset = ax.inset_axes([0.01, 0.04, 0.25, 0.35])
    inset.patch.set_alpha(0)
    values = countries[column].dropna()
    counts = np.histogram(values, bins=LEVELS)[0]
    inset.bar(
        np.arange(counts.size), counts / len(values) * 100,
        width=0.8, color=[cmap(norm(v)) for v in LEVELS[:-1]],
        edgecolor="none",
    )
    neg = len(values[values < 0]) / len(values) * 100
    pos = len(values[values > 0]) / len(values) * 100
    for x, label, color, size in (
        (0.33, f"{neg:.0f}%", "#08305e", 12),
        (0.50, ":", "none", None),
        (0.67, f"{pos:.0f}%", "#66051f", 12),
    ):
        inset.text(
            x, 0.55, label, ha="center", color=color, fontsize=size,
            transform=inset.transAxes,
        )
    x_max = inset.get_xlim()[1]
    inset.set(xticks=[], yticks=[], ylim=(0, 50))
    inset.axvline(0.5 * x_max - 0.5, 0, 0.7, color="k", lw=0.9, ls="--")
    for side in ("top", "bottom", "left", "right"):
        inset.spines[side].set_visible(side == "bottom")


def add_colorbar(ax, cmap, norm):
    # Draw the shared colorbar and label the direction of change.
    cb = mpl.colorbar.ColorbarBase(
        ax=ax, cmap=cmap, norm=norm, orientation="horizontal",
        ticks=LEVELS, extend="neither",
    )
    cb.set_label("Relative changes in inequality (%)")
    left, right = ax.get_xlim()
    top = ax.get_ylim()[1]
    span = right - left
    for start, direction, label, color in (
        (left, 1, "Less unequal", "#205c9b"),
        (right, -1, "More unequal", "#a31c2c"),
    ):
        ax.annotate(
            "", xy=(start + direction * 0.05 * span, top + 0.7),
            xytext=(start + direction * 0.48 * span, top + 0.7),
            arrowprops=dict(facecolor=color, edgecolor=color, width=2,
                            headwidth=8),
            annotation_clip=False,
        )
        ax.text(
            start + direction * 0.35 * span, top + 0.5 + 0.6, label,
            color=color, ha="center", va="bottom", fontsize=12,
        )


def clean_format(x, _):
    # Format ticks to at most two decimal places without trailing zeros.
    return f"{x:.2f}".rstrip("0").rstrip(".") if x != 0 else "0"


def plot_quadrants(ax, frame, scenario, show_ylabel):
    # Plot paired changes on signed square-root scales and label quadrant shares.
    x = frame[f"gini_area_{scenario}"]
    y = frame[f"amp_r_{scenario}"]
    x, y = (np.sqrt(np.abs(v)) * np.sign(v) for v in (x, y))
    valid = np.isfinite(x) & np.isfinite(y)
    groups = (
        valid & (x > 0) & (y > 0), valid & (x < 0) & (y > 0),
        valid & (x < 0) & (y < 0), valid & (x > 0) & (y < 0),
    )
    colors = ("tab:red", "#facdb7", "tab:blue", "#bedbe9")
    for group, color in zip(groups, colors):
        ax.scatter(x[group], y[group], color=color, alpha=0.7,
                   edgecolor="k", s=40)

    ax.set(xlim=(-12, 12), ylim=(-12, 12))
    counts = np.array([group.sum() for group in groups], dtype=np.int64)
    if (total := counts.sum()) > 0:
        # Allocate tenths of a percent by largest remainder.
        units, remainder = np.divmod(1000 * counts, total)
        order = np.argsort(-remainder, kind="stable")
        units[order[:1000 - units.sum()]] += 1
        corners = ((11.1, 11.2), (-11.1, 11.2),
                   (-11.1, -11.2), (11.1, -11.2))
        for (xx, yy), unit in zip(corners, units):
            ax.text(
                xx, yy, f"{unit / 10:.1f}%", fontsize=12,
                ha="right" if xx > 0 else "left",
                va="top" if yy > 0 else "bottom",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
            )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(clean_format))
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.set_xlabel(r"$\Delta$Spatial inequality [%]")
    if show_ylabel:
        ax.set_ylabel(r"$\Delta$Seasonal contrast [%]")
    else:
        ax.set_yticklabels([])


def plot_income_bars(ax, frame, prefix, show_groups):
    # Compare country percentages by income group across the two scenarios.
    y = np.arange(len(frame))
    height = 0.38
    bars = []
    for (scenario, label), color, direction in zip(
        SCENARIOS.items(), BAR_COLORS, (1, -1),
    ):
        values = frame[f"{prefix}_{scenario}"]
        positions = y + direction * height / 2
        ax.barh(positions, values, height, label=label, color=color, zorder=3)
        bars.append((positions, values))

    ax.set(yticks=y, xlabel="% of countries", xlim=(0, 76))
    groups = ["Low", "Lower\nmiddle", "Upper\nmiddle", "High"]
    ax.set_yticklabels(groups if show_groups else [])
    ax.tick_params(axis="y", which="both", direction="in", top=True)
    for entries in zip(*(zip(pos, values) for pos, values in bars)):
        for pos, val in entries:
            ax.text(val + 1, pos, f"{val:.1f}", va="center")


def main():
    # Load cached results, assemble the panels, and save SVG and PDF outputs.
    sys.path.append(UTILS_DIR)
    from plot_utils import plot_settings

    # Only load the trusted cache from compute_fig03_inequality.py.
    with (DATA_DIR / CACHE).open("rb") as stream:
        gini_maps, contrast_maps, pairs, gini_income, contrast_income = (
            pickle.load(stream)
        )

    colors = np.vstack([
        plt.cm.RdBu_r(np.linspace(0, 0.4, 7)),
        plt.cm.RdBu_r(np.linspace(0.6, 1.0, 7)),
    ])
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(LEVELS, cmap.N)

    plot_settings()
    fig = plt.figure(figsize=(10, 8))
    grid = fig.add_gridspec(3, 4)
    fig.subplots_adjust(
        left=0.05, right=0.99, top=0.96, bottom=0.1,
        wspace=0.1, hspace=0.08,
    )
    maps = [
        fig.add_subplot(grid[row, cols], projection=ccrs.PlateCarree())
        for row in range(2) for cols in (slice(0, 2), slice(2, 4))
    ]
    bars = [fig.add_subplot(grid[2, col]) for col in (0, 1)]
    scatters = [fig.add_subplot(grid[2, col]) for col in (2, 3)]
    for row, (frame, (prefix, _)) in enumerate(
        zip((gini_maps, contrast_maps), MAP_ROWS)
    ):
        for col, scenario in enumerate(SCENARIOS):
            ax = maps[2 * row + col]
            plot_country_map(ax, frame, f"{prefix}_{scenario}", cmap, norm)
    for col, (scenario, title) in enumerate(SCENARIOS.items()):
        plot_quadrants(scatters[col], pairs, scenario, col == 0)
        maps[col].set_title(title, pad=25)
    plot_income_bars(bars[0], gini_income, "gini_area", True)
    plot_income_bars(bars[1], contrast_income, "amp_r", False)

    for ax, x, y, label, size in (
        (bars[0], 0.52, 1.05, "Spatial inequality", 12),
        (bars[1], 0.51, 1.05, "Seasonal contrast", 12),
        (bars[1], -0.09, 1.26,
         "Countries with increased inequality, by income group", 14),
        (scatters[1], -0.12, 1.26,
         "Covatiation of spatial inequality & seasonal contrast", 14),
        *((ax, 0.50, 1.05, title, 12)
          for ax, title in zip(scatters, SCENARIOS.values())),
    ):
        ax.text(x, y, label, transform=ax.transAxes,
                ha="center", va="center", fontsize=size)

    for i, ax in enumerate(maps):
        ax.text(1, 1.05, MAP_ROWS[i // 2][1], transform=ax.transAxes,
                ha="right", va="center", fontsize=12)
        if i % 2 == 0:
            pos = ax.get_position()
            ax.set_position([pos.x0 - 0.02, pos.y0, pos.width, pos.height])
    for ax, dx in zip(bars + scatters, (0, -0.01, 0.03, 0.02)):
        pos = ax.get_position()
        ax.set_position([pos.x0 + dx, pos.y0 - 0.19,
                         pos.width - 0.02, pos.height - 0.02])
    for y, title in zip((0.90, 0.81), SCENARIOS.values()):
        bars[0].text(0.01, y, title, transform=bars[0].transAxes,
                     va="center", color="white", fontsize=10)

    pos = maps[2].get_position()
    cax = fig.add_axes([pos.x0 + pos.width / 2, pos.y0 - 0.07,
                        pos.width, 0.015])
    add_colorbar(cax, cmap, norm)
    for letter, ax in zip("ABCDEFGH", maps + bars + scatters):
        ax.text(0, 1.01, letter, transform=ax.transAxes, fontsize=14,
                fontweight="bold", va="bottom", ha="left")
    fig.savefig(DATA_DIR / OUTPUT, bbox_inches="tight")
    fig.savefig(DATA_DIR / OUTPUT.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()