"""Draw Fig. 05, the basin-level CWSI results."""

import os
import pickle
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, StrMethodFormatter
from scipy.stats import linregress

DATA_DIR = Path("/home/climate/chaoz/project/04BioRefWater/data")
UTILS_DIR = "/home/climate/chaoz/code/utils/"
CACHE = Path("processed/Fig05_cwsi_plot_data.pkl")
OUTPUT = Path("../figures/Fig.05.CWSI_basin_Map_IQR_scaled.svg")
LEVELS = [-1, -0.8, -0.6, -0.4, -0.2, -0.1, 0, 0.1, 0.2, 0.4, 0.6, 0.8, 1]
SCENARIOS = {"226": "SSP226Lu-BIOCROP", "126": "SSP126Lu-REFOREST"}
MAP_ROWS = (
    ("CWSI", "Total", 0.92),
    ("CWSIl", "Land-modulated", 0.74),
    ("CWSIo", "Ocean-modulated", 0.72),
)


def rounded_percentages(counts, decimals=0):
    """Round category percentages to a displayed total of exactly 100%."""
    counts = np.asarray(counts, dtype=np.int64)
    total = counts.sum()
    if total == 0:
        return ()

    factor = 10**decimals
    units, remainders = np.divmod(counts * (100 * factor), total)
    remaining = 100 * factor - units.sum()
    order = np.argsort(-remainders, kind="stable")
    units[order[:remaining]] += 1
    return units / factor


def plot_region_map(ax, basins, column, cmap, norm):
    """Map basin-level CWSI and show its distribution in an inset."""
    basins.plot(
        column=column, ax=ax, cmap=cmap, norm=norm, edgecolor="gray",
        linewidth=0.3, legend=False, rasterized=True,
        missing_kwds={"color": "lightgrey", "label": "Missing data"},
    )
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())

    inset = ax.inset_axes([0.01, 0.04, 0.25, 0.40])
    inset.patch.set_alpha(0)
    values = basins[column].dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]

    if values.size:
        counts = np.histogram(values, bins=LEVELS)[0]
        inset.bar(
            np.arange(counts.size), 100 * counts / values.size,
            width=0.8, color=[cmap(norm(v)) for v in LEVELS[:-1]],
            edgecolor="none",
        )

    percentages = rounded_percentages([
        np.count_nonzero(values < 0), np.count_nonzero(values > 0),
    ])
    for x, pct, color in zip(
        (0.33, 0.67), percentages, ("#66051f", "#08305e"),
    ):
        inset.text(
            x, 0.55, f"{pct:.0f}%", ha="center", color=color,
            fontsize=12, transform=inset.transAxes,
        )

    x_max = inset.get_xlim()[1]
    inset.set(xticks=[], yticks=[], ylim=(0, 50))
    if values.size:
        inset.axvline(
            0.5 * x_max - 0.5, 0, 0.7, color="k", lw=0.9, ls="--",
        )
    for side in ("top", "bottom", "left", "right"):
        inset.spines[side].set_visible(side == "bottom")


def plot_quadrants(ax, frame, scenario, source):
    """Compare source-specific and total CWSI and label quadrant shares."""
    suffix = "l" if source == "land" else "o"
    x_col, y_col = f"CWSI{suffix}_{scenario}", f"CWSI_{scenario}"
    x, y = frame[[x_col, y_col]].to_numpy(dtype=float, na_value=np.nan).T
    valid = np.isfinite(x) & np.isfinite(y)
    groups = (
        valid & (x > 0) & (y > 0), valid & (x < 0) & (y > 0),
        valid & (x < 0) & (y < 0), valid & (x > 0) & (y < 0),
    )

    colors = ("tab:blue", "#bedbe9", "tab:red", "#facdb7")
    for i, (group, color) in enumerate(zip(groups, colors), start=1):
        ax.scatter(
            x[group], y[group], label=f"G{i}", color=color,
            alpha=0.7, edgecolor="k", s=40,
        )

    values = np.concatenate((x, y))
    values = values[np.isfinite(values)]
    limit = np.percentile(np.abs(values), 98) if values.size else 1.0
    limit = max(1.10 * limit, 0.05)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit))

    percentages = rounded_percentages([g.sum() for g in groups], decimals=1)
    corners = ((0.95, 0.95), (0.05, 0.95), (0.05, 0.05), (0.95, 0.05))
    for (xx, yy), pct in zip(corners, percentages):
        ax.text(
            xx, yy, f"{pct:.1f}%", transform=ax.transAxes, fontsize=12,
            ha="right" if xx > 0.5 else "left",
            va="top" if yy > 0.5 else "bottom",
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"),
        )

    complete = frame.notna().all(axis=1).to_numpy() & valid
    if complete.sum() >= 2 and np.ptp(x[complete]) > 0:
        fit = linregress(x[complete], y[complete])
        label = f"R$^2$ = {fit.rvalue**2:.2f}"
        label += f", p = {fit.pvalue:.3f}" if fit.pvalue >= 0.001 else "***"
        ax.text(
            0.05, 0.85, label, transform=ax.transAxes, va="top",
            ha="left", fontsize=12,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )

    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(clean_format))
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.set_xlabel(rf"$\mathrm{{CWSI}}_{{\mathrm{{{source}}}}}$")
    if source == "land":
        ax.set_ylabel(r"$\mathrm{CWSI}_{\mathrm{total}}$")
    else:
        ax.set_yticklabels([])


def add_colorbar(ax, cmap, norm):
    """Draw the CWSI colorbar and annotate trade-offs and synergies."""
    cb = mpl.colorbar.ColorbarBase(
        ax=ax, cmap=cmap, norm=norm, orientation="horizontal",
        ticks=LEVELS, extend="neither",
    )
    cb.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    cb.update_ticks()
    cb.set_label("Dimensionless carbon-water synergy index (CWSI)")

    x_min, x_max = ax.get_xlim()
    y_max = ax.get_ylim()[1]
    span = x_max - x_min
    for end, start, x, label, color in (
        (x_min + 0.05 * span, x_min + 0.48 * span, x_min + 0.35 * span,
         "Carbon-water trade-off", "#a31c2c"),
        (x_max - 0.05 * span, x_max - 0.48 * span, x_max - 0.35 * span,
         "Carbon-water synergy", "#205c9b"),
    ):
        ax.annotate(
            "", xy=(end, y_max + 0.7), xytext=(start, y_max + 0.7),
            arrowprops=dict(facecolor=color, edgecolor=color, width=2,
                            headwidth=8),
            annotation_clip=False,
        )
        ax.text(
            x, y_max + 0.5 + 0.6, label, color=color,
            ha="center", va="bottom", fontsize=12,
        )


def clean_format(x, _):
    """Format ticks to at most two decimal places without trailing zeros."""
    return f"{x:.2f}".rstrip("0").rstrip(".") if x != 0 else "0"

def main():
    """Load cached CWSI results and save Fig. 05 as SVG and PDF."""
    sys.path.append(UTILS_DIR)
    from plot_utils import plot_settings

    os.chdir(DATA_DIR)
    # Only load the trusted cache from compute_fig05_cwsi.py.
    with CACHE.open("rb") as stream:
        mean_df, basins = pickle.load(stream)

    colors = np.vstack([
        plt.cm.RdBu(np.linspace(0, 0.4, 7)),
        plt.cm.RdBu(np.linspace(0.6, 1.0, 7)),
    ])
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(LEVELS, cmap.N)

    plot_settings()
    fig = plt.figure(figsize=(10, 11))
    grid = gridspec.GridSpec(4, 4, figure=fig)
    plt.subplots_adjust(
        left=0.05, right=0.99, top=0.98, bottom=0.12, wspace=0.1,
        hspace=0.05,
    )
    maps = [
        fig.add_subplot(grid[row, cols], projection=ccrs.PlateCarree())
        for row in range(3) for cols in (slice(0, 2), slice(2, 4))
    ]
    scatters = [fig.add_subplot(grid[3, col]) for col in range(4)]
    for row, (prefix, _, _) in enumerate(MAP_ROWS):
        for col, scenario in enumerate(SCENARIOS):
            ax = maps[2 * row + col]
            plot_region_map(ax, basins, f"{prefix}_{scenario}", cmap, norm)
    for col, scenario in enumerate(SCENARIOS):
        for i, source in enumerate(("land", "ocean")):
            plot_quadrants(scatters[2 * col + i], mean_df, scenario, source)
    for ax, title in zip(maps[:2], SCENARIOS.values()):
        ax.set_title(title, pad=15)

    pos = maps[4].get_position()
    cax = fig.add_axes([pos.x0 + pos.width / 2, pos.y0 - 0.06,
                        pos.width, 0.015])
    add_colorbar(cax, cmap, norm)

    for row, (_, title, x) in enumerate(MAP_ROWS):
        for ax in maps[2 * row:2 * row + 2]:
            ax.text(
                x, 1.02, title, fontsize=12, ha="left", va="bottom",
                transform=ax.transAxes,
            )
    for ax in maps[::2]:
        pos = ax.get_position()
        ax.set_position([pos.x0 - 0.02, pos.y0, pos.width, pos.height])
    for ax, dx in zip(scatters, (0.01, 0.00, 0.03, 0.02)):
        pos = ax.get_position()
        ax.set_position([pos.x0 + dx, pos.y0 - 0.09,
                         pos.width - 0.02, pos.height - 0.02])
    for label, ax in zip("ABCDEFGHIJ", maps + scatters):
        ax.text(
            0, 1.01, label, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="bottom", ha="left",
        )
    
    fig.savefig(OUTPUT, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
