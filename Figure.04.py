"""Draw Fig. 04, the exposure analysis."""

import os
import pickle
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


DATA_DIR = Path("/home/climate/chaoz/project/04BioRefWater/data")
UTILS_DIR = "/home/climate/chaoz/code/utils/"
CACHE = Path("../results/Fig04_exposure_plot_data.pkl")
PROXY = "pop"
SCENARIOS = ("SSP226Lu-BIOCROP", "SSP126Lu-REFOREST")
CMAP_LEVELS = (
    -1, -0.64, -0.32, -0.16, -0.08, -0.04, -0.02, 0,
    0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1,
)
CONTINENTS = {
    "Asia": "#043c31",
    "Africa": "#0b584f",
    "North America": "#1b756e",
    "South America": "#3b968f",
    "Europe": "#6bbab0",
    "Oceania": "#9ad6cd",
}
INCOME_COLORS = {
    "High": "#713c49",
    "Upper middle": "#cc4c4c",
    "Lower middle": "#ee8d8d",
    "Low": "#f4baba",
}


def plot_country_map(ax, frame, column, cmap, norm):
    """Map the selected exposure metric by country."""
    frame.plot(
        ax=ax, column=column, legend=False, cmap=cmap, norm=norm,
        edgecolor="gray", linewidth=0.5,
        missing_kwds={
            "color": "lightgrey", "edgecolor": "black",
            "label": "Missing values",
        },
    )


def plot_bars(ax, frame, colors, labels, title, show_ylabel):
    """Compare exposed population shares by group and scenario."""
    x = np.arange(0, 2 * len(frame), 2)
    for code, offset, hatch, label in zip(
        ("226", "126"), (-0.4, 0.4), (None, "/"), SCENARIOS
    ):
        ax.bar(
            x + offset, frame[f"{PROXY}_frac_{code}"],
            width=0.8, alpha=0.9, color=colors, edgecolor="white",
            hatch=hatch, label=label,
        )
        print(f"{label} {title}: {frame[f'{PROXY}_frac_{code}'].values}")

    ax.set_xticks(x, labels, rotation=0)
    ax.set_ylabel("[%]" if show_ylabel else "")
    if not show_ylabel:
        ax.set_yticklabels([])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 110)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.text(
        1, 1.01, title, ha="right", va="bottom",
        transform=ax.transAxes, fontsize=12,
    )


def plot_inset(ax, frame, colors):
    """Show how each group contributes to global exposure by scenario."""
    columns = [f"{PROXY}_frac_world_{code}" for code in ("226", "126")]
    left = np.zeros(2)
    for group, color in colors.items():
        values = frame.loc[frame["group"] == group, columns].values.flatten()
        ax.barh(
            [2, 1], values, height=0.7, left=left, hatch=["", "/"],
            color=color, edgecolor="white",
        )
        left += values

    for y, total in zip((2, 1), left):
        print("total: ", total)
        ax.text(
            total + 0.5, y, f"{total:.0f}%", va="center",
            ha="left", fontsize=11, color="k",
        )
    ax.set_yticks([1, 2])
    ax.tick_params(axis="y", length=0)
    ax.set_yticklabels(SCENARIOS[::-1])
    ax.set_xlabel("")
    ax.set_xlim(0, 55)
    ax.set_xticks([25, 50], ["25%", "50%"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def add_colorbar(fig, ax, cmap, norm, label):
    """Add a vertical colorbar to the right of the map."""
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
        orientation="vertical", format=mticker.FormatStrFormatter("%g"),
    )
    cb.set_label(label)


def main():
    """Load cached exposure results and save Fig. 04 as SVG and PDF."""
    sys.path.append(UTILS_DIR)
    from plot_utils import plot_settings

    os.chdir(DATA_DIR)
    # Only load the trusted cache from compute_fig04_exposure.py.
    with CACHE.open("rb") as stream:
        threshold, groups, continents, income, exposure, means = (
            pickle.load(stream)
        )

    groups.plot(
        column="INCOME_GRP", edgecolor="gray", linewidth=0.5,
        legend=False,
        missing_kwds={"color": "lightgrey", "label": "Missing data"},
    )

    exposure_cmap = plt.cm.Reds
    exposure_norm = mcolors.Normalize(vmin=0, vmax=100)
    colors = np.vstack([
        plt.cm.BrBG(np.linspace(0, 0.4, 128)),
        plt.cm.BrBG(np.linspace(0.6, 1.0, 128)),
    ])
    mean_cmap = mcolors.ListedColormap(colors)
    mean_norm = mcolors.BoundaryNorm(CMAP_LEVELS, mean_cmap.N)

    plot_settings()
    fig = plt.figure(figsize=(9, 7.5))
    grid = gridspec.GridSpec(3, 2, figure=fig)
    plt.subplots_adjust(
        left=0.05, right=0.99, top=0.96, bottom=0.1,
        wspace=0.1, hspace=0.18,
    )
    bars = [fig.add_subplot(grid[0, col]) for col in range(2)]
    maps = [
        fig.add_subplot(grid[row, col], projection=ccrs.PlateCarree())
        for row in (1, 2) for col in range(2)
    ]

    map_rows = (
        (exposure, "frac", exposure_cmap, exposure_norm, "[%]"),
        (means, "wgtd", mean_cmap, mean_norm, "[mm/day]"),
    )
    for row, (frame, metric, cmap, norm, _) in enumerate(map_rows):
        for col, code in enumerate(("226", "126")):
            plot_country_map(
                maps[2 * row + col], frame,
                f"{PROXY}_{metric}_{code}", cmap, norm,
            )

    reduction = f"≥{threshold * 100:.0f}% $P$ $-$ $E$ reduction"
    bar_inputs = (
        (continents, CONTINENTS, "continent",
         ["Asia", "Africa", "North\nAmerica", "South\nAmerica",
          "Europe", "Oceania"]),
        (income, INCOME_COLORS, "income group",
         ["High", "Upper\n middle", "Lower\n middle", "Low"]),
    )
    for i, (frame, colors, region, labels) in enumerate(bar_inputs):
        table = frame.loc[list(colors)].reset_index()
        title = f"Population facing {reduction} by {region}"
        plot_bars(bars[i], table, list(colors.values()), labels, title, i == 1)

    for i, (frame, colors, _, _) in enumerate(bar_inputs):
        table = frame.loc[list(colors)].reset_index()
        plot_inset(bars[i].inset_axes([0.4, 0.74, 0.4, 0.25]), table, colors)
        pos, map_pos = bars[i].get_position(), maps[i].get_position()
        bars[i].set_position(
            [map_pos.x0, pos.y0 + 0.07, map_pos.width, pos.height]
        )

    for row, (_, _, cmap, norm, label) in enumerate(map_rows):
        add_colorbar(fig, maps[2 * row + 1], cmap, norm, label)

    for letter, ax in zip("ABCDEF", bars + maps):
        ax.text(
            -0.01, 1.01, letter, transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="bottom", ha="right",
        )
    titles = (
        f"Population facing {reduction} by country",
        "Population-weighted $P$ $-$ $E$ by country",
    )
    for ax, title in zip(maps, (titles[0], titles[0], titles[1], titles[1])):
        ax.text(
            1, 1.01, title, ha="right", va="bottom",
            transform=ax.transAxes, fontsize=12,
        )
    for ax, scenario in zip(maps, SCENARIOS * 2):
        ax.text(
            0.5, 0.02, scenario, ha="center", va="bottom",
            transform=ax.transAxes, fontsize=12,
        )
    OUTPUT = Path(f"../figures/Fig.04.Exposure_{PROXY}_{threshold}.svg")
    fig.savefig(OUTPUT, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
