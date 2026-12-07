"""Draw Fig. 2, late-century changes in P, E, and P-E"""

from pathlib import Path
import sys

import cartopy.crs as ccrs
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t as student_t

sys.path.append("/home/climate/chaoz/code/utils")
from plot_utils import plot_settings


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_DIR = Path("/home/climate/chaoz/project/04BioRefWater/data")
OUTPUT = DATA_DIR.parent / "figures/Fig.02.Map_dPME.svg"
YEARS = (2070, 2099)
ALPHA = 0.05
REGIONS = ["Global", "Tropical", "Arid", "Temperate", "Boreal"]
ZONE_IDS = dict(zip(REGIONS[1:], range(1, 5)))

SCENARIOS = {
    "226": "SSP226Lu-BIOCROP",
    "126": "SSP126Lu-REFOREST",
}
VARIABLES = {
    "dPME": {"label": r"$\Delta(P-E)$", "color": "#4D4D4D"},
    "dP": {"label": r"$\Delta P$", "color": "#3B82A0"},
    "dE": {"label": r"$\Delta E$", "color": "#C97A40"},
}
LEVELS = [
    -1, -0.8, -0.6, -0.4, -0.2, -0.1, -0.02, 0,
    0.02, 0.1, 0.2, 0.4, 0.6, 0.8, 1,
]

# -----------------------------------------------------------------------------
# Data and statistics
# -----------------------------------------------------------------------------
def load_annual_differences():
    """Load monthly differences and aggregate them to 30 annual means."""
    annual = {}
    for scenario in SCENARIOS:
        annual[scenario] = {}
        for variable in VARIABLES:
            path = DATA_DIR / (
                f"processed/{variable}_ssp{scenario}_MON_Annual_"
                f"{YEARS[0]}_{YEARS[1]}_180x360.nc"
            )
            with xr.open_dataarray(path) as raw:
                data = raw.sel(time=slice(*map(str, YEARS)))
                data = data.resample(time="YS").mean().rename(time="year")
                if data.sizes["year"] != YEARS[1] - YEARS[0] + 1:
                    raise ValueError(f"Expected 30 annual values in {path}.")
                annual[scenario][variable] = data.load()
    return annual


def paired_grid_test(data):
    """Return p values and significance from annual paired differences."""
    n = data.count("year")
    mean = data.mean("year")
    std = data.std("year", ddof=1)
    t_stat = mean / (std / np.sqrt(n))
    p_value = xr.apply_ufunc(
        lambda t, df: 2 * student_t.sf(abs(t), df),
        t_stat, n - 1, dask="parallelized", output_dtypes=[float],
    )
    p_value = xr.where((std == 0) & (mean != 0), 0, p_value)
    p_value = xr.where((std == 0) & (mean == 0), 1, p_value).where(n >= 4)
    return p_value, (p_value < ALPHA).fillna(False)


def area_weighted_series(data, mask=None):
    """Calculate annual area-weighted differences north of 60°S."""
    data = data.where(data.lat >= -60, drop=True)
    weights = np.cos(np.deg2rad(data.lat)).broadcast_like(data)
    if mask is not None:
        mask = mask.sel(lat=data.lat, lon=data.lon)
        data, weights = data.where(mask), weights.where(mask)
    weights = weights.where(data.notnull())
    return (data * weights).sum(("lat", "lon")) / weights.sum(("lat", "lon"))


def regional_test(data, mask=None):
    """Test the mean of annual area-weighted regional differences."""
    values = area_weighted_series(data, mask).values
    values = values[np.isfinite(values)]
    n = values.size
    if n < 2:
        return dict(Mean=np.nan, CI_low=np.nan, CI_high=np.nan,
                    p_value=np.nan, Significant=False, n=n)

    mean, sd = values.mean(), values.std(ddof=1)
    se, df = sd / np.sqrt(n), n - 1
    t_stat = np.sign(mean) * np.inf if se == 0 and mean else mean / se if se else 0
    p_value = 2 * student_t.sf(abs(t_stat), df)
    margin = student_t.ppf(1 - ALPHA / 2, df) * se
    return dict(
        Mean=mean, CI_low=mean - margin, CI_high=mean + margin,
        SD=sd, SE=se, t_stat=t_stat, df=df, p_value=p_value,
        Significant=bool(p_value < ALPHA), n=n,
    )


def build_statistics(annual, zones):
    """Return grid significance and regional statistics."""
    grid, rows = {}, []
    for scenario, variables in annual.items():
        grid[scenario] = {}
        for variable, data in variables.items():
            p_value, significant = paired_grid_test(data)
            grid[scenario][variable] = {
                "p_value": p_value,
                "significant": significant,
            }
            for region in REGIONS:
                mask = None if region == "Global" else zones == ZONE_IDS[region]
                rows.append({
                    "Scenario": SCENARIOS[scenario],
                    "Variable": variable,
                    "Region": region,
                    **regional_test(data, mask),
                })
    return grid, pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def make_colormap():
    """Create a discrete BrBG colormap with a white interval around zero."""
    colors = np.vstack([
        plt.cm.BrBG(np.linspace(0, 0.4, 128)),
        plt.cm.BrBG(np.linspace(0.6, 1, 128)),
    ])
    cmap = mcolors.ListedColormap(colors)
    return cmap, mcolors.BoundaryNorm(LEVELS, cmap.N)


def add_distribution(ax, data, cmap, norm):
    """Add the grid-cell distribution inset and sign percentages."""
    values = data.values.ravel()
    values = values[np.isfinite(values)]
    if not values.size:
        return

    counts = np.histogram(values, bins=LEVELS)[0]
    ax.bar(
        np.arange(counts.size), counts / values.size * 100,
        color=[cmap(norm(level)) for level in LEVELS[:-1]],
        width=0.8, edgecolor="none",
    )
    for x, subset, color in [(0.33, values < 0, "#744415"),
                             (0.67, values > 0, "#0A564D")]:
        ax.text(x, 0.60, f"{subset.mean() * 100:.0f}%",
                transform=ax.transAxes, ha="center", color=color, fontsize=12)
    ax.axvline(counts.size / 2 - 0.5, ymax=0.8, color="k", lw=0.9, ls="--")
    ax.set(xticks=[], yticks=[], ylim=(0, 50))
    ax.spines[["top", "left", "right"]].set_visible(False)


def add_hatching(ax, significant):
    """Hatch only significant grid cells in geographic coordinates."""
    data = significant.sortby("lat")
    lon = ((data.lon + 180) % 360) - 180
    order = np.argsort(lon.values)
    hatch = np.where(data.values[:, order], 1.0, np.nan)
    ax.contourf(
        lon.values[order], data.lat, hatch,
        levels=[0.5, 1.5], colors="none", hatches=["////"],
        transform=ccrs.PlateCarree(), zorder=4,
    )


def plot_map(ax, data, significant, cmap, norm, title):
    """Plot one mean change map with significance and a distribution inset."""
    data.plot(
        ax=ax, add_colorbar=False, cmap=cmap, norm=norm,
        transform=ccrs.PlateCarree(), rasterized=True,
    )
    add_hatching(ax, significant)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    ax.coastlines(color="gray", linewidth=0.5)
    ax.text(1, 1.02, title, transform=ax.transAxes,
            fontsize=14, ha="right", va="bottom")
    add_distribution(ax.inset_axes([0.01, 0.04, 0.25, 0.35]), data, cmap, norm)


def plot_bars(ax, stats, scenario, show_ylabel):
    """Plot regional mean changes and mark significant paired tests."""
    frame = stats[stats.Scenario == scenario]
    x = np.arange(len(REGIONS))
    width = 0.25
    offsets = {"dPME": -width, "dP": 0, "dE": width}

    # Highlight the correct Tropical and Arid groups.
    for region in ("Tropical", "Temperate"):
        center = REGIONS.index(region)
        ax.axvspan(center - 0.5, center + 0.5, color="0.92", zorder=0)

    for variable, cfg in VARIABLES.items():
        values = frame[frame.Variable == variable].set_index("Region").loc[REGIONS]
        xpos = x + offsets[variable]
        means = values.Mean.to_numpy()
        ax.bar(xpos, means, width, color=cfg["color"],
               label=cfg["label"], zorder=2)
        for xi, mean, significant in zip(xpos, means, values.Significant):
            if significant:
                ax.text(xi, mean - (0.014 if mean >= 0 else 0.006), "*",
                        ha="center", va="bottom" if mean >= 0 else "top",
                        fontsize=12, zorder=4)

    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set(
        xticks=x, xticklabels=REGIONS, ylim=(-0.2, 0.08),
        ylabel="[mm/day]" if show_ylabel else None,
    )
    ax.set_title(scenario, pad=20)
    
    ax.set_yticks([-0.15, -0.1, -0.05, 0, 0.05])
    if not show_ylabel:
        ax.tick_params(labelleft=False)
        ax.legend(loc="lower right")
    ax.grid(axis="y", ls="--", alpha=0.5)
    ax.text(1, 1.02, "Water flux", transform=ax.transAxes,
            fontsize=14, ha="right", va="bottom")


def make_figure(annual, grid, stats):
    """Create two bar panels and six spatial panels."""
    plot_settings()
    cmap, norm = make_colormap()
    fig = plt.figure(figsize=(10, 11))
    gs = fig.add_gridspec(4, 2)
    fig.subplots_adjust(
        left=0.05, right=0.99, top=0.96, bottom=0.1,
        wspace=0.1, hspace=0.08,
    )

    axes = np.empty((4, 2), dtype=object)
    for col, scenario in enumerate(SCENARIOS):
        axes[0, col] = fig.add_subplot(gs[0, col])
        plot_bars(axes[0, col], stats, SCENARIOS[scenario], col == 0)
        for row, variable in enumerate(VARIABLES, start=1):
            axes[row, col] = fig.add_subplot(
                gs[row, col], projection=ccrs.PlateCarree()
            )
            plot_map(
                axes[row, col], annual[scenario][variable].mean("year"),
                grid[scenario][variable]["significant"],
                cmap, norm, VARIABLES[variable]["label"],
            )

    for col in range(2):
        map_box = axes[1, col].get_position()
        bar_box = axes[0, col].get_position()
        axes[0, col].set_position([
            map_box.x0, map_box.y1 + 0.07, map_box.width, map_box.height,
        ])

    for label, ax in zip("ABCDEFGH", axes.ravel()):
        ax.text(0, 1.01, label, transform=ax.transAxes,
                fontsize=14, fontweight="bold", ha="left", va="bottom")

    box = axes[3, 0].get_position()
    cax = fig.add_axes([box.x0 + 0.2, box.y0 - 0.03, 0.5, 0.015])
    colorbar = mpl.colorbar.ColorbarBase(
        cax, cmap=cmap, norm=norm, orientation="horizontal",
        ticks=LEVELS, format=mticker.FormatStrFormatter("%g"),
    )
    colorbar.set_label("Changes in water flux [mm/day]")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    """Run the analysis and generate the figure."""
    annual = load_annual_differences()
    with xr.open_dataarray(DATA_DIR / "koppen_geiger_4class_1d.nc") as raw:
        zones = raw.load()
    grid, stats = build_statistics(annual, zones)
    print(stats.to_string(index=False))
    make_figure(annual, grid, stats)


if __name__ == "__main__":
    main()
