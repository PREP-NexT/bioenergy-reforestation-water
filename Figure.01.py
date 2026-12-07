"""Draw Fig. 1, 2015–2100 land-cover changes and global area trajectories."""

from pathlib import Path
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.ticker import MultipleLocator

sys.path.append("/home/climate/chaoz/code/utils")
from plot_utils import plot_settings


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_DIR = Path("/home/climate/chaoz/project/04BioRefWater/data/landcover")
OUTPUT = DATA_DIR.parent.parent / "figures/Fig.01_landcover_changes.svg"
YEARS = (2015, 2100)
VARIABLES = ("forest", "biocrop", "cropland", "grass", "shrub")
MAP_VARIABLES = ("biocrop", "forest", "other")
MAP_TITLES = ("Bioenergy crop", "Forest", "Cropland + Grass + Shrub")
MAP_LIMIT = 3.0       # Percentage points
CHANGE_THRESHOLD = 1e-6
AGGREGATION_FACTOR = 20  # 0.05° to 1°

SCENARIOS = {
    "226": {
        "stem": "SSP2_RCP26_Demeter_broad_landcover",
        "csv": "SSP2_RCP26_broad_landcover_area_timeseries.csv",
        "label": "SSP226Lu-BIOCROP",
        "linestyle": "--",
    },
    "126": {
        "stem": "SSP1_RCP26_Demeter_broad_landcover",
        "csv": "SSP1_RCP26_broad_landcover_area_timeseries.csv",
        "label": "SSP126Lu-REFOREST",
        "linestyle": "-",
    },
}

COLORS = {
    "forest": "#1B7837",
    "biocrop": "#762A83",
    "cropland": "#D98C00",
    "grass": "#66A61E",
    "shrub": "#8C6D5A",
}
LABELS = {key: key.capitalize() for key in VARIABLES}
LABELS["biocrop"] = "Bioenergy crop"


# -----------------------------------------------------------------------------
# Data preparation
# -----------------------------------------------------------------------------
def validate_dataset(ds, path):
    """Check variables and the expected 0.05° global grid."""
    if "time" in ds.dims:
        if ds.sizes["time"] != 1:
            raise ValueError(f"{path} must contain one time step.")
        ds = ds.squeeze("time", drop=True)

    missing = set(VARIABLES) - set(ds.data_vars)
    if missing:
        raise ValueError(f"Missing variables in {path}: {sorted(missing)}")
    if (ds.sizes.get("lat"), ds.sizes.get("lon")) != (3600, 7200):
        raise ValueError(f"Unexpected grid dimensions in {path}.")
    return ds[list(VARIABLES)]


def load_changes(cfg):
    """Load one scenario and return 1° changes in percentage points."""
    paths = [DATA_DIR / f"{cfg['stem']}_{year}.nc" for year in YEARS]
    with xr.open_dataset(paths[0]) as raw0, xr.open_dataset(paths[1]) as raw1:
        initial = validate_dataset(raw0, paths[0]).fillna(0)
        final = validate_dataset(raw1, paths[1]).fillna(0)
        initial, final = xr.align(initial, final, join="exact")

        change = final - initial
        change["other"] = change.cropland + change.grass + change.shrub
        change = change[list(MAP_VARIABLES)].coarsen(
            lat=AGGREGATION_FACTOR,
            lon=AGGREGATION_FACTOR,
            boundary="exact",
            coord_func="mean",
        ).mean()

        if (change.sizes["lat"], change.sizes["lon"]) != (180, 360):
            raise ValueError("Aggregation did not produce a 180 × 360 grid.")
        return (change * 100).where(abs(change) > CHANGE_THRESHOLD).load()


def load_timeseries(cfg):
    """Read global land-cover areas and convert km² to million km²."""
    path = DATA_DIR / cfg["csv"]
    df = pd.read_csv(path).loc[:, lambda x: ~x.columns.str.match("Unnamed")]
    df.columns = df.columns.str.strip().str.lower()
    missing = {"year", *VARIABLES} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")

    df = df.set_index("year").sort_index().loc[YEARS[0]:YEARS[1], VARIABLES]
    return df.apply(pd.to_numeric, errors="coerce") / 1e6


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def plot_map(ax, data, title, label):
    """Draw one global land-cover change map."""
    ax.add_feature(cfeature.LAND, facecolor="#EEEEEE", zorder=0)
    mesh = ax.pcolormesh(
        data.lon, data.lat, data,
        transform=ccrs.PlateCarree(), cmap="BrBG",
        vmin=-MAP_LIMIT, vmax=MAP_LIMIT,
        shading="auto", rasterized=True, zorder=1,
    )
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    ax.coastlines("110m", linewidth=0.35, color="black", zorder=2)
    ax.set_title(title, fontsize=12, pad=4)
    ax.text(
        0, 1.01, label, transform=ax.transAxes,
        fontsize=14, fontweight="bold",ha="left", va="bottom",
    )
    return mesh


def line_handle(variable):
    """Return one land-cover legend handle."""
    return mlines.Line2D(
        [], [], color=COLORS[variable], lw=2,
        label=LABELS[variable],
    )


def plot_timeseries(ax, series):
    """Plot global land-cover area trajectories for both scenarios."""
    for scenario, cfg in SCENARIOS.items():
        for variable in VARIABLES:
            emphasis = variable in {"forest", "biocrop"}
            ax.plot(
                series[scenario].index, series[scenario][variable],
                color=COLORS[variable], ls=cfg["linestyle"],
                lw=2 if emphasis else 1, alpha=1 if emphasis else 0.5,
            )

    ax.set(
        xlim=YEARS, xlabel="Year",
        ylabel=r"Area [Million km$^2$]",
    )
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_minor_locator(MultipleLocator(5))
    ax.tick_params(labelsize=9.5)
    ax.text(
        0, 1.01, "G", transform=ax.transAxes,
        fontsize=14, fontweight="bold", ha='left', va="bottom",
    )

    category_legend = ax.legend(
        handles=[line_handle(v) for v in VARIABLES],
        title="Land-cover type", bbox_to_anchor=(1.3, 0.89),
        loc="upper right", frameon=False,title_fontsize=12
    )
    ax.add_artist(category_legend)
    ax.legend(
        handles=[
            mlines.Line2D([], [], color="black", ls=cfg["linestyle"],
                          lw=2, label=cfg["label"].split("-")[0])
            for cfg in SCENARIOS.values()
        ],
        title="Scenario", bbox_to_anchor=(1.5, 0.89),
        loc="upper right", frameon=False,title_fontsize=12
    )


def make_figure(changes, series):
    """Create six maps and one global time-series panel."""
    plot_settings()
    fig = plt.figure(figsize=(11, 7), facecolor="white")
    grid = fig.add_gridspec(
        3, 3, height_ratios=[1, 1, 1.25],
        left=0.045, right=0.985, bottom=0.075, top=0.935,
        wspace=0.035, hspace=0.18,
    )
    axes = np.array([
        [fig.add_subplot(grid[row, col], projection=ccrs.PlateCarree())
         for col in range(3)]
        for row in range(2)
    ])

    meshes = []
    labels = iter("ABCDEF")
    for row, scenario in enumerate(SCENARIOS):
        axes[row, 0].text(
            -0.07, 0.5, SCENARIOS[scenario]["label"],
            transform=axes[row, 0].transAxes, rotation=90,
            ha="center", va="center", fontsize=12, fontweight="bold",
        )
        row_meshes = [
            plot_map(axes[row, col], changes[scenario][variable],
                     MAP_TITLES[col], next(labels))
            for col, variable in enumerate(MAP_VARIABLES)
        ]
        if row == 0:
            meshes = row_meshes

    for col, mesh in enumerate(meshes):
        box = axes[1, col].get_position()
        cax = fig.add_axes([
            box.x0 + 0.12 * box.width, box.y0 - 0.027,
            0.76 * box.width, 0.012,
        ])
        cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal",
                            extend="both")
        cbar.ax.tick_params(labelsize=12, length=2.5, pad=1.5)
        cbar.set_label("Area fraction change [%]", fontsize=12, labelpad=2)

    ax = fig.add_subplot(grid[2, :])
    plot_timeseries(ax, series)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0 - 0.06, box.width * 2 / 3, box.height])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved to: {OUTPUT}")


def main():
    """Load inputs and generate the figure."""
    changes = {key: load_changes(cfg) for key, cfg in SCENARIOS.items()}
    series = {key: load_timeseries(cfg) for key, cfg in SCENARIOS.items()}
    make_figure(changes, series)


if __name__ == "__main__":
    main()
