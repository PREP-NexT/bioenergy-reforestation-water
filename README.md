## Code for "Opposing water outcomes of bioenergy and reforestation-based mitigation pathways"


This folder contains the Python scripts for Figures 1–5 of the *Science Advances* paper "Opposing water outcomes of bioenergy and reforestation-based mitigation pathways". This study investigates how large-scale bioenergy crop expansion and reforestation affect future atmospheric water availability (precipitation minus evaporation, `P` − `E`). The figures compare the **SSP226Lu-BIOCROP** and **SSP126Lu-REFOREST** scenarios, illustrating changes in `P` − `E`, the spatial inequality and seasonal contrast of `P` − `E`, socioeconomic exposure to `P` − `E` reductions, and basin-scale carbon–water synergies and trade-offs.


## Figure scripts

| Script | What it produces
| --- | --- |
| `Figure.01.py` | Maps of land-cover change from 2015 to 2100 and annual global land-cover area trajectories. The maps aggregate 0.05° inputs to 1° and report changes in percentage points.
| `Figure.02.py` | Maps of mean changes in P, E, and P − E for 2070–2099, plus global and Köppen–Geiger climate-zone summaries. Hatching and bar markers indicate significance at `p < 0.05` from tests on annual paired differences.
| `Figure.03.py` | Country maps of relative changes in spatial inequality and seasonal contrast, income-group summaries, and scatterplots comparing the two changes.
| `Figure.04.py` | Population exposure to reductions in P − E by continent, income group, and country, plus country-level population-weighted P − E change. The reduction threshold comes from the cache.
| `Figure.05.py` | Basin maps of the total, land-modulated, and ocean-modulated carbon–water synergy index (CWSI), with scatterplots comparing each component with the total.

Each script writes **SVG and PDF** files to the project’s `figures/` directory.

## Setup and run

1. Use a Python 3.9+ environment compatible with the dependencies. Install NumPy, pandas, xarray, SciPy, Matplotlib, Cartopy, a NetCDF backend (e.g., netCDF4), and GeoPandas (needed to unpickle the geospatial caches).
2. Update `DATA_DIR` in each script to point to your local `data/` directory. **Figure 1 is the exception:** its `DATA_DIR` points directly to `data/landcover/`. Keep `results/` and `figures/` beside `data/`. Create `figures/` before running Figures 3–5 if it does not already exist.
3. Make the project’s `plot_utils.py` available; all five scripts import `plot_settings()` from it. Update `UTILS_DIR` in Figures 3–5 and the `sys.path.append(...)` entry in Figures 1–2. Cartopy may need to download Natural Earth map assets on first use.
4. With the inputs below in place, run the scripts from the code folder. The figures do not depend on one another.

~~~bash
python Figure.01.py
python Figure.02.py
python Figure.03.py
python Figure.04.py
python Figure.05.py
~~~

