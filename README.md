# 🏔️ Polar Plunge Index (PPI)
## Hierarchical Bayesian Marketing Mix Modeling (MMM) for Warm-Weather Travel

The **Polar Plunge Index (PPI)** is a Bayesian Marketing Mix Model designed to investigate whether winter weather shocks (Northeast freeze events) accelerate or amplify travel demand to warm-weather destinations, and how they interact with national advertising and search interest.

By modeling multiple destinations (**Hawaii**, **Florida**, **Puerto Rico**, **Costa Rica**, and **Cancun**) simultaneously within a hierarchical structure, we share statistical strength across markets (*partial pooling*). This ensures that findings for data-sparse destinations are robustly regularized by global patterns.

---

### 📂 Directory Structure

```text
Polar Plunge/
├── pyproject.toml                 # uv package definition & dependencies
├── uv.lock                        # Lockfile for reproducible builds
├── polar_plunge_mmm.ipynb         # Main analysis & model fitting notebook
├── models/
│   └── ppi_mmm_idata.nc           # Saved ArviZ NetCDF inference data
├── data/
│   ├── noaa_raw.parquet           # NOAA temperature cache
│   └── ppi_data.parquet           # Final aggregated dataset
└── src/
    ├── __init__.py
    ├── data_fetcher.py            # API client (NOAA, Google Trends, DBEDT)
    ├── data_generator.py          # Legacy synthetic data generator
    └── plots.py                   # Custom visualization & diagnostics library
```

---

### 🏛️ Model Architecture

The model is built on top of [PyMC-Marketing's Multidimensional MMM](https://www.pymc-marketing.io/) framework.

#### 1. Components
* **Adstock Carryover**: Bounded `GeometricAdstock(l_max=8)` to capture up to an 8-week lag between travel searches and actual arrivals.
* **Saturation Curve**: `LogisticSaturation()` to model diminishing marginal returns on national search interest / promotional activity.
* **Seasonality**: Bounded Fourier series (`yearly_seasonality=2`) capturing baseline winter peaks and secondary summer peaks.
* **Hierarchical Pooling**: Grouping on `destination` allows us to partially pool parameters.

#### 2. Prior Specification

The hierarchical structure for channel effects and weather shocks is defined as follows:

$$
\mu_{\text{channel}} \sim \text{HalfNormal}(\sigma = 1)
$$
$$
\beta_{\text{dest}} \sim \text{Normal}(\mu_{\text{channel}},\, \sigma_{\text{channel}})
$$

$$
\mu_{\gamma} \sim \text{Normal}(0,\, 1)
$$
$$
\gamma_{\text{dest}} \sim \text{Normal}(\mu_{\gamma},\, \sigma_{\gamma})$$

Where:
* $\beta_{\text{dest}}$ is the media/search channel coefficient for each destination.
* $\gamma_{\text{dest}}$ is the weather-shock sensitivity coefficient (representing how much arrivals respond to the **Northeast Freeze Index**).

---

### 🚀 Getting Started

#### 1. Setup Environment
This project uses [uv](https://github.com/astral-sh/uv) for fast, reproducible dependency management.
```bash
# Sync dependencies and create virtual environment (.venv)
uv sync
```

#### 2. NOAA API Token Configuration
To fetch live temperature data, acquire an API token from [NOAA CDO](https://www.ncdc.noaa.gov/cdo-web/token) and place it in a `.env` file at the root:
```env
NOAA_TOKEN=your_token_here
```

#### 3. Run the Notebook
Open the main notebook to run the data collection, EDA, and model fitting workflow:
```bash
uv run jupyter notebook polar_plunge_mmm.ipynb
```

---

### 📦 Codebase Modules

#### 📊 [polar_plunge_mmm.ipynb](file:///Users/sam/Locals%20Only/Polar%20Plunge/polar_plunge_mmm.ipynb)
Walks through the complete analytical workflow:
1. **Setup & Imports**: Anchors working directory and checks software versions.
2. **Data Collection**: Retrieves temperatures from NOAA and searches from Google Trends.
3. **Exploratory Data Analysis**: Visualizes historical patterns.
4. **Data Preparation**: Normalizes target variables and creates categorical IDs.
5. **Model Specification & Fitting**: Initialises `pymc_marketing.mmm.multidimensional.MMM` and runs NUTS sampling.
6. **Posterior Analysis**: Visualizes adstock decay, saturation curves, pooling shrinkage, and channel ROI.

#### 🔌 [src/data_fetcher.py](file:///Users/sam/Locals%20Only/Polar%20Plunge/src/data_fetcher.py)
A robust data collection module featuring:
* `fetch_noaa_temperatures(...)`: Downloads daily temperatures from GHCND stations (NYC, Boston, Philadelphia, Chicago) and computes the **Northeast Freeze Index** (degrees below 25°F).
* `fetch_google_trends(...)`: Queries Google Trends for keyword proxies.
* `fetch_hawaii_arrivals(...)`: Downloads official visitor counts from the Hawaii DBEDT portal.
* `build_full_dataframe(...)`: Unifies NOAA, Trends, and DBEDT data into a long-format dataset.

#### 📈 [src/plots.py](file:///Users/sam/Locals%20Only/Polar%20Plunge/src/plots.py)
Visual library tailored for marketing and weather analysis:
* `plot_raw_data_hierarchical(...)`: Multi-panel EDA displaying the freeze index and arrivals time series.
* `plot_freeze_vs_arrivals(...)`: Scatter showing weather shock relationship.
* `plot_pooling_shrinkage(...)`: Forest plot comparing independent models vs. hierarchical partial pooling.
* `plot_adstock_velocity(...)`: Visualizes the decay rate of different search mediums.
* `plot_saturation_frontier(...)`: Plots the marginal returns curves for promotional channels.
* `plot_roi_summary(...)`: Displays posterior channel ROI bounds.

#### 🧪 [src/data_generator.py](file:///Users/sam/Locals%20Only/Polar%20Plunge/src/data_generator.py)
Provides legacy utility methods to generate synthetic data for model verification and testing.
