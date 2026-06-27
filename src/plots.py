"""
plots.py
========
Visualization routines for the Polar Plunge Index (PPI) Hierarchical MMM.

Functions
---------
plot_raw_data_hierarchical  — multi-destination EDA panel
plot_freeze_vs_arrivals     — scatter: NE freeze index vs. arrivals per destination
plot_pooling_shrinkage      — forest plot showing partial-pooling shrinkage of γ
plot_adstock_velocity       — posterior adstock decay curves per destination
plot_saturation_frontier    — posterior saturation curves per destination
plot_roi_summary            — bar chart of posterior median channel ROI
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ── Aesthetic defaults ────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 15,
    "font.family": "sans-serif",
})

# Destination colour palette
DEST_COLORS = {
    "Hawaii":      "#1a9850",
    "Florida":     "#2166ac",
    "Puerto Rico": "#d73027",
    "Costa Rica":  "#f46d43",
    "Cancun":      "#762a83",
}
DEFAULT_COLOR = "#555555"


def _dest_color(destination: str) -> str:
    return DEST_COLORS.get(destination, DEFAULT_COLOR)


# ─────────────────────────────────────────────────────────────────────────────

def plot_raw_data_hierarchical(df: pd.DataFrame, freeze_threshold_f: float = 25.0) -> plt.Figure:
    """
    Multi-panel EDA overview.

    Row 0 : NE Freeze Index (shared across all destinations)
    Rows 1+: Arrivals time series for each destination (with freeze index overlay)

    Parameters
    ----------
    df : pd.DataFrame
        Long-format DataFrame with columns:
        [date, destination, arrivals, promo_search_spend,
         inspiration_search_spend, ne_freeze_index]
    freeze_threshold_f : float, optional
        Freeze threshold temperature in °F. Defaults to 25.0.
    """
    destinations = df["destination"].unique().tolist()
    n_dest = len(destinations)
    n_rows = n_dest + 2    # freeze row + promo/inspiration row + one per destination

    fig, axes = plt.subplots(n_rows, 1, figsize=(15, 3 * n_rows), sharex=True)

    # ── Row 0: NE Freeze Index ────────────────────────────────────────────
    freeze_df = df.drop_duplicates("date").sort_values("date")
    axes[0].fill_between(
        freeze_df["date"], freeze_df["ne_freeze_index"],
        color="#4393c3", alpha=0.7, label="NE Freeze Index"
    )
    axes[0].set_ylabel(f"°F below {freeze_threshold_f:.0f}°F")
    axes[0].set_title(f"Northeast Freeze Index (°F below {freeze_threshold_f:.0f}°F threshold)", fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=9)

    # ── Row 1: Channel proxies ─────────────────────────────────────────────
    axes[1].plot(
        freeze_df["date"], freeze_df["promo_search_spend"],
        color="#2ca02c", linewidth=1.8, label="Promo search index"
    )
    axes[1].plot(
        freeze_df["date"], freeze_df["inspiration_search_spend"],
        color="#d62728", linewidth=1.8, label="Inspiration search index"
    )
    axes[1].set_ylabel("Google Trends (0-100)")
    axes[1].set_title("Channel Spend Proxies (US-wide Google Trends)", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=9)

    # ── Rows 2+: Per-destination arrivals ─────────────────────────────────
    ax_twin_cache = {}
    for i, dest in enumerate(destinations):
        ax = axes[2 + i]
        dest_df = df[df["destination"] == dest].sort_values("date")
        color = _dest_color(dest)

        ax.plot(
            dest_df["date"], dest_df["arrivals"],
            color=color, linewidth=2.0, label=f"{dest} arrivals"
        )
        ax.set_ylabel("Arrivals index")
        ax.set_title(f"{dest} — Arrival Signal", fontweight="bold")

        # Overlay freeze index on a secondary y-axis
        ax2 = ax.twinx()
        ax2.fill_between(
            freeze_df["date"], freeze_df["ne_freeze_index"],
            color="#4393c3", alpha=0.18, label="Freeze index"
        )
        ax2.set_ylabel("Freeze index", color="#4393c3", fontsize=9)
        ax2.tick_params(axis="y", labelcolor="#4393c3")
        ax_twin_cache[dest] = ax2

        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    axes[-1].set_xlabel("Date")
    fig.suptitle(
        "Polar Plunge Index — Raw Data Overview\n"
        "Multi-Destination Hierarchical MMM",
        fontweight="bold", y=1.01
    )
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────

def plot_freeze_vs_arrivals(df: pd.DataFrame, freeze_threshold_f: float = 25.0) -> plt.Figure:
    """
    Scatter plot: NE Freeze Index (x) vs. Arrivals (y) per destination.
    Reveals whether cold NE weather correlates with warm-destination travel intent.
    """
    destinations = df["destination"].unique().tolist()
    ncols = min(3, len(destinations))
    nrows = int(np.ceil(len(destinations) / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for i, dest in enumerate(destinations):
        ax = axes_flat[i]
        dest_df = df[df["destination"] == dest]
        color = _dest_color(dest)

        ax.scatter(
            dest_df["ne_freeze_index"], dest_df["arrivals"],
            c=color, alpha=0.55, edgecolors="white", linewidths=0.3, s=40
        )
        # Simple OLS trend line
        x = dest_df["ne_freeze_index"].values
        y = dest_df["arrivals"].values
        if x.std() > 0:
            m, b = np.polyfit(x, y, 1)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, m * x_line + b, color="black", linewidth=1.5, linestyle="--", alpha=0.6)

        ax.set_title(dest, fontweight="bold", color=color)
        ax.set_xlabel(f"NE Freeze Index (°F below {freeze_threshold_f:.0f}°F)")
        ax.set_ylabel("Arrival Signal (index)")

    # Hide unused axes
    for j in range(len(destinations), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        "NE Freeze Index vs. Warm-Destination Arrivals",
        fontweight="bold", fontsize=14
    )
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────

def plot_pooling_shrinkage(
    posterior_samples: dict,
    destinations: list[str],
) -> plt.Figure:
    """
    Forest plot showing partial-pooling shrinkage of the NE Freeze Index
    coefficient (γ) for each destination.

    Parameters
    ----------
    posterior_samples : dict
        Dictionary keyed by variable name, values are numpy arrays of posterior draws.
        Expected keys (adjust to actual pymc-marketing param names):
          "gamma_global_mu"  : shape (n_draws,)  — global mean
          "gamma_dest"       : shape (n_draws, n_destinations) — per-destination
    destinations : list[str]
        Destination names in the same order as the last axis of gamma_dest.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    n_dest = len(destinations)

    # ── Global mean posterior ──────────────────────────────────────────────
    if "gamma_global_mu" in posterior_samples:
        gmu = posterior_samples["gamma_global_mu"].flatten()
        g_med   = np.median(gmu)
        g_lo    = np.percentile(gmu, 5)
        g_hi    = np.percentile(gmu, 95)
        ax.axvspan(g_lo, g_hi, alpha=0.12, color="#f4a582", label="Global μ (90% CI)")
        ax.axvline(g_med, color="#d73027", linewidth=1.8, linestyle="--", label=f"Global μ median ({g_med:.3f})")

    # ── Per-destination posteriors ──────────────────────────────────────────
    if "gamma_dest" in posterior_samples:
        gamma_dest = posterior_samples["gamma_dest"]
        # shape: (chains, draws, n_dest) or (draws, n_dest) — flatten chains
        if gamma_dest.ndim == 3:
            gamma_dest = gamma_dest.reshape(-1, gamma_dest.shape[-1])

        y_positions = np.arange(n_dest)
        for j, dest in enumerate(destinations):
            samples = gamma_dest[:, j]
            med  = np.median(samples)
            lo50 = np.percentile(samples, 25)
            hi50 = np.percentile(samples, 75)
            lo90 = np.percentile(samples, 5)
            hi90 = np.percentile(samples, 95)
            color = _dest_color(dest)

            # 90% interval
            ax.plot([lo90, hi90], [j, j], color=color, linewidth=1.5, alpha=0.5)
            # 50% interval (thicker)
            ax.plot([lo50, hi50], [j, j], color=color, linewidth=4.0, alpha=0.7)
            # Median dot
            ax.scatter([med], [j], color=color, s=80, zorder=5, label=dest)

        ax.set_yticks(y_positions)
        ax.set_yticklabels(destinations)
    else:
        ax.text(0.5, 0.5, "No gamma_dest samples provided.",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)

    ax.set_xlabel("NE Freeze Index Coefficient (γ)")
    ax.set_title(
        "Partial-Pooling Shrinkage — NE Freeze Index Effect per Destination\n"
        "(Data-sparse destinations are pulled toward the global mean)",
        fontweight="bold"
    )
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────

def plot_adstock_velocity(
    posterior_samples: dict,
    destinations: list[str],
    channel: str = "inspiration_search_spend",
    max_lag: int = 10,
) -> plt.Figure:
    """
    Plot posterior adstock decay curves per destination.
    Illustrates how the memory of the inspiration search channel differs:
    e.g., Hawaii has a longer planning horizon than Florida.

    Parameters
    ----------
    posterior_samples : dict
        Expected key: "alpha_<channel>" shape (draws,) or (draws, n_dest)
    destinations : list[str]
    channel : str
        Channel name to look up in posterior_samples.
    max_lag : int
        Number of lag weeks to plot.
    """
    lags = np.arange(max_lag + 1)
    key = f"alpha_{channel}"

    fig, ax = plt.subplots(figsize=(10, 5))

    if key not in posterior_samples:
        ax.text(
            0.5, 0.5,
            f"Posterior key '{key}' not found.\nAvailable: {list(posterior_samples.keys())}",
            ha="center", va="center", transform=ax.transAxes, fontsize=11
        )
        ax.set_title("Adstock Velocity (key not found)", fontweight="bold")
        plt.tight_layout()
        return fig

    alpha_samples = posterior_samples[key]
    if alpha_samples.ndim == 3:
        alpha_samples = alpha_samples.reshape(-1, alpha_samples.shape[-1])

    for j, dest in enumerate(destinations):
        if alpha_samples.ndim == 2:
            alphas = alpha_samples[:, j]
        else:
            alphas = alpha_samples.flatten()

        alpha_med = np.median(alphas)
        alpha_lo  = np.percentile(alphas, 5)
        alpha_hi  = np.percentile(alphas, 95)

        weights_med = alpha_med ** lags
        weights_lo  = alpha_lo  ** lags
        weights_hi  = alpha_hi  ** lags

        # Normalise
        weights_med /= weights_med.sum()
        weights_lo  /= weights_lo.sum()
        weights_hi  /= weights_hi.sum()

        color = _dest_color(dest)
        ax.plot(lags, weights_med, "-o", color=color, linewidth=2,
                markersize=4, label=f"{dest} (α med={alpha_med:.2f})")
        ax.fill_between(lags, weights_lo, weights_hi, color=color, alpha=0.15)

    ax.set_xlabel("Lag (weeks)")
    ax.set_ylabel("Normalised adstock weight")
    ax.set_title(
        f"Adstock Velocity — {channel.replace('_', ' ').title()}\n"
        "Longer decay = longer travel planning horizon",
        fontweight="bold"
    )
    ax.legend(fontsize=9)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────

def plot_saturation_frontier(
    posterior_samples: dict,
    destinations: list[str],
    channel: str = "promo_search_spend",
    spend_max: float = 100.0,
) -> plt.Figure:
    """
    Plot posterior saturation (diminishing returns) curves per destination.

    Parameters
    ----------
    posterior_samples : dict
        Expected keys:
          "lam_<channel>"  shape (draws,) or (draws, n_dest)
          "beta_<channel>" shape (draws,) or (draws, n_dest)
    destinations : list[str]
    channel : str
    spend_max : float
        Upper end of the spend axis (index units, typically 0-100).
    """
    spend_grid = np.linspace(0, spend_max, 300)
    lam_key  = f"lam_{channel}"
    beta_key = f"beta_{channel}"

    fig, axes = plt.subplots(
        1, len(destinations),
        figsize=(5 * len(destinations), 5),
        sharey=False
    )
    if len(destinations) == 1:
        axes = [axes]

    missing_keys = [k for k in [lam_key, beta_key] if k not in posterior_samples]
    if missing_keys:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(
            0.5, 0.5,
            f"Posterior keys not found: {missing_keys}\n"
            f"Available: {list(posterior_samples.keys())}",
            ha="center", va="center", transform=ax.transAxes, fontsize=11
        )
        ax.set_title("Saturation Frontier (keys not found)", fontweight="bold")
        plt.tight_layout()
        return fig

    lam_samples  = posterior_samples[lam_key]
    beta_samples = posterior_samples[beta_key]

    for arr in [lam_samples, beta_samples]:
        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])

    for j, (dest, ax) in enumerate(zip(destinations, axes)):
        color = _dest_color(dest)

        if lam_samples.ndim == 2:
            lams  = lam_samples[:, j]
            betas = beta_samples[:, j]
        else:
            lams  = lam_samples.flatten()
            betas = beta_samples.flatten()

        lam_med  = np.median(lams)
        beta_med = np.median(betas)

        # Logistic saturation: beta * (1 - e^{-lam*x}) / (1 + e^{-lam*x})
        def sat_curve(lam, beta, x):
            return beta * (1 - np.exp(-lam * x)) / (1 + np.exp(-lam * x))

        curve_med = sat_curve(lam_med, beta_med, spend_grid)

        # 90% credible band from random posterior draws
        n_sample = min(200, len(lams))
        idx = np.random.choice(len(lams), size=n_sample, replace=False)
        curves = np.array([sat_curve(lams[i], betas[i], spend_grid) for i in idx])
        lo = np.percentile(curves, 5, axis=0)
        hi = np.percentile(curves, 95, axis=0)

        ax.plot(spend_grid, curve_med, color=color, linewidth=2.5, label="Posterior median")
        ax.fill_between(spend_grid, lo, hi, color=color, alpha=0.2, label="90% CI")
        ax.set_title(dest, fontweight="bold", color=color)
        ax.set_xlabel(f"{channel.replace('_', ' ').title()} (index)")
        if j == 0:
            ax.set_ylabel("Incremental arrivals contribution")
        ax.legend(fontsize=8)

    fig.suptitle(
        f"Saturation Frontier — {channel.replace('_', ' ').title()}\n"
        "Diminishing returns per destination",
        fontweight="bold"
    )
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────

def plot_roi_summary(
    posterior_samples: dict,
    destinations: list[str],
    channels: list[str] | None = None,
) -> plt.Figure:
    """
    Horizontal bar chart showing posterior median channel ROI
    (mean incremental arrivals per 1-unit increase in channel index)
    across destinations.

    Parameters
    ----------
    posterior_samples : dict
        Expected keys: "roi_<channel>_<destination>"  shape (draws,)
        OR fallback to "beta_<channel>" if per-destination ROI not available.
    destinations : list[str]
    channels : list[str], optional
        Channel names. Defaults to ['promo_search_spend', 'inspiration_search_spend'].
    """
    if channels is None:
        channels = ["promo_search_spend", "inspiration_search_spend"]

    n_channels = len(channels)
    n_dest     = len(destinations)

    fig, axes = plt.subplots(1, n_channels, figsize=(7 * n_channels, max(4, n_dest * 0.6 + 1)))
    if n_channels == 1:
        axes = [axes]

    for ax, ch in zip(axes, channels):
        medians = []
        lo_errs = []
        hi_errs = []
        colors  = []

        for dest in destinations:
            roi_key = f"roi_{ch}_{dest}"
            beta_key = f"beta_{ch}"

            if roi_key in posterior_samples:
                samples = posterior_samples[roi_key].flatten()
            elif beta_key in posterior_samples:
                s = posterior_samples[beta_key]
                if s.ndim >= 2:
                    j = destinations.index(dest)
                    samples = s.reshape(-1, s.shape[-1])[:, j]
                else:
                    samples = s.flatten()
            else:
                samples = np.array([0.0])

            med = np.median(samples)
            lo  = med - np.percentile(samples, 5)
            hi  = np.percentile(samples, 95) - med
            medians.append(med)
            lo_errs.append(lo)
            hi_errs.append(hi)
            colors.append(_dest_color(dest))

        y_pos = np.arange(n_dest)
        bars = ax.barh(y_pos, medians, xerr=[lo_errs, hi_errs],
                       color=colors, alpha=0.8, ecolor="black",
                       capsize=4, height=0.55)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(destinations)
        ax.set_xlabel("Posterior Median ROI (arrivals / index unit)")
        ax.set_title(
            ch.replace("_", " ").title(),
            fontweight="bold"
        )
        ax.axvline(0, color="black", linewidth=0.8)

    fig.suptitle(
        "Channel ROI Summary — Posterior Median with 90% Credible Intervals",
        fontweight="bold"
    )
    plt.tight_layout()
    return fig
