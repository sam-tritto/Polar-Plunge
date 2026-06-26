import numpy as np
import pandas as pd

def geometric_adstock(x, alpha):
    """Computes geometric adstock decay.
    
    Parameters:
    -----------
    x : array-like
        The input marketing spend series.
    alpha : float
        Decay rate parameter (between 0 and 1).
        
    Returns:
    --------
    adstocked : np.ndarray
        The carryover spend series.
    """
    x = np.asarray(x, dtype=float)
    adstocked = np.zeros_like(x)
    adstocked[0] = x[0]
    for t in range(1, len(x)):
        adstocked[t] = x[t] + alpha * adstocked[t-1]
    return adstocked

def logistic_saturation(x, lam, beta):
    """Computes logistic saturation (diminishing returns).
    
    Parameters:
    -----------
    x : array-like
        The adstocked marketing spend.
    lam : float
        Efficiency parameter (steepness of the curve).
    beta : float
        Maximum potential contribution (asymptote/ceiling).
        
    Returns:
    --------
    saturated : np.ndarray
        The saturated contribution.
    """
    x = np.asarray(x, dtype=float)
    return beta * (1.0 - np.exp(-lam * x)) / (1.0 + np.exp(-lam * x))

def generate_synthetic_data(seed=42):
    """Generates synthetic time series dataset for a single Polar Plunge Resort.

    .. deprecated::
        This is the **legacy synthetic data generator** kept for model validation
        and unit-testing purposes. For the real Hierarchical MMM, use
        ``src.data_fetcher.build_full_dataframe()`` instead.

    Parameters:
    -----------
    seed : int, optional
        Random seed for reproducibility. Default is 42.
        
    Returns:
    --------
    df : pd.DataFrame
        Dataset containing:
        - date: Weekly timestamp (156 weeks)
        - revenue: Total booking revenue in USD
        - paid_search: Spend in USD (fast decay, high saturation)
        - social_media: Spend in USD (mid decay, moderate saturation)
        - ooh_billboards: Spend in USD (slow decay, high capacity)
        - snowfall_inches: Weekly snowfall control variable
        - economic_index: Macroeconomic control variable
    ground_truth : dict
        Dictionary of true parameters used for generation.
    """
    np.random.seed(seed)
    
    # 3 years of weekly data
    dates = pd.date_range(start="2023-01-01", periods=156, freq="W-SUN")
    n_weeks = len(dates)
    
    # --- Generate Controls ---
    # 1. Snowfall (inches): peaks in winter, zero in summer
    # Week index helper (0 to 51 repeated)
    week_of_year = dates.dayofyear // 7
    # Summer weeks (roughly May to September: week 18 to 40)
    is_summer = (week_of_year >= 18) & (week_of_year <= 40)
    
    snowfall = np.zeros(n_weeks)
    for t in range(n_weeks):
        if not is_summer[t]:
            # Winter weeks get snowfall. Peak is around week 2 (mid-January) or 50 (mid-December)
            w = week_of_year[t]
            dist_to_peak = min(abs(w - 2), abs(w - 50))
            # Average snowfall decays as we move away from winter peak
            mean_snow = max(0.5, 6.0 - 0.5 * dist_to_peak)
            snowfall[t] = np.random.gamma(shape=mean_snow, scale=1.2)
        else:
            snowfall[t] = 0.0
            
    # 2. Economic Index: A slow moving random walk around 1.0
    econ_steps = np.random.normal(0, 0.008, n_weeks)
    economic_index = 1.0 + np.cumsum(econ_steps)
    # Clamp to reasonable bounds
    economic_index = np.clip(economic_index, 0.85, 1.15)
    
    # --- Generate Marketing Spend (Inputs X) ---
    # 1. Paid Search: dynamic spend, aligned with search interest
    # Base search spend has organic peaks in winter and summer planning periods
    base_search = 2000 + 800 * np.cos(2 * np.pi * (np.arange(n_weeks) - 51) / 52)
    paid_search = np.clip(base_search + np.random.normal(0, 400, n_weeks), 500, 5000)
    
    # 2. Social Media: campaign-based, periodic spikes, sometimes zero
    social_media = np.zeros(n_weeks)
    # Define active campaign weeks (e.g. 4-week flights a few times a year)
    campaign_weeks = [
        # Pre-winter bookings
        (10, 14), (38, 44), 
        # Holiday campaigns
        (48, 51),
        # Summer splash campaign
        (22, 26)
    ]
    for t in range(n_weeks):
        w = week_of_year[t]
        active = any(start <= w <= end for start, end in campaign_weeks)
        if active:
            social_media[t] = np.random.uniform(2500, 6000)
        else:
            social_media[t] = np.random.uniform(200, 800) # residual spend
            
    # 3. OOH Billboards: large, steady burst campaigns every winter/summer transition
    ooh_billboards = np.zeros(n_weeks)
    # Runs in blocks
    ooh_flights = [
        # Pre-winter push
        (40, 47), 
        # Winter peak
        (1, 6),
        # Summer push
        (20, 24)
    ]
    for t in range(n_weeks):
        w = week_of_year[t]
        active = any(start <= w <= end for start, end in ooh_flights)
        if active:
            ooh_billboards[t] = 5000.0 # flat cost per billboard flight
        else:
            ooh_billboards[t] = 0.0
            
    # --- Ground Truth MMM Parameters ---
    # Adstock decay coefficients (alpha)
    alpha_ps = 0.15   # Paid Search: decays fast, immediate bookings
    alpha_sm = 0.40   # Social Media: medium decay, lag of a few weeks
    alpha_ooh = 0.75  # OOH Billboards: long decay, branding effect lasts months
    
    # Saturation parameters (beta: ceiling in USD, lam: steepness)
    beta_ps = 25000.0
    lam_ps = 0.0006
    
    beta_sm = 35000.0
    lam_sm = 0.0004
    
    beta_ooh = 45000.0
    lam_ooh = 0.00015
    
    # --- Generate Organic Demand & Seasonality ---
    # Baseline revenue (without marketing or controls)
    base_demand = 40000.0
    
    # Double-peaked seasonality: Primary winter peak (week 51), secondary summer peak (week 28)
    seasonality_wave = 15000.0 * np.cos(2 * np.pi * (np.arange(n_weeks) - 51) / 52) + \
                       6000.0 * np.cos(4 * np.pi * (np.arange(n_weeks) - 28) / 52)
                       
    # Combine baseline and seasonality
    organic_revenue = base_demand + seasonality_wave
    
    # Apply controls
    snow_impact = 1800.0 * snowfall
    econ_multiplier = economic_index
    
    # Final base demand with controls
    baseline_with_controls = (organic_revenue + snow_impact) * econ_multiplier
    
    # --- Calculate Channel Contributions ---
    adstock_ps = geometric_adstock(paid_search, alpha_ps)
    contrib_ps = logistic_saturation(adstock_ps, lam_ps, beta_ps)
    
    adstock_sm = geometric_adstock(social_media, alpha_sm)
    contrib_sm = logistic_saturation(adstock_sm, lam_sm, beta_sm)
    
    adstock_ooh = geometric_adstock(ooh_billboards, alpha_ooh)
    contrib_ooh = logistic_saturation(adstock_ooh, lam_ooh, beta_ooh)
    
    # Total marketing contribution
    marketing_contrib = contrib_ps + contrib_sm + contrib_ooh
    
    # --- Assemble Final Target with Noise ---
    noise = np.random.normal(0, 3000.0, n_weeks)
    revenue = baseline_with_controls + marketing_contrib + noise
    
    # Clean up to ensure no negative revenue
    revenue = np.clip(revenue, 10000.0, None)
    
    # Create DataFrame
    df = pd.DataFrame({
        "date": dates,
        "revenue": revenue,
        "paid_search": paid_search,
        "social_media": social_media,
        "ooh_billboards": ooh_billboards,
        "snowfall_inches": snowfall,
        "economic_index": economic_index
    })
    
    # Create ground truth registry
    ground_truth = {
        "base_demand": base_demand,
        "seasonality_coef": 1.0,
        "snow_coef": 1800.0,
        "channels": {
            "paid_search": {"alpha": alpha_ps, "lambda": lam_ps, "beta": beta_ps},
            "social_media": {"alpha": alpha_sm, "lambda": lam_sm, "beta": beta_sm},
            "ooh_billboards": {"alpha": alpha_ooh, "lambda": lam_ooh, "beta": beta_ooh}
        }
    }
    
    return df, ground_truth

if __name__ == "__main__":
    df, gt = generate_synthetic_data()
    print("Generated dataset successfully!")
    print(f"Dataset shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nGround truth parameters for Paid Search:")
    print(gt["channels"]["paid_search"])
