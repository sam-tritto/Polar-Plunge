"""
data_fetcher.py
================
Fetches and assembles real data for the Polar Plunge Index (PPI) project.

Data sources
------------
- NOAA Climate Data Online (CDO) API  — Northeast daily temperatures → Freeze Index
- Google Trends (pytrends)            — Channel spend proxies & destination arrival proxies
- Hawaii DBEDT                        — Official monthly visitor arrivals (interpolated to weekly)

Output schema
-------------
date                      : week-ending Sunday (pd.Timestamp)
destination               : str  (one of DESTINATIONS)
arrivals                  : float  (index 0-100 or actual arrivals for Hawaii)
promo_search_spend        : float  (Google Trends index: "expedia deals" + "booking.com hotels")
inspiration_search_spend  : float  (Google Trends index: "best winter vacations" + "warm places to travel")
ne_freeze_index           : float  (degrees below 25°F, clipped to ≥0; 0 in warm weeks)
"""

import os
import time
import io
import warnings
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.interpolate import interp1d
from dotenv import load_dotenv

# ── pytrends may raise noisy connection warnings ──────────────────────────────
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("pytrends").setLevel(logging.WARNING)

# ── Load credentials from .env ────────────────────────────────────────────────
load_dotenv()
NOAA_TOKEN = os.getenv("NOAA_TOKEN", "")

# ── Constants ─────────────────────────────────────────────────────────────────
DESTINATIONS = ["Hawaii", "Florida", "Puerto Rico", "Costa Rica", "Cancun"]

# NOAA station IDs (GHCND identifiers for airport / city-centre stations)
# These are well-known, long-running stations with near-complete records.
NOAA_STATIONS = {
    "NYC":          "GHCND:USW00094728",   # Central Park
    "Boston":       "GHCND:USW00014739",   # Boston Logan Airport
    "Philadelphia": "GHCND:USW00013739",   # Philadelphia International
    "Chicago":      "GHCND:USW00094846",   # Chicago O'Hare
}

NOAA_BASE_URL = "https://www.ncdc.noaa.gov/cdo-web/api/v2/data"

# Google Trends keyword groups
PROMO_KEYWORDS      = ["expedia deals", "booking.com hotels"]
INSPIRATION_KEYWORDS = ["best winter vacations", "warm places to travel"]

# Destination-specific arrival proxy keywords (US geo unless noted)
ARRIVAL_KEYWORDS = {
    "Hawaii":      "flights to Hawaii",
    "Florida":     "flights to Florida",
    "Puerto Rico": "flights to Puerto Rico",
    "Costa Rica":  "flights to Costa Rica",
    "Cancun":      "flights to Cancun",
}

# Hawaii DBEDT — monthly visitor statistics CSV (all-visitor total)
# Source: https://dbedt.hawaii.gov/visitor/tourism-data-tables/
HAWAII_CSV_URL = (
    "https://dbedt.hawaii.gov/visitor/wp-content/uploads/Tourism-Data-Tables.xlsx"
)
# Fallback: direct CSV published alongside the xlsx
HAWAII_CSV_FALLBACK = (
    "https://dbedt.hawaii.gov/visitor/wp-content/uploads/20-VCA_monthly.csv"
)

FREEZE_THRESHOLD_F = 25.0   # °F — trips below this count toward the freeze index


# ─────────────────────────────────────────────────────────────────────────────
# NOAA helpers
# ─────────────────────────────────────────────────────────────────────────────

def _noaa_request(endpoint: str, params: dict, token: str, max_retries: int = 3) -> dict:
    """Single NOAA CDO API request with retry logic for timeouts and rate-limits."""
    headers = {"token": token}
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(endpoint, params=params, headers=headers, timeout=60)
        except requests.exceptions.Timeout:
            if attempt < max_retries:
                wait = 5 * attempt
                print(f"[NOAA] Request timed out (attempt {attempt}/{max_retries}) — retrying in {wait}s")
                time.sleep(wait)
                continue
            raise
        if resp.status_code == 429:
            wait = 10 * attempt
            print(f"[NOAA] Rate limited (attempt {attempt}/{max_retries}) — sleeping {wait}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("[NOAA] Max retries exceeded")
# Default path for the NOAA intermediate cache
NOAA_CACHE_PATH = Path("data/noaa_raw.parquet")


def fetch_noaa_temperatures(
    start: str,
    end: str,
    api_token: str | None = None,
    cache_path: "Path | str | None" = NOAA_CACHE_PATH,
    freeze_threshold_f: float = 25.0,
) -> pd.DataFrame:
    """
    Pull daily TMAX and TMIN from NOAA CDO for four Northeast stations,
    compute (TMAX+TMIN)/2 as the daily mean in °F, aggregate to weekly means,
    and compute the Northeast Freeze Index.

    Note: TAVG is sparsely available on GHCND; TMAX+TMIN are near-complete.

    Parameters
    ----------
    start, end : str
        ISO date strings, e.g. "2022-01-01".
    api_token : str, optional
        NOAA CDO token. Falls back to NOAA_TOKEN env var.
    cache_path : Path or str or None
        If set, load from this parquet file when it exists and save to it after
        a successful fetch.  Pass ``None`` to disable caching entirely.
        Defaults to ``data/noaa_raw.parquet`` relative to the working directory.
    freeze_threshold_f : float, optional
        Degrees Fahrenheit threshold. Any temperature below this counts toward
        the freeze index. Defaults to 25.0.

    Returns
    -------
    pd.DataFrame with columns [date, ne_avg_temp_f, ne_freeze_index]
        date            : week-ending Sunday
        ne_avg_temp_f   : mean temp across all NE stations (°F)
        ne_freeze_index : max(0, freeze_threshold_f - ne_avg_temp_f)
    """
    # ── Cache hit? ────────────────────────────────────────────────────────
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            print(f"[NOAA] Loading cached data from {cache_path}")
            cached = pd.read_parquet(cache_path)
            # Recompute the freeze index using the specified threshold
            if "ne_avg_temp_f" in cached.columns:
                cached["ne_freeze_index"] = (
                    (freeze_threshold_f - cached["ne_avg_temp_f"]).clip(lower=0)
                )
            print(f"[NOAA] {len(cached)} weekly rows | "
                  f"{cached['date'].min().date()} → {cached['date'].max().date()}")
            return cached

    token = api_token or NOAA_TOKEN
    if not token:
        raise ValueError(
            "NOAA_TOKEN not found. Set it in your .env file or pass api_token=."
        )

    records = []
    station_ids = list(NOAA_STATIONS.values())

    # NOAA CDO API max date range per request is 1 year; chunk by year
    start_dt = datetime.fromisoformat(start)
    end_dt   = datetime.fromisoformat(end)

    year_ranges = []
    cur = start_dt
    while cur <= end_dt:
        chunk_end = min(datetime(cur.year, 12, 31), end_dt)
        year_ranges.append((cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        cur = datetime(cur.year + 1, 1, 1)

    # Per-chunk checkpoint directory — survives a mid-run network failure
    checkpoint_dir = Path("data/noaa_chunks")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for yr_start, yr_end in year_ranges:
        # Fetch TMAX and TMIN separately — GHCND has both reliably
        for datatype in ("TMAX", "TMIN"):
            chunk_file = checkpoint_dir / f"{datatype}_{yr_start[:4]}.json"

            # ── Resume: skip chunks already on disk ───────────────────────
            if chunk_file.exists():
                import json
                chunk_records = json.loads(chunk_file.read_text())
                print(f"[NOAA] Loaded checkpoint: {datatype} {yr_start[:4]} "
                      f"({len(chunk_records)} records)")
                records.extend(chunk_records)
                continue

            offset = 1
            dt_fetched = 0   # count for this datatype only
            chunk_records = []

            while True:
                # Pass stationid as repeated tuple params (not a list)
                # so requests encodes: ?stationid=X&stationid=Y&...
                params = [
                    ("datasetid",  "GHCND"),
                    ("datatypeid", datatype),
                    ("startdate",  yr_start),
                    ("enddate",    yr_end),
                    ("units",      "standard"),   # °F
                    ("limit",      1000),
                    ("offset",     offset),
                ]
                for sid in station_ids:
                    params.append(("stationid", sid))

                headers = {"token": token}
                resp = None
                for attempt in range(1, 5):
                    try:
                        resp = requests.get(
                            NOAA_BASE_URL, params=params, headers=headers, timeout=60
                        )
                    except (requests.exceptions.Timeout,
                            requests.exceptions.ConnectionError) as exc:
                        wait = 10 * attempt
                        print(f"[NOAA] {type(exc).__name__} for {datatype} {yr_start}→{yr_end} "
                              f"(attempt {attempt}/4) — retrying in {wait}s")
                        time.sleep(wait)
                        resp = None
                        continue
                    if resp.status_code == 429:
                        wait = 15 * attempt
                        print(f"[NOAA] Rate limited — sleeping {wait}s")
                        time.sleep(wait)
                        resp = None
                        continue
                    break  # success or non-retryable HTTP error
                if resp is None:
                    print(f"[NOAA] All retries exhausted for {datatype} {yr_start}→{yr_end} — skipping chunk")
                    break
                if not resp.ok:
                    print(f"[NOAA] HTTP {resp.status_code} for {datatype} "
                          f"{yr_start}→{yr_end}: {resp.text[:200]}")
                    break

                data = resp.json()
                batch = data.get("results", [])
                if not batch:
                    print(f"[NOAA] No results for {datatype} {yr_start}→{yr_end} "
                          f"(offset={offset})")
                    break

                for r in batch:
                    r["datatype_fetched"] = datatype
                chunk_records.extend(batch)
                dt_fetched += len(batch)

                meta  = data.get("metadata", {}).get("resultset", {})
                total = int(meta.get("count", 0))
                print(f"[NOAA] {datatype} {yr_start}→{yr_end}: "
                      f"{dt_fetched} / {total} records")
                if offset + 1000 > total:
                    break
                offset += 1000
                time.sleep(0.3)

            # ── Save checkpoint for this chunk ────────────────────────────
            if chunk_records:
                import json
                chunk_file.write_text(json.dumps(chunk_records))
                print(f"[NOAA] Checkpointed {datatype} {yr_start[:4]} → {chunk_file}")
            records.extend(chunk_records)

        time.sleep(0.5)   # between yearly chunks

    if not records:
        raise RuntimeError(
            "NOAA returned no temperature records. "
            "Check your token, station IDs, and date range."
        )

    df_raw = pd.DataFrame(records)
    print(f"[NOAA] Total raw records fetched: {len(df_raw)}")
    df_raw["date"]  = pd.to_datetime(df_raw["date"])
    df_raw["value"] = pd.to_numeric(df_raw["value"], errors="coerce")

    # Pivot so each row is (date, station) with TMAX and TMIN columns
    pivot = (
        df_raw
        .pivot_table(
            index=["date", "station"],
            columns="datatype",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
    )
    pivot.columns.name = None

    # Daily mean = (TMAX + TMIN) / 2
    tmax_col = "TMAX" if "TMAX" in pivot.columns else None
    tmin_col = "TMIN" if "TMIN" in pivot.columns else None

    if tmax_col and tmin_col:
        pivot["avg_temp_f"] = (pivot[tmax_col] + pivot[tmin_col]) / 2
    elif tmax_col:
        pivot["avg_temp_f"] = pivot[tmax_col]
    elif tmin_col:
        pivot["avg_temp_f"] = pivot[tmin_col]
    else:
        raise RuntimeError("Neither TMAX nor TMIN found in NOAA response.")

    # Daily mean across all stations
    daily = (
        pivot.groupby("date")["avg_temp_f"]
        .mean()
        .reset_index()
    )
    daily["date"] = pd.to_datetime(daily["date"])

    # Resample to week-ending Sunday
    daily = daily.set_index("date")
    weekly = daily.resample("W-SUN").mean().reset_index()
    weekly.rename(columns={"avg_temp_f": "ne_avg_temp_f"}, inplace=True)

    # Northeast Freeze Index: degrees below threshold, floored at 0
    weekly["ne_freeze_index"] = (
        (freeze_threshold_f - weekly["ne_avg_temp_f"]).clip(lower=0)
    )

    result = weekly[["date", "ne_avg_temp_f", "ne_freeze_index"]]

    # ── Cache save ────────────────────────────────────────────────────────
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(cache_path, index=False)
        print(f"[NOAA] Saved {len(result)} weekly rows to {cache_path}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Google Trends helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_trends_single(
    keywords: list[str],
    geo: str,
    start: str,
    end: str,
    max_retries: int = 5,
) -> pd.DataFrame:
    """
    Pull weekly Google Trends interest-over-time for a keyword list.
    Returns a DataFrame indexed by date with one column per keyword (0-100 scale).
    Uses an outer retry loop with exponential back-off + jitter to handle
    Google's aggressive 429 rate-limiting (pytrends' built-in retry is too fast).
    """
    import random
    from pytrends.request import TrendReq

    timeframe = f"{start} {end}"

    for attempt in range(1, max_retries + 1):
        try:
            # Re-create the session each attempt — helps clear stale cookies.
            pytrends = TrendReq(hl="en-US", tz=300, timeout=(10, 60), retries=0)
            pytrends.build_payload(keywords, cat=0, timeframe=timeframe, geo=geo)
            time.sleep(2 + random.uniform(0, 1))   # polite pre-request delay
            df = pytrends.interest_over_time()
            break  # success
        except Exception as exc:
            wait = min(15 * (2 ** (attempt - 1)), 120) + random.uniform(0, 10)
            if attempt < max_retries:
                print(f"[Trends] Error on attempt {attempt}/{max_retries} "
                      f"({type(exc).__name__}) — retrying in {wait:.0f}s")
                time.sleep(wait)
            else:
                print(f"[Trends] All {max_retries} attempts failed for {keywords}: {exc}")
                dates = pd.date_range(start=start, end=end, freq="W-SUN")
                return pd.DataFrame(0.0, index=dates, columns=keywords)

    if df.empty:
        dates = pd.date_range(start=start, end=end, freq="W-SUN")
        return pd.DataFrame(0.0, index=dates, columns=keywords)

    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    if "isPartial" in df.columns:
        df = df.drop(columns=["isPartial"])
    return df


def fetch_google_trends(
    keywords: list[str],
    geo: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Fetch Google Trends for a list of keywords, averaging across all keywords
    to form a single composite index.  Because pytrends caps at 5 keywords per
    request, we batch in groups of 5 and average.

    Returns DataFrame with columns [date, trend_index].
    """
    # Split into batches of 5 (pytrends limit)
    batches = [keywords[i:i+5] for i in range(0, len(keywords), 5)]
    frames = []
    for batch in batches:
        df = _fetch_trends_single(batch, geo=geo, start=start, end=end)
        frames.append(df)
        time.sleep(2)

    combined = pd.concat(frames, axis=1).fillna(0)
    composite = combined.mean(axis=1).rename("trend_index")
    result = composite.reset_index().rename(columns={"index": "date"})
    result["date"] = pd.to_datetime(result["date"])
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Hawaii DBEDT arrivals
# ─────────────────────────────────────────────────────────────────────────────

def fetch_hawaii_arrivals(start: str, end: str) -> pd.DataFrame:
    """
    Download Hawaii DBEDT monthly total visitor arrivals and interpolate
    to weekly frequency (week-ending Sunday).

    Falls back to a synthetic seasonal pattern if the remote CSV is unavailable,
    so the rest of the pipeline stays runnable.

    Returns DataFrame with columns [date, arrivals].
    """
    monthly_df = None

    # ── Try primary: the DBEDT xlsx summary table ──────────────────────────
    try:
        resp = requests.get(HAWAII_CSV_URL, timeout=20)
        resp.raise_for_status()
        # The xlsx has a sheet called "Monthly" or similar; we read all sheets
        xlsx = pd.ExcelFile(io.BytesIO(resp.content))
        for sheet in xlsx.sheet_names:
            try:
                tmp = xlsx.parse(sheet, header=None)
                # Look for a row containing month names or year numbers
                # The DBEDT table has year columns and month rows
                # We'll do a best-effort parse: find numeric cells that look like arrivals (>100k)
                # Strategy: melt everything, filter plausible rows
                tmp_str = tmp.astype(str)
                # Check if "Total" appears somewhere (common in DBEDT tables)
                if tmp_str.apply(lambda col: col.str.contains("Total", case=False, na=False)).any().any():
                    monthly_df = _parse_dbedt_xlsx(tmp)
                    if monthly_df is not None and len(monthly_df) > 12:
                        break
            except Exception:
                continue
    except Exception as e:
        print(f"[Hawaii] Primary XLSX fetch failed: {e}")

    # ── Try fallback: simple CSV ───────────────────────────────────────────
    if monthly_df is None or len(monthly_df) < 12:
        try:
            resp = requests.get(HAWAII_CSV_FALLBACK, timeout=20)
            resp.raise_for_status()
            raw = pd.read_csv(io.StringIO(resp.text))
            monthly_df = _parse_dbedt_csv(raw)
        except Exception as e:
            print(f"[Hawaii] CSV fallback also failed: {e}")

    # ── Fallback if remote is unreachable ──────────────────────────────────
    if monthly_df is None or len(monthly_df) < 12:
        print("[Hawaii] DBEDT remote source unreachable. Falling back to Google Trends arrivals proxy.")
        try:
            result = _fetch_destination_arrivals("Hawaii", start=start, end=end)
            if not result.empty:
                return result
        except Exception as e:
            print(f"[Hawaii] Google Trends fallback also failed: {e}")

        # If both failed, use synthetic seasonal pattern as a last resort
        print("[Hawaii] Using synthetic seasonal pattern as fallback.")
        monthly_df = _synthetic_hawaii_arrivals(start, end)

    # Filter to the requested date range
    start_dt = pd.Timestamp(start)
    end_dt   = pd.Timestamp(end)
    monthly_df = monthly_df[
        (monthly_df["date"] >= start_dt) & (monthly_df["date"] <= end_dt)
    ].copy()

    if monthly_df.empty:
        # If the filtered dataframe is empty, use synthetic seasonal pattern
        print("[Hawaii] Filtered data is empty. Using synthetic seasonal pattern.")
        monthly_df = _synthetic_hawaii_arrivals(start, end)

    # ── Interpolate monthly → weekly ──────────────────────────────────────
    monthly_df = monthly_df.sort_values("date").reset_index(drop=True)
    ts_unix    = monthly_df["date"].astype(np.int64) // 10**9
    arrivals   = monthly_df["arrivals"].values

    interp_fn  = interp1d(ts_unix, arrivals, kind="linear", fill_value="extrapolate")

    weekly_dates = pd.date_range(start=start_dt, end=end_dt, freq="W-SUN")
    weekly_unix  = weekly_dates.astype(np.int64) // 10**9
    weekly_arrivals = interp_fn(weekly_unix).clip(min=0)

    result = pd.DataFrame({"date": weekly_dates, "arrivals": weekly_arrivals})
    # Rescale to 0-100 index so it's comparable to Google Trends proxies
    max_val = result["arrivals"].max()
    if max_val > 0:
        result["arrivals"] = result["arrivals"] / max_val * 100
    return result


def _parse_dbedt_xlsx(raw: pd.DataFrame) -> pd.DataFrame | None:
    """
    Best-effort parse of the DBEDT xlsx table into a monthly (date, arrivals) frame.
    The DBEDT "Total Visitors" table typically has years across columns and months in rows.
    """
    try:
        # Find row index where month names appear
        month_map = {
            "january": 1, "february": 2, "march": 3, "april": 4,
            "may": 5, "june": 6, "july": 7, "august": 8,
            "september": 9, "october": 10, "november": 11, "december": 12,
            "jan": 1, "feb": 2, "mar": 3, "apr": 4,
            "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
        }
        records = []
        for _, row in raw.iterrows():
            vals = row.values
            month = None
            for v in vals:
                sv = str(v).strip().lower()
                if sv in month_map:
                    month = month_map[sv]
                    break
            if month is None:
                continue
            for v in vals:
                sv = str(v).replace(",", "").strip()
                try:
                    n = float(sv)
                    if n > 50_000:   # plausible monthly arrivals
                        records.append(n)
                except ValueError:
                    pass
        if not records:
            return None
        # Assign months starting from Jan 2000 (we'll re-anchor later)
        dates = pd.date_range(start="2000-01-01", periods=len(records), freq="MS")
        return pd.DataFrame({"date": dates, "arrivals": records})
    except Exception:
        return None


def _parse_dbedt_csv(raw: pd.DataFrame) -> pd.DataFrame | None:
    """Parse the simpler DBEDT CSV format."""
    try:
        # Look for columns resembling 'Year', 'Month', 'Total'
        cols_lower = {c: c.lower() for c in raw.columns}
        year_col  = next((c for c, cl in cols_lower.items() if "year"  in cl), None)
        month_col = next((c for c, cl in cols_lower.items() if "month" in cl), None)
        total_col = next(
            (c for c, cl in cols_lower.items() if "total" in cl or "visitor" in cl), None
        )
        if not all([year_col, month_col, total_col]):
            return None
        df = raw[[year_col, month_col, total_col]].dropna()
        df.columns = ["year", "month", "arrivals"]
        df["arrivals"] = pd.to_numeric(
            df["arrivals"].astype(str).str.replace(",", ""), errors="coerce"
        )
        df["date"] = pd.to_datetime(
            df["year"].astype(int).astype(str)
            + "-"
            + df["month"].astype(int).astype(str).str.zfill(2)
            + "-01"
        )
        return df[["date", "arrivals"]].dropna()
    except Exception:
        return None


def _synthetic_hawaii_arrivals(start: str, end: str) -> pd.DataFrame:
    """
    Generate a realistic synthetic monthly Hawaii arrivals series as a fallback.
    Peaks in winter (Jan-Mar) and summer (Jun-Aug), troughs in spring and fall.
    Scaled to ~900k visitors/month at peak (pre-COVID baseline).
    """
    dates = pd.date_range(start=start, end=end, freq="MS")
    n = len(dates)
    month_idx = np.array([d.month for d in dates])
    # Seasonal pattern: primary winter peak, secondary summer peak
    seasonal = (
        800_000
        + 150_000 * np.cos(2 * np.pi * (month_idx - 1) / 12)
        + 60_000  * np.cos(4 * np.pi * (month_idx - 7) / 12)
    )
    noise = np.random.default_rng(0).normal(0, 20_000, n)
    arrivals = (seasonal + noise).clip(min=300_000)
    return pd.DataFrame({"date": dates, "arrivals": arrivals})


# ─────────────────────────────────────────────────────────────────────────────
# Per-destination arrival proxy (non-Hawaii)
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_destination_arrivals(destination: str, start: str, end: str) -> pd.DataFrame:
    """
    For destinations without official arrival data, use a Google Trends
    'flights to <destination>' search index as an arrival proxy (0-100).
    """
    keyword = ARRIVAL_KEYWORDS[destination]
    df = fetch_google_trends([keyword], geo="US", start=start, end=end)
    df = df.rename(columns={"trend_index": "arrivals"})
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Channel spend proxies (shared across all destinations)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_channel_proxies(start: str, end: str) -> pd.DataFrame:
    """
    Fetch weekly Google Trends indexes for:
      - promo_search_spend     : "expedia deals" + "booking.com hotels"
      - inspiration_search_spend: "best winter vacations" + "warm places to travel"

    Both are US-wide signals that represent the OTA/inspiration demand environment.
    Returns DataFrame with columns [date, promo_search_spend, inspiration_search_spend].
    """
    print("[Trends] Fetching promo channel proxy...")
    promo = fetch_google_trends(PROMO_KEYWORDS, geo="US", start=start, end=end)
    promo = promo.rename(columns={"trend_index": "promo_search_spend"})

    print("[Trends] Fetching inspiration channel proxy...")
    time.sleep(3)   # avoid rate limit between calls
    inspiration = fetch_google_trends(INSPIRATION_KEYWORDS, geo="US", start=start, end=end)
    inspiration = inspiration.rename(columns={"trend_index": "inspiration_search_spend"})

    merged = promo.merge(inspiration, on="date", how="outer").sort_values("date")
    merged = merged.fillna(0)
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# Master builder
# ─────────────────────────────────────────────────────────────────────────────

def build_full_dataframe(
    start: str = "2022-01-01",
    end: str | None = None,
    noaa_token: str | None = None,
    skip_noaa: bool = False,
    noaa_df: "pd.DataFrame | None" = None,
    freeze_threshold_f: float = 25.0,
) -> pd.DataFrame:
    """
    Assemble the complete long-format DataFrame for the Polar Plunge Index MMM.

    Parameters
    ----------
    start : str
        Start date (ISO), inclusive.
    end : str, optional
        End date (ISO), inclusive. Defaults to today.
    noaa_token : str, optional
        NOAA CDO API token. Falls back to NOAA_TOKEN env var.
    skip_noaa : bool
        If True, skip NOAA fetch and fill ne_freeze_index with zeros.
        Useful for offline / testing mode.
    noaa_df : pd.DataFrame, optional
        Pre-fetched NOAA result (from a previous ``fetch_noaa_temperatures``
        call). When provided, skip_noaa and noaa_token are ignored and this
        DataFrame is used directly — handy when the Trends fetch failed and
        you want to resume without re-running the slow NOAA fetch.

    Returns
    -------
    pd.DataFrame  — long format, columns:
        date | destination | arrivals | promo_search_spend |
        inspiration_search_spend | ne_freeze_index
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    print(f"[PPI] Building dataset for {start} → {end}")
    print(f"[PPI] Destinations: {DESTINATIONS}")

    # ── 1. Northeast Freeze Index ──────────────────────────────────────────
    if noaa_df is not None:
        print(f"[NOAA] Using pre-fetched NOAA data ({len(noaa_df)} weekly rows) — skipping fetch.")
        # Recompute freeze index using specified threshold in case it changed
        noaa_df = noaa_df.copy()
        if "ne_avg_temp_f" in noaa_df.columns:
            noaa_df["ne_freeze_index"] = (
                (freeze_threshold_f - noaa_df["ne_avg_temp_f"]).clip(lower=0)
            )
    elif skip_noaa:
        print("[NOAA] Skipping NOAA fetch (skip_noaa=True) — using zeros.")
        weekly_dates = pd.date_range(start=start, end=end, freq="W-SUN")
        noaa_df = pd.DataFrame({
            "date":           weekly_dates,
            "ne_avg_temp_f":  np.nan,
            "ne_freeze_index": 0.0,
        })
    else:
        print("[NOAA] Fetching Northeast temperatures...")
        noaa_df = fetch_noaa_temperatures(
            start=start, end=end, api_token=noaa_token, freeze_threshold_f=freeze_threshold_f
        )
        print(f"[NOAA] Done — {len(noaa_df)} weekly rows.")

    # ── 2. Channel spend proxies (US-wide, shared) ────────────────────────
    channel_df = fetch_channel_proxies(start=start, end=end)
    print(f"[Trends] Channel proxies: {len(channel_df)} weekly rows.")

    # ── 3. Per-destination arrivals ───────────────────────────────────────
    dest_frames = []
    for dest in DESTINATIONS:
        print(f"[Arrivals] Fetching arrivals for {dest}...")
        if dest == "Hawaii":
            arr_df = fetch_hawaii_arrivals(start=start, end=end)
        else:
            arr_df = _fetch_destination_arrivals(dest, start=start, end=end)
            time.sleep(2)
        arr_df["destination"] = dest
        dest_frames.append(arr_df)

    arrivals_df = pd.concat(dest_frames, ignore_index=True)

    # ── 4. Merge everything ───────────────────────────────────────────────
    df = (
        arrivals_df
        .merge(channel_df, on="date", how="left")
        .merge(noaa_df[["date", "ne_freeze_index"]], on="date", how="left")
    )

    # Fill any missing values from merge edges
    df["promo_search_spend"]       = df["promo_search_spend"].fillna(0)
    df["inspiration_search_spend"] = df["inspiration_search_spend"].fillna(0)
    df["ne_freeze_index"]          = df["ne_freeze_index"].fillna(0)

    # ── 5. Enforce column order & sort ────────────────────────────────────
    df = df[[
        "date",
        "destination",
        "arrivals",
        "promo_search_spend",
        "inspiration_search_spend",
        "ne_freeze_index",
    ]].sort_values(["destination", "date"]).reset_index(drop=True)

    print(f"[PPI] Final dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"      Destinations  : {df['destination'].unique().tolist()}")
    print(f"      Date range    : {df['date'].min().date()} → {df['date'].max().date()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# CLI smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("Polar Plunge data_fetcher.py — smoke test")
    print("=" * 60)

    # Run in skip_noaa mode if no token is set, so the schema can be verified offline
    has_token = bool(NOAA_TOKEN)
    if not has_token:
        print("WARNING: NOAA_TOKEN not found — running with skip_noaa=True (freeze index = 0)")

    df = build_full_dataframe(
        start="2022-01-01",
        end="2022-04-30",   # short range for smoke test
        skip_noaa=(not has_token),
    )

    print("\nSchema:")
    print(df.dtypes)
    print("\nFirst rows:")
    print(df.head(10).to_string())
    print("\nDescriptive stats:")
    print(df.describe())

    if df.shape[1] == 6 and set(df.columns) == {
        "date", "destination", "arrivals",
        "promo_search_spend", "inspiration_search_spend", "ne_freeze_index"
    }:
        print("\n✓ Schema check passed.")
    else:
        print("\n✗ Schema check FAILED — unexpected columns.")
        sys.exit(1)
