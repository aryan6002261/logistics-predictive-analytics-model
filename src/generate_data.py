"""
Synthetic Data Generator for Mumbai E-Commerce Courier Network (~1.5M Scan Rows).

Generates realistic shipment, hub, route, vehicle, and warehouse scan records
across 12 Mumbai hubs from 2025-01-01 to 2025-06-30, deliberately embedding:
  1. Out-of-order and duplicate warehouse/vehicle scan events
  2. Delivery and scan timestamps recorded in mixed timezones (IST, UTC, SGT, GST)
  3. Hub renames / code changes after a network restructuring on 2025-04-01
  4. Realistic missingness, high-cardinality sellers/pincodes, and seasonal congestion
"""

from pathlib import Path
import numpy as np
import pandas as pd


SEED = 42
N_SHIPMENTS = 300_000  # 300,000 shipments * ~5 scans = ~1,500,000 scan rows
DATA_DIR = Path("data")


def build_hubs() -> pd.DataFrame:
    """Create the 12 Mumbai courier hubs including 2025-08-01 network rename metadata."""
    hubs = [
        ("HUB01", "MUM-BWD", "MUM-BWD-N", "Bhiwandi Mega Sort", "Bhiwandi North Gateway", "Thane-Bhiwandi", 460, 19.2813, 73.0483, 1.38),
        ("HUB02", "MUM-AND", "MUM-AND", "Andheri East Hub", "Andheri East Hub", "Western Suburbs", 360, 19.1136, 72.8697, 1.06),
        ("HUB03", "MUM-TRB", "MUM-NMV-TRB", "Turbhe Logistics Park", "Navi Mumbai Turbhe Hub", "Navi Mumbai", 350, 19.0771, 73.0169, 0.92),
        ("HUB04", "MUM-THN", "MUM-THN", "Thane West Hub", "Thane West Hub", "Thane-Bhiwandi", 160, 19.2183, 72.9781, 1.00),
        ("HUB05", "MUM-LPR", "MUM-SOP-LPR", "Lower Parel Sort", "South Mumbai Parel Hub", "South Mumbai", 130, 18.9977, 72.8376, 1.25),
        ("HUB06", "MUM-GOR", "MUM-GOR", "Goregaon Express Hub", "Goregaon Express Hub", "Western Suburbs", 150, 19.1663, 72.8526, 0.95),
        ("HUB07", "MUM-CHM", "MUM-CHM", "Chembur East Hub", "Chembur East Hub", "Central Suburbs", 130, 19.0522, 72.9005, 0.98),
        ("HUB08", "MUM-VSR", "MUM-PLG-VSR", "Vasai-Virar Depot", "Palghar-Vasai Outer Hub", "Outer MMR", 110, 19.3919, 72.8397, 1.22),
        ("HUB09", "MUM-PNV", "MUM-PNV", "Panvel Gateway", "Panvel Gateway", "Navi Mumbai", 120, 18.9894, 73.1175, 0.90),
        ("HUB10", "MUM-BOR", "MUM-BOR", "Borivali North Hub", "Borivali North Hub", "Western Suburbs", 140, 19.2307, 72.8567, 1.02),
        ("HUB11", "MUM-KRL", "MUM-KRL", "Kurla Central Sort", "Kurla Central Sort", "Central Suburbs", 310, 19.0726, 72.8845, 1.42),
        ("HUB12", "MUM-CLB", "MUM-CLB", "Colaba-Fort Dispatch", "Colaba-Fort Dispatch", "South Mumbai", 100, 18.9067, 72.8147, 1.15),
    ]
    return pd.DataFrame(
        hubs,
        columns=[
            "canonical_hub_id",
            "legacy_hub_code",
            "new_hub_code",
            "legacy_hub_name",
            "new_hub_name",
            "region",
            "daily_capacity",
            "lat",
            "lon",
            "hub_congestion_factor",
        ],
    )


def build_routes(hubs: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Create 48 Mumbai inter-hub corridors with distance, nominal transit, and bottleneck risk."""
    # Major mega-hubs (Bhiwandi, Kurla, Andheri, Turbhe) connect broadly; others connect regionally
    hub_ids = hubs["canonical_hub_id"].tolist()
    hub_map = hubs.set_index("canonical_hub_id")

    pairs = []
    # Guarantee every one of the 12 hubs has outbound corridors + mega-hub backbone
    for i, o in enumerate(hub_ids):
        for offset in (1, 3):
            d = hub_ids[(i + offset) % len(hub_ids)]
            if o != d and (o, d) not in pairs:
                pairs.append((o, d))
    mega = ["HUB01", "HUB02", "HUB03", "HUB11"]
    for o in mega:
        for d in hub_ids:
            if o != d and (o, d) not in pairs:
                pairs.append((o, d))
            if len(pairs) >= 48:
                break
        if len(pairs) >= 48:
            break
    pairs = pairs[:48]

    rows = []
    for idx, (o, d) in enumerate(pairs, start=1):
        lat1, lon1 = hub_map.loc[o, ["lat", "lon"]]
        lat2, lon2 = hub_map.loc[d, ["lat", "lon"]]
        # Approximate road distance in Mumbai (haversine * 1.45 detour factor)
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
        dist_km = float(np.clip(2 * 6371 * np.arcsin(np.sqrt(a)) * 1.45, 6.0, 75.0))
        nominal_hrs = float(np.round(1.2 + dist_km / 18.5 + rng.uniform(0.1, 0.6), 2))
        arterial_risk = float(np.round(rng.uniform(0.85, 1.35), 3))
        # Specific notorious Mumbai bottlenecks (Bhiwandi-Thane, Kurla-JVLR, South Mumbai peak)
        if o in ("HUB01", "HUB11") and d in ("HUB05", "HUB12", "HUB02"):
            arterial_risk = float(np.round(rng.uniform(1.30, 1.65), 3))
        rows.append((f"RT-{idx:03d}", o, d, round(dist_km, 2), nominal_hrs, arterial_risk))

    return pd.DataFrame(
        rows,
        columns=[
            "route_id",
            "origin_canonical_hub_id",
            "dest_canonical_hub_id",
            "distance_km",
            "nominal_transit_hrs",
            "route_arterial_risk",
        ],
    )


def build_vehicles(hubs: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Create 240 fleet and 3PL linehaul vehicles."""
    n_veh = 240
    hub_ids = hubs["canonical_hub_id"].tolist()
    v_types = rng.choice(["Tata_Ace_750", "Eicher_14ft_3500", "3PL_Van_1500", "EV_Cargo_1000"], size=n_veh, p=[0.30, 0.25, 0.30, 0.15])
    cap_map = {
        "Tata_Ace_750": 750.0,
        "Eicher_14ft_3500": 3500.0,
        "3PL_Van_1500": 1500.0,
        "EV_Cargo_1000": 1000.0,
    }
    caps = np.array([cap_map[t] for t in v_types])
    is_3pl = (v_types == "3PL_Van_1500").astype(int)
    age = np.round(rng.uniform(0.5, 9.5, size=n_veh), 1)
    driver_exp = np.round(rng.uniform(0.5, 14.0, size=n_veh), 1)
    reliability_penalty = np.round(0.03 * age - 0.015 * driver_exp + 0.18 * is_3pl + rng.normal(0, 0.08, size=n_veh), 3)

    # Inject realistic missingness for 3PL partner vehicle metadata
    age_missing = (is_3pl == 1) & (rng.random(n_veh) < 0.16)
    exp_missing = (is_3pl == 1) & (rng.random(n_veh) < 0.13)
    age_out = age.astype(object)
    exp_out = driver_exp.astype(object)
    age_out[age_missing] = np.nan
    exp_out[exp_missing] = np.nan

    return pd.DataFrame(
        {
            "vehicle_id": [f"VEH-{i:04d}" for i in range(1, n_veh + 1)],
            "vehicle_type": v_types,
            "is_3pl_partner": is_3pl,
            "vehicle_capacity_kg": caps,
            "home_canonical_hub_id": rng.choice(hub_ids, size=n_veh),
            "vehicle_age_yrs": pd.to_numeric(age_out, errors="coerce"),
            "driver_experience_yrs": pd.to_numeric(exp_out, errors="coerce"),
            "_veh_true_age": age,
            "_veh_true_exp": driver_exp,
            "_veh_penalty": reliability_penalty,
        }
    )


def format_in_timezone(ts_ist: pd.Series, tz_labels: np.ndarray) -> pd.Series:
    """Convert IST naive timestamps into string timestamps in the assigned local timezone."""
    # Offset relative to IST (+05:30)
    offset_hours = np.zeros(len(ts_ist), dtype=float)
    offset_hours[tz_labels == "UTC"] = -5.5
    offset_hours[tz_labels == "Asia/Singapore"] = +2.5
    offset_hours[tz_labels == "Asia/Dubai"] = -1.5
    shifted = ts_ist + pd.to_timedelta(offset_hours, unit="h")
    return shifted.dt.strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("Building reference tables (12 hubs, 48 routes, 240 vehicles)...")
    hubs = build_hubs()
    routes = build_routes(hubs, rng)
    vehicles = build_vehicles(hubs, rng)

    # Daily Mumbai weather & network volume profile (May 1 - Oct 31, 2025: Monsoon -> Festive Peak)
    dates = pd.date_range("2025-05-01", "2025-10-31", freq="D")
    n_days = len(dates)
    day_idx = np.arange(n_days)
    dow = dates.day_of_week.values
    weekday_mult = np.where(dow == 6, 0.78, np.where(dow == 0, 1.16, 1.0))
    trend_mult = 1.0 + 0.08 * (day_idx / n_days)
    sale_spike = np.where((dates >= "2025-07-12") & (dates <= "2025-07-17"), 1.24, 1.0)
    sale_spike = np.where((dates >= "2025-09-12") & (dates <= "2025-09-16"), 1.18, sale_spike)
    sale_spike = np.where((dates >= "2025-10-01") & (dates <= "2025-10-31"), 1.18, sale_spike)
    daily_weights = weekday_mult * trend_mult * sale_spike
    daily_weights = daily_weights / daily_weights.sum()

    # Rainfall mm/day: Mumbai monsoon Jun-Sep + lingering Oct showers (full support across splits!)
    month = dates.month.values
    rain_base = np.where(
        month == 5, 8.0,
        np.where((month >= 6) & (month <= 8), 16.0,
        np.where(month == 9, 13.0, 11.5))
    )
    daily_rain_true = np.round(np.maximum(0.0, rain_base + rng.exponential(scale=rain_base * 0.50)), 1)
    daily_rain_true = np.where((month == 5) & (rng.random(n_days) < 0.35), 0.0, daily_rain_true)
    daily_rain_true = np.where((month == 10) & (rng.random(n_days) < 0.18), 0.0, daily_rain_true)
    rain_missing_days = rng.random(n_days) < 0.018
    daily_rain_obs = daily_rain_true.copy().astype(object)
    daily_rain_obs[rain_missing_days] = np.nan

    weather_df = pd.DataFrame({
        "date": dates.date,
        "daily_rainfall_mm": pd.to_numeric(daily_rain_obs, errors="coerce"),
        "_true_rain_mm": daily_rain_true,
    })

    # Sample shipment dates & hourly pickup timestamps (IST)
    print(f"Generating {N_SHIPMENTS:,} shipments...")
    ship_day_indices = rng.choice(n_days, size=N_SHIPMENTS, p=daily_weights)
    ship_dates = dates[ship_day_indices]
    # Hour of pickup: bimodal morning/evening e-commerce pickup wave
    hour_probs = np.array([
        0.005, 0.003, 0.002, 0.002, 0.004, 0.010,
        0.025, 0.045, 0.065, 0.080, 0.085, 0.080,
        0.070, 0.065, 0.070, 0.075, 0.080, 0.085,
        0.075, 0.055, 0.035, 0.025, 0.012, 0.007,
    ])
    hour_probs = hour_probs / hour_probs.sum()
    pickup_hours = rng.choice(24, size=N_SHIPMENTS, p=hour_probs)
    pickup_mins = rng.integers(0, 60, size=N_SHIPMENTS)
    pickup_secs = rng.integers(0, 60, size=N_SHIPMENTS)
    pickup_ts_ist = (
        ship_dates
        + pd.to_timedelta(pickup_hours, unit="h")
        + pd.to_timedelta(pickup_mins, unit="m")
        + pd.to_timedelta(pickup_secs, unit="s")
    )

    # Sort chronologically by pickup time so shipment IDs & sequential lags are clean
    order = np.argsort(pickup_ts_ist.values)
    pickup_ts_ist = pd.Series(pickup_ts_ist.values[order]).reset_index(drop=True)

    # Assign routes weighted toward mega-hubs (especially HUB01 Bhiwandi & HUB11 Kurla)
    route_origins = routes["origin_canonical_hub_id"].values
    route_weights = np.where(
        route_origins == "HUB01", 2.4,
        np.where(route_origins == "HUB11", 1.8,
        np.where(route_origins == "HUB02", 1.6,
        np.where(route_origins == "HUB03", 1.5, 0.7)))
    )
    route_weights = route_weights / route_weights.sum()
    route_idx = rng.choice(len(routes), size=N_SHIPMENTS, p=route_weights)
    ship_routes = routes.iloc[route_idx].reset_index(drop=True)

    # Assign vehicles matching origin hub preference
    veh_ids_arr = vehicles["vehicle_id"].values
    veh_idx = rng.integers(0, len(vehicles), size=N_SHIPMENTS)
    ship_veh = vehicles.iloc[veh_idx].reset_index(drop=True)

    # Sellers (450 high-cardinality sellers, Zipf-like volume + seller risk)
    n_sellers = 450
    seller_ids = np.array([f"SEL-{i:04d}" for i in range(1, n_sellers + 1)])
    seller_probs = 1.0 / (np.arange(1, n_sellers + 1) ** 0.78)
    seller_probs /= seller_probs.sum()
    seller_true_delay_bias = rng.normal(0.0, 0.28, size=n_sellers)
    # 25 chronic problem sellers
    seller_true_delay_bias[:25] += rng.uniform(0.55, 1.15, size=25)
    sel_choice = rng.choice(n_sellers, size=N_SHIPMENTS, p=seller_probs)
    ship_seller_id = seller_ids[sel_choice]
    ship_seller_bias = seller_true_delay_bias[sel_choice]

    # Pincodes (120 Mumbai MMR pin codes mapped roughly to regions)
    n_pincodes = 120
    pincode_pool = np.array([str(400001 + i) for i in range(95)] + [str(400601 + i) for i in range(25)])
    pincode_risk = rng.normal(0.0, 0.22, size=n_pincodes)
    pin_choice = rng.integers(0, n_pincodes, size=N_SHIPMENTS)
    ship_pincode = pincode_pool[pin_choice]
    ship_pin_risk = pincode_risk[pin_choice]

    # Customer tier & package properties
    tiers = np.array(["Express_Prime", "Standard", "COD_Economy", "B2B_Marketplace"])
    ship_tier = rng.choice(tiers, size=N_SHIPMENTS, p=[0.22, 0.45, 0.23, 0.10])
    tier_sla_mult = np.where(
        ship_tier == "Express_Prime", 0.72,
        np.where(ship_tier == "Standard", 1.00,
        np.where(ship_tier == "COD_Economy", 1.18, 0.90))
    )
    weight_true = np.round(np.clip(rng.lognormal(mean=0.75, sigma=0.85, size=N_SHIPMENTS), 0.2, 48.0), 2)
    weight_missing_mask = rng.random(N_SHIPMENTS) < 0.036
    weight_obs = weight_true.astype(object)
    weight_obs[weight_missing_mask] = np.nan

    is_cod = ((ship_tier == "COD_Economy") | ((ship_tier == "Standard") & (rng.random(N_SHIPMENTS) < 0.35))).astype(int)
    declared_value_inr = np.round(np.clip(rng.lognormal(mean=7.1, sigma=0.75, size=N_SHIPMENTS), 199, 75000), 0)

    # Merge hub metadata & weather
    hub_meta = hubs.set_index("canonical_hub_id")
    orig_cap = hub_meta.loc[ship_routes["origin_canonical_hub_id"], "daily_capacity"].values
    orig_cong_fac = hub_meta.loc[ship_routes["origin_canonical_hub_id"], "hub_congestion_factor"].values
    dest_region = hub_meta.loc[ship_routes["dest_canonical_hub_id"], "region"].values
    dest_cong_fac = hub_meta.loc[ship_routes["dest_canonical_hub_id"], "hub_congestion_factor"].values

    ship_date_key = pd.Series(pickup_ts_ist.dt.date.values)
    rain_lookup = weather_df.set_index("date")
    ship_rain_true = rain_lookup.loc[ship_date_key, "_true_rain_mm"].values
    ship_rain_obs = rain_lookup.loc[ship_date_key, "daily_rainfall_mm"].values

    # Compute true rolling 24h hub volume per shipment (causal past congestion!)
    print("Computing causal hub congestion & realistic transit durations...")
    tmp = pd.DataFrame({
        "ts": pickup_ts_ist,
        "origin_hub": ship_routes["origin_canonical_hub_id"].values,
        "dest_hub": ship_routes["dest_canonical_hub_id"].values,
    })
    tmp["date_hour"] = tmp["ts"].dt.floor("h")
    # Approximate rolling 24h hub load cleanly via hourly counts
    hourly_orig = tmp.groupby(["origin_hub", "date_hour"]).size().unstack(level=0, fill_value=0)
    full_hours = pd.date_range("2025-05-01 00:00:00", "2025-10-31 23:00:00", freq="h")
    hourly_orig = hourly_orig.reindex(full_hours, fill_value=0)
    roll24_orig = hourly_orig.rolling(24, min_periods=1).sum().shift(1).fillna(150.0)
    # Lookup exact prior 24h load for each shipment
    hour_idx = roll24_orig.index.get_indexer(tmp["date_hour"].values)
    col_idx = roll24_orig.columns.get_indexer(tmp["origin_hub"].values)
    true_orig_load_24h = roll24_orig.to_numpy()[hour_idx, col_idx]
    true_load_ratio = true_orig_load_24h / orig_cap

    # Promised SLA hours (calibrated for ~23% realistic late delivery rate across Mumbai)
    promised_sla_hrs = np.round(
        np.clip(
            (ship_routes["nominal_transit_hrs"].values * 2.35 + 6.8) * tier_sla_mult + rng.uniform(-0.8, 1.2, size=N_SHIPMENTS),
            6.5,
            38.0,
        ),
        2,
    )
    promised_delivery_ts_ist = pickup_ts_ist + pd.to_timedelta(promised_sla_hrs, unit="h")

    # Simulate physical leg durations (in hours):
    # Leg 1 (PRE-CUTOFF): Pickup -> Origin Hub In -> Origin Sort Out (Observable at prediction time!)
    pickup_hour_ist = pickup_ts_ist.dt.hour.values
    is_peak_hr = ((pickup_hour_ist >= 17) & (pickup_hour_ist <= 21)).astype(float)

    pickup_to_orig_in_hrs = np.clip(
        0.55 + 0.25 * is_peak_hr + 0.012 * ship_rain_true + 0.20 * ship_seller_bias + rng.exponential(0.35, size=N_SHIPMENTS),
        0.15,
        6.5,
    )
    origin_in_ts_ist = pickup_ts_ist + pd.to_timedelta(pickup_to_orig_in_hrs, unit="h")

    # Origin hub sortation dwell depends nonlinearly on hub load/capacity ratio & missing weight manual check
    orig_dwell_hrs = np.clip(
        0.65 * orig_cong_fac
        + 2.40 * np.maximum(0.0, true_load_ratio - 0.85) ** 1.65
        + 0.65 * weight_missing_mask.astype(float)
        + 0.30 * is_peak_hr
        + rng.gamma(shape=1.8, scale=0.30, size=N_SHIPMENTS),
        0.25,
        14.0,
    )
    origin_sort_out_ts_ist = origin_in_ts_ist + pd.to_timedelta(orig_dwell_hrs, unit="h")

    # Leg 2 (POST-CUTOFF): Linehaul Dispatch -> Dest Hub In -> Last-Mile OFD -> Delivery
    linehaul_dispatch_ts_ist = origin_sort_out_ts_ist + pd.to_timedelta(rng.uniform(0.10, 0.55, size=N_SHIPMENTS), unit="h")

    # Nonlinear interactions: congestion cliff (>0.95 load) & heavy-rain x peak-hour gridlock
    weight_cap_ratio = weight_true / ship_veh["vehicle_capacity_kg"].values
    heavy_rain_peak = ((ship_rain_true > 18.0) & (is_peak_hr == 1.0)).astype(float)
    linehaul_hrs = np.clip(
        ship_routes["nominal_transit_hrs"].values * ship_routes["route_arterial_risk"].values
        + 1.60 * np.maximum(0.0, true_load_ratio - 0.90) ** 1.5
        + 0.025 * ship_rain_true
        + 1.65 * heavy_rain_peak
        + 0.45 * is_peak_hr
        + 0.55 * ship_veh["_veh_penalty"].values
        + 5.0 * weight_cap_ratio
        + rng.normal(0.0, 0.72, size=N_SHIPMENTS),
        0.5,
        24.0,
    )
    dest_in_ts_ist = linehaul_dispatch_ts_ist + pd.to_timedelta(linehaul_hrs, unit="h")

    dest_dwell_hrs = np.clip(
        0.65 * dest_cong_fac
        + 0.015 * ship_rain_true
        + 0.25 * (ship_tier == "Express_Prime").astype(float) * (-0.3)
        + 0.35 * is_cod
        + rng.gamma(shape=1.8, scale=0.45, size=N_SHIPMENTS),
        0.20,
        10.0,
    )
    ofd_ts_ist = dest_in_ts_ist + pd.to_timedelta(dest_dwell_hrs, unit="h")

    # Last mile delivery time + occasional failed attempt (+3-8 hrs)
    ofd_fail_prob = np.clip(0.04 + 0.04 * is_cod + 0.002 * ship_rain_true + 0.03 * np.maximum(0, ship_pin_risk), 0.02, 0.28)
    ofd_attempts = 1 + (rng.random(N_SHIPMENTS) < ofd_fail_prob).astype(int)
    last_mile_hrs = np.clip(
        0.95 + 0.65 * ship_pin_risk + 0.015 * ship_rain_true + 2.8 * (ofd_attempts - 1) + rng.exponential(0.55, size=N_SHIPMENTS),
        0.25,
        16.0,
    )
    actual_delivery_ts_ist = ofd_ts_ist + pd.to_timedelta(last_mile_hrs, unit="h")

    # True ground-truth target: Late if actual_delivery_ts_ist > promised_delivery_ts_ist
    delivery_delay_hrs = (actual_delivery_ts_ist - promised_delivery_ts_ist).dt.total_seconds().values / 3600.0
    is_late = (delivery_delay_hrs > 0.0).astype(int)
    print(f"True late delivery rate: {is_late.mean():.3%}")

    # Inject post-2025-08-01 hub rename in RAW codes/names!
    reorg_mask = (pickup_ts_ist >= "2025-08-01").values
    orig_legacy = hub_meta.loc[ship_routes["origin_canonical_hub_id"], "legacy_hub_code"].values
    orig_new = hub_meta.loc[ship_routes["origin_canonical_hub_id"], "new_hub_code"].values
    dest_legacy = hub_meta.loc[ship_routes["dest_canonical_hub_id"], "legacy_hub_code"].values
    dest_new = hub_meta.loc[ship_routes["dest_canonical_hub_id"], "new_hub_code"].values

    raw_origin_hub_code = np.where(reorg_mask, orig_new, orig_legacy)
    raw_dest_hub_code = np.where(reorg_mask, dest_new, dest_legacy)

    # Inject mixed timezones (~86% IST, ~8% UTC, ~4% SGT, ~2% GST)
    tz_choices = np.array(["Asia/Kolkata", "UTC", "Asia/Singapore", "Asia/Dubai"])
    ship_tz = rng.choice(tz_choices, size=N_SHIPMENTS, p=[0.86, 0.08, 0.04, 0.02])

    pickup_ts_raw = format_in_timezone(pickup_ts_ist, ship_tz)
    promised_ts_raw = format_in_timezone(promised_delivery_ts_ist, ship_tz)
    actual_ts_raw = format_in_timezone(actual_delivery_ts_ist, ship_tz)

    # Delay reason code (POST-CUTOFF leakage column)
    delay_reasons = np.where(
        is_late == 0,
        "ON_TIME",
        np.where(
            orig_dwell_hrs > 2.8,
            "ORIGIN_SORT_BACKLOG",
            np.where(linehaul_hrs > ship_routes["nominal_transit_hrs"].values * 1.45, "LINEHAUL_TRAFFIC_WEATHER", "LAST_MILE_RESCHEDULE"),
        ),
    )

    shipment_ids = np.array([f"SHP-{i:07d}" for i in range(1, N_SHIPMENTS + 1)])

    shipments_df = pd.DataFrame({
        "shipment_id": shipment_ids,
        "pickup_created_ts_raw": pickup_ts_raw,
        "promised_delivery_ts_raw": promised_ts_raw,
        "actual_delivery_ts_raw": actual_ts_raw,
        "source_timezone": ship_tz,
        "origin_hub_code_raw": raw_origin_hub_code,
        "dest_hub_code_raw": raw_dest_hub_code,
        "route_id": ship_routes["route_id"].values,
        "vehicle_id": ship_veh["vehicle_id"].values,
        "seller_id": ship_seller_id,
        "dest_pincode": ship_pincode,
        "customer_tier": ship_tier,
        "is_cod": is_cod,
        "package_weight_kg": pd.to_numeric(weight_obs, errors="coerce"),
        "declared_value_inr": declared_value_inr,
        "daily_rainfall_mm": ship_rain_obs,
        # Post-cutoff leakage columns explicitly included for auditing/removal
        "linehaul_actual_hrs": np.round(linehaul_hrs, 3),
        "dest_hub_dwell_hrs": np.round(dest_dwell_hrs, 3),
        "last_mile_ofd_attempts": ofd_attempts,
        "delay_reason_code": delay_reasons,
        "delivery_delay_hrs": np.round(delivery_delay_hrs, 3),
        "is_late": is_late,
    })

    # Build 1,500,000 Scan Event Rows (5 scans per shipment:
    # 1: PICKUP_CREATED, 2: ORIGIN_HUB_IN, 3: ORIGIN_SORT_OUT (CUTOFF), 4: DEST_HUB_IN, 5: DELIVERED)
    print("Building 1,500,000 warehouse/vehicle scan records with out-of-order & timezone quirks...")
    event_types = [
        ("PICKUP_CREATED", pickup_ts_ist, raw_origin_hub_code),
        ("ORIGIN_HUB_IN", origin_in_ts_ist, raw_origin_hub_code),
        ("ORIGIN_SORT_OUT", origin_sort_out_ts_ist, raw_origin_hub_code),
        ("DEST_HUB_IN", dest_in_ts_ist, raw_dest_hub_code),
        ("DELIVERED", actual_delivery_ts_ist, raw_dest_hub_code),
    ]

    scan_chunks = []
    for seq_num, (ev_type, ev_ts_ist, ev_hub_raw) in enumerate(event_types, start=1):
        # Simulate scanner clock skew on ~3% of ORIGIN_HUB_IN / ORIGIN_SORT_OUT events
        skew_mins = np.zeros(N_SHIPMENTS)
        if ev_type in ("ORIGIN_HUB_IN", "ORIGIN_SORT_OUT"):
            skew_mask = rng.random(N_SHIPMENTS) < 0.035
            skew_mins[skew_mask] = rng.uniform(-75.0, -15.0, size=skew_mask.sum())

        event_ts_skewed_ist = ev_ts_ist + pd.to_timedelta(skew_mins, unit="m")
        # Simulate batch sync lag on scan_recorded_at (~7% out-of-order delayed sync up to 8 hours)
        sync_delay_mins = rng.uniform(0.1, 3.0, size=N_SHIPMENTS)
        ooo_mask = rng.random(N_SHIPMENTS) < 0.07
        sync_delay_mins[ooo_mask] = rng.uniform(90.0, 480.0, size=ooo_mask.sum())
        recorded_at_ist = ev_ts_ist + pd.to_timedelta(sync_delay_mins, unit="m")

        chunk = pd.DataFrame({
            "shipment_id": shipment_ids,
            "scan_type": ev_type,
            "hub_code_raw": ev_hub_raw,
            "vehicle_id": ship_veh["vehicle_id"].values,
            "event_ts_raw": format_in_timezone(event_ts_skewed_ist, ship_tz),
            "scan_recorded_at_raw": format_in_timezone(recorded_at_ist, ship_tz),
            "source_timezone": ship_tz,
            "scanner_offline_sync_flag": ooo_mask.astype(np.int8),
            "declared_stage_order": np.full(N_SHIPMENTS, seq_num, dtype=np.int8),
        })
        scan_chunks.append(chunk)

    scans_df = pd.concat(scan_chunks, ignore_index=True)
    # Shuffle scan rows by scan_recorded_at_raw so file order itself is realistically out-of-order!
    shuffle_perm = rng.permutation(len(scans_df))
    scans_df = scans_df.iloc[shuffle_perm].reset_index(drop=True)
    scans_df.insert(0, "scan_id", [f"SCN-{i:08d}" for i in range(1, len(scans_df) + 1)])

    # Save reference tables cleanly (drop internal _ simulation columns from vehicles)
    vehicles_clean = vehicles.drop(columns=["_veh_true_age", "_veh_true_exp", "_veh_penalty"])

    hubs.to_parquet(DATA_DIR / "hubs.parquet", index=False)
    routes.to_parquet(DATA_DIR / "routes.parquet", index=False)
    vehicles_clean.to_parquet(DATA_DIR / "vehicles.parquet", index=False)
    shipments_df.to_parquet(DATA_DIR / "shipments.parquet", index=False)
    scans_df.to_parquet(DATA_DIR / "scan_events.parquet", index=False)

    print("Saved datasets to data/:")
    print(f"  hubs.parquet        : {len(hubs):,} rows")
    print(f"  routes.parquet      : {len(routes):,} rows")
    print(f"  vehicles.parquet    : {len(vehicles_clean):,} rows")
    print(f"  shipments.parquet   : {len(shipments_df):,} rows")
    print(f"  scan_events.parquet : {len(scans_df):,} rows")


if __name__ == "__main__":
    main()
