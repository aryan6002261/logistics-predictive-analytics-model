# Mumbai E-Commerce Courier Network — Late Delivery Predictive Analytics

Early prediction and operational root-cause analysis of late shipment deliveries across a 12-hub Mumbai e-commerce courier network (~300,000 shipments and 1,500,000 warehouse/vehicle scan records, May–October 2025).

Predictions are generated at the **Origin Hub Sort-Out (`ORIGIN_SORT_OUT`) cutoff**—prior to linehaul dispatch—so operations teams can intervene proactively via express bypass vans, priority sortation lanes, or proactive customer delivery-slot notifications.

---

## Key Results Summary

| Metric / Criterion | Baseline (Ops Rule) | Tuned LightGBM (Calibrated) | Outcome |
| :--- | :---: | :---: | :--- |
| **Test Recall @ 70% Precision** | 32.8% | **82.6%** (95% CI: `[81.7%, 83.6%]`) | **+151.8%** lift (Target: ≥ +15%) |
| **Test PR-AUC (Average Precision)** | 0.6178 | **0.8560** (95% CI: `[0.8519, 0.8606]`) | **+38.5%** lift (Target: ≥ +15%) |
| **Test ROC-AUC** | 0.8393 | **0.9415** | Strong discrimination across regions |
| **Val → Test Drift** | — | **2.90%** PR-AUC / **4.22%** Recall@P70 | Within **≤ 5.0%** target |
| **Test Net Business Savings** | ₹9.91 Lakhs | **₹19.00 Lakhs** | ~2× net savings (`₹185/TP − ₹75/FP`) |
| **Calibration (Test Brier / ECE)** | 0.1259 / — | **0.0752 / 0.0109** | Well-calibrated (`IsotonicRegression`) |

---

## Repository Structure

```text
.
├── Mumbai_Courier_Late_Delivery_Analytics.ipynb   # Executed end-to-end analysis notebook (39 cells)
├── Mumbai_Logistics_Late_Delivery_Findings.pptx   # 8-slide executive findings presentation
├── MODEL_CARD.md                                  # Model governance, fairness & error audit card
├── README.md                                      # Project overview and reproduction guide
├── requirements.txt                               # Pinned Python dependencies
├── data/
│   ├── hubs.parquet                               # 12 Mumbai hubs (with Aug-1 rename mapping)
│   ├── routes.parquet                             # 48 inter-hub corridors & nominal transit times
│   ├── vehicles.parquet                           # 240 fleet & 3PL vehicles
│   ├── shipments.parquet                          # 300,000 shipments (25.44% overall late rate)
│   └── scan_events.parquet                        # 1,500,000 scan records (out-of-order & multi-TZ)
├── models/
│   ├── late_delivery_lgbm_calibrated.joblib       # Tuned LightGBM + Isotonic calibrator bundle
│   └── metrics_summary.json                       # Verified CV, Test, SHAP, fairness & case-study metrics
├── reports/figures/                               # 8 high-DPI analytical charts embedded in deck
└── src/
    ├── generate_data.py                           # Reproducible 1.5M-row courier dataset generator
    ├── build_notebook.py                          # Programmatic notebook builder & executor
    └── build_deck.py                              # Generates the 8-slide PowerPoint findings deck
```

---

## Data Challenges & Engineering Solutions

1. **Mixed Timezones (`14%` Non-IST):** Raw logs mix `Asia/Kolkata` (86%), `UTC` (8%), `Asia/Singapore` (4%), and `Asia/Dubai` (2%). All timestamps are normalized to `Asia/Kolkata` (IST) before SLA evaluation, preventing **3.25%** label corruption across mixed streams.
2. **Mid-Stream Network Restructuring (`2025-08-01`):** Four hubs (`HUB01`, `HUB03`, `HUB05`, `HUB08`) changed codes/names mid-period. Mapping 16 raw hub codes into 12 canonical hub IDs preserves continuous lag and rolling congestion histories.
3. **Out-of-Order & Clock-Skewed Scans (`1.5M` Events):** `7.00%` of scan records arrive via delayed offline handheld syncs (`scan_recorded_at` up to +8h late) and ~3.5% contain origin clock-skew inversions. Events are reconstructed by physical stage order (`PICKUP_CREATED` → `ORIGIN_HUB_IN` → `ORIGIN_SORT_OUT`) with monotonic clamping.
4. **Strict Zero-Leakage Cutoff:** All post-cutoff fields (`actual_delivery_ts_ist`, `true_transit_hrs`, `delivery_delay_hrs`, `linehaul_actual_hrs`, `dest_hub_dwell_hrs`, `last_mile_ofd_attempts`, `delay_reason_code`, `DEST_HUB_IN`, `DELIVERED`) are quarantined before splitting.

---

## Modeling, Explainability & Action Plan

- **Chronological Splits:** Train (`May 1 – Aug 20`, 174,403 rows), Validation (`Aug 21 – Sep 25`, 58,590 rows), Test (`Sep 26 – Oct 31`, 67,007 rows).
- **Models Compared (4-Fold `TimeSeriesSplit` CV + Validation/Test):**
  - `Baseline (Ops Rule)` → `Logistic Regression` → `Random Forest` → **`LightGBM (Tuned)`** (selected & calibrated).
- **Top 5 Global Drivers (TreeSHAP):**
  1. `remaining_sla_after_sort_hrs` (`1.433`)
  2. `daily_rainfall_mm` (`0.800` — nonlinear surge above `18 mm/day`)
  3. `sort_out_hour_ist` (`0.414` — evening `18:00–23:00 IST` dispatch cliff)
  4. `sla_buffer_ratio` (`0.407`)
  5. `route_id_te` (`0.316`)
- **Priority Remediation Targets:**
  - **Hubs:** **`HUB01` (Bhiwandi North Gateway)** drives **51.8%** of Test late deliveries (`1.51×` capacity, `2.77h` avg dwell), and **`HUB02` (Andheri East Hub)** drives **26.2%** (`1.28×` capacity).
  - **Corridors:** `RT-001` (`Bhiwandi → Andheri`, `45.7%` late) and `RT-026` (`Bhiwandi → South Mumbai Parel`, `38.6%` late).
- **Stretch Fairness & Error Analysis:** Consistent discrimination across all 6 Mumbai regions (`ROC-AUC 0.933–0.957`); detailed postmortem on false negative **`SHP-0258626`** (predicted `0.47%` risk at origin sort-out due to a generous `4.21×` SLA buffer, delayed `+1.20h` by post-cutoff weather linehaul, `3.24h` dest dwell, and `2` OFD attempts) motivates adding a Stage-2 `DEST_HUB_IN` rescoring checkpoint.

---

## Reproducing Locally

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt

# 2. Generate the 1.5M-row dataset (data/*.parquet)
.venv\Scripts\python.exe src\generate_data.py

# 3. Build & execute the full ML notebook, figures, and model artifacts
.venv\Scripts\python.exe src\build_notebook.py

# 4. Generate the 8-slide PowerPoint findings deck
.venv\Scripts\python.exe src\build_deck.py
```
