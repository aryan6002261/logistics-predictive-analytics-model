# Model Card — Mumbai E-Commerce Courier Early Late-Delivery Predictor (`late_delivery_lgbm_calibrated`)

## 1. Model Details
- **Model Name:** `late_delivery_lgbm_calibrated` (Tuned LightGBM Classifier + Isotonic Recalibrator)
- **Version:** `1.0.0` (Trained on `May 1 – Aug 20, 2025`; Calibrated on `Aug 21 – Sep 25, 2025`; Evaluated on `Sep 26 – Oct 31, 2025`)
- **Artifact File:** `models/late_delivery_lgbm_calibrated.joblib`
- **Task:** Binary classification — predict probability $P(\text{actual\_delivery\_ts\_ist} > \text{promised\_delivery\_ts\_ist})$ at the **Origin Hub Sort-Out (`ORIGIN_SORT_OUT`) cutoff** prior to linehaul dispatch.
- **Model Architecture & Best Hyperparameters:** `lightgbm.LGBMClassifier` (`n_estimators=500`, `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=70`, `subsample=0.85`, `colsample_bytree=0.95`, `reg_alpha=0.5`, `reg_lambda=0.5`) wrapped with a validation-fit `sklearn.isotonic.IsotonicRegression` calibrator.
- **Inference Latency:** ~218 ms per 10,000 shipments on CPU (suitable for real-time scan-triggered scoring at origin sortation).

## 2. Intended Use & Scope
- **Primary Intended Users:** Mumbai Hub Operations Leads, Linehaul Dispatch Planners, and Proactive Customer Experience teams.
- **Decision Support Action:** Trigger early intervention (express bypass van allocation, priority sortation lane, or proactive customer delivery-slot alert) when calibrated risk $\ge 0.25$ (operating point tuned to maintain $\ge 70\%$ Precision on Validation).
- **Business Cost Framing:**
  - Proactive intervention cost: **₹75** per flagged shipment.
  - Prevented late-delivery loss (SLA penalty + churn + COD RTO reduction, ~65% of ₹400 full cost): **₹260 gross / ₹185 net savings per True Positive**.
- **Out-of-Scope Uses:**
  - Do **not** use for automated driver disciplinary actions or punitive seller penalties without human audit.
  - Do **not** apply directly to non-Mumbai intercity air/surface lanes without retraining on intercity transit regimes.

## 3. Training Data, Hygiene & Leakage Prevention
- **Source Volume:** 300,000 shipments and 1,500,000 warehouse/vehicle scan records across **12 Mumbai hubs**, **48 corridors**, **240 vehicles**, **450 sellers**, and **120 destination pin codes** (`May 1 – Oct 31, 2025`; overall late rate **25.44%**).
- **Chronological Splits:**
  - **Train:** `May 1 – Aug 20, 2025` — `174,403` shipments (`26.17%` late)
  - **Validation:** `Aug 21 – Sep 25, 2025` — `58,590` shipments (`26.51%` late)
  - **Test:** `Sep 26 – Oct 31, 2025` — `67,007` shipments (`22.62%` late)
- **Data Hygiene Fixes Applied:**
  1. **Timezone Normalization:** Normalized `UTC` (8.0%), `Asia/Singapore` (4.0%), and `Asia/Dubai` (2.0%) timestamps to `Asia/Kolkata` (IST), preventing ~3.25% corrupted SLA labels across mixed streams.
  2. **Network Rename Canonicalization:** Unified 16 raw hub codes (resulting from the `2025-08-01` renames of `HUB01`, `HUB03`, `HUB05`, `HUB08`) into 12 canonical hub IDs.
  3. **Out-of-Order Scan Reconstruction:** Ordered 1.5M scan events by physical stage sequence rather than `scan_recorded_at` (7.0% delayed offline syncs) and clamped clock-skewed scan inversions monotonically.
- **Strict Leakage Quarantine:** Excluded all post-cutoff fields (`actual_delivery_ts_ist`, `true_transit_hrs`, `delivery_delay_hrs`, `linehaul_actual_hrs`, `dest_hub_dwell_hrs`, `last_mile_ofd_attempts`, `delay_reason_code`, and `DEST_HUB_IN`/`DELIVERED` scans). All lag/rolling features use causal `.shift(1)` / `.shift(2)` windows; target encodings (`seller_id_te`, `dest_pincode_te`, `route_id_te`) were fit strictly out-of-fold on Train.

## 4. Quantitative Performance & Success Criteria Verification

| Model | Val Recall@P70 | Test Recall@P70 | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test Brier | Test Net Savings (₹L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Ops Rule) | 0.4164 | 0.3282 | 0.6476 | 0.6178 | 0.8393 | 0.1259 | ₹9.91L |
| Logistic Regression | 0.8145 | 0.8089 | 0.8564 | 0.8483 | 0.9379 | 0.0783 | ₹18.68L |
| Random Forest | 0.8297 | 0.7992 | 0.8556 | 0.8413 | 0.9335 | 0.0831 | ₹18.32L |
| **LightGBM (Tuned)** | **0.8628** | **0.8264** | **0.8815** | **0.8560** | **0.9415** | **0.0752** | **₹19.00L** |

- **Success Criterion 1 (Beat Baseline ≥ 15%):** Passed — **+38.55%** lift on Test PR-AUC and **+151.82%** lift on Test Recall@P70.
- **Success Criterion 2 (Val-to-Test Drift ≤ 5%):** Passed — PR-AUC drift is **2.90%** and Recall@P70 drift is **4.22%** (`Test Bootstrap 95% CI`: PR-AUC `[0.8519, 0.8606]`, Recall@P70 `[0.8173, 0.8359]`).
- **Calibration Quality:** Test Brier Score `0.0752`, Expected Calibration Error (ECE) `0.0109` after isotonic recalibration.

## 5. Top Explainable Drivers (TreeSHAP)
1. `remaining_sla_after_sort_hrs` (mean |SHAP| = `1.433`) — Remaining SLA hours once origin sort completes.
2. `daily_rainfall_mm` (`0.800`) — Monsoon rainfall intensity with sharp nonlinear jump above `18 mm/day`.
3. `sort_out_hour_ist` (`0.414`) — Evening rush-hour dispatch (`18:00–23:00 IST`) risk surge.
4. `sla_buffer_ratio` (`0.407`) — Ratio of promised SLA to nominal corridor transit time.
5. `route_id_te` (`0.316`) — Historical corridor reliability (e.g., Bhiwandi→Andheri, Bhiwandi→Parel).

## 6. Fairness, Stability & Subgroup Audit (Test Set)

### By Mumbai Destination Region (at Global Calibrated Threshold `0.25`)
| Region | Count | Late Rate | ROC-AUC | PR-AUC | Recall@Thr | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Central Suburbs | 11,642 | 22.3% | 0.9346 | 0.8275 | 83.3% | 0.0134 |
| Navi Mumbai | 10,972 | 23.1% | 0.9442 | 0.8604 | 86.1% | 0.0082 |
| Outer MMR | 6,492 | 16.3% | 0.9569 | 0.8386 | 84.5% | 0.0087 |
| South Mumbai | 12,191 | 22.5% | 0.9486 | 0.8659 | 85.3% | 0.0101 |
| Thane-Bhiwandi | 9,473 | 19.3% | 0.9381 | 0.8117 | 82.2% | 0.0095 |
| Western Suburbs | 16,237 | 27.0% | 0.9329 | 0.8656 | 85.3% | 0.0161 |

### By Customer Tier
| Tier | Count | Late Rate | ROC-AUC | PR-AUC | Precision@Thr | Recall@Thr | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Express_Prime | 14,667 | 67.6% | 0.8914 | 0.9417 | 77.9% | 96.4% | 0.0206 |
| B2B_Marketplace | 6,808 | 23.9% | 0.8744 | 0.6943 | 55.9% | 78.3% | 0.0131 |
| Standard | 29,990 | 11.0% | 0.8722 | 0.5098 | 44.0% | 58.4% | 0.0131 |
| COD_Economy | 15,542 | 2.1% | 0.9030 | 0.2513 | 38.3% | 26.9% | 0.0047 |

- **Fairness Observation:** Discrimination across regions is highly uniform (`ROC-AUC 0.933–0.957`). Across customer tiers, `COD_Economy` has a `2.1%` base late rate (longer promised SLAs), resulting in lower precision (`38.3%`) at a single global threshold (`0.25`). Production deployment should apply **tier-specific intervention thresholds** if ops capacity is constrained.

## 7. Known Limitations & Wrong Prediction Case Study
- **Cutoff Blind Spot (`SHP-0258626`):** `RT-039` (`Andheri East Hub → Panvel Gateway`, `Standard`, non-COD) received a calibrated prediction of `P(Late) = 0.0047` because it cleared origin sort in `1.78h` with `13.29h` of remaining SLA (`sla_buffer_ratio = 4.21`). However, it arrived **1.20 hours late** due to *post-cutoff* shocks: `6.74h` weather-delayed linehaul (vs `3.81h` nominal), `3.24h` destination hub dwell, and **2 failed-doorstep OFD attempts**.
- **Mitigation:** Pair Stage-1 (`ORIGIN_SORT_OUT`) scoring with a **Stage-2 (`DEST_HUB_IN`) rescoring model** to capture linehaul and last-mile anomalies as soon as parcels reach destination hubs.
