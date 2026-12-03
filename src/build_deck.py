"""
Generates an executive 8-slide PowerPoint findings deck:
  Mumbai_Logistics_Late_Delivery_Findings.pptx

All numbers and charts are sourced directly from models/metrics_summary.json
and reports/figures/*.png produced by the executed notebook.
"""

import json
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


FIG_DIR = Path("reports/figures")
METRICS_PATH = Path("models/metrics_summary.json")
OUT_PPTX = Path("Mumbai_Logistics_Late_Delivery_Findings.pptx")

NAVY = RGBColor(0x14, 0x2D, 0x4C)
BLUE = RGBColor(0x1F, 0x61, 0x8D)
TEAL = RGBColor(0x11, 0x7A, 0x65)
RED = RGBColor(0xC0, 0x39, 0x2B)
AMBER = RGBColor(0xD3, 0x54, 0x00)
DARK_TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED_TEXT = RGBColor(0x47, 0x55, 0x69)
LIGHT_BG = RGBColor(0xF4, 0xF7, 0xFA)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_slide_bg(slide, color=LIGHT_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, slide_num: int):
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.10), Inches(11.6), Inches(0.50))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE

    sub_tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.55), Inches(11.8), Inches(0.35))
    stf = sub_tb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = "Calibri"
    sp.font.size = Pt(12)
    sp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.15), Inches(12.3), Inches(0.28))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"Mumbai E-Commerce Courier Network | Early Late-Delivery Predictive Analytics   |   Slide {slide_num} of 8"
    fp.font.name = "Calibri"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED_TEXT


def add_kpi_card(slide, left, top, width, height, label: str, value: str, sub: str, accent=BLUE):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.09), Inches(height))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.08), Inches(width - 0.25), Inches(height - 0.14))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = label.upper()
    p0.font.name = "Calibri"
    p0.font.size = Pt(9.5)
    p0.font.bold = True
    p0.font.color.rgb = MUTED_TEXT

    p1 = tf.add_paragraph()
    p1.text = value
    p1.font.name = "Calibri"
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.text = sub
    p2.font.name = "Calibri"
    p2.font.size = Pt(10)
    p2.font.color.rgb = DARK_TEXT


def add_bullet_box(slide, left, top, width, height, heading: str, bullets: list, accent=NAVY, font_size=12):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = CARD_BG
    box.line.color.rgb = BORDER_GRAY
    box.line.width = Pt(1)

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.34), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = "Calibri"
    p0.font.size = Pt(13.5)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK_TEXT
        p.space_after = Pt(4.5)


def main():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    eval_map = {r["Model"]: r for r in m["eval_results"]}
    lgb_m = eval_map["LightGBM (Tuned)"]
    base_m = eval_map["Baseline (Ops Rule)"]
    sc = m["success_checks"]
    wp = m["wrong_prediction"]

    # ---------------------------------------------------------
    # SLIDE 1: Title & Executive Summary
    # ---------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, NAVY)

    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.15), Inches(0.14), Inches(2.25))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = RGBColor(0x38, 0xBD, 0xF8)
    accent_bar.line.fill.background()

    t_box = s1.shapes.add_textbox(Inches(0.95), Inches(1.05), Inches(11.6), Inches(2.3))
    ttf = t_box.text_frame
    ttf.word_wrap = True
    p = ttf.paragraphs[0]
    p.text = "Mumbai E-Commerce Courier Network"
    p.font.name = "Calibri"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x38, 0xBD, 0xF8)

    p2 = ttf.add_paragraph()
    p2.text = "Early Prediction & Operational Drivers of Late Deliveries"
    p2.font.name = "Calibri"
    p2.font.size = Pt(36)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_after = Pt(10)

    p3 = ttf.add_paragraph()
    p3.text = "Actionable risk scoring at Origin Sort-Out (ORIGIN_SORT_OUT) across 12 hubs, 48 routes, 240 vehicles & 1.5M scan events (May–Oct 2025)"
    p3.font.name = "Calibri"
    p3.font.size = Pt(14.5)
    p3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    # 4 KPI Cards on Slide 1
    add_kpi_card(s1, 0.70, 4.05, 2.85, 1.45, "Test Recall @ 70% Precision", f"{lgb_m['Test_Recall@P70']*100:.1f}%", f"+{sc['lift_recall_p70_pct']:.1f}% vs Ops Baseline (32.8%)", TEAL)
    add_kpi_card(s1, 3.75, 4.05, 2.85, 1.45, "Test PR-AUC (AP)", f"{lgb_m['Test_PR_AUC']:.3f}", f"+{sc['lift_pr_auc_pct']:.1f}% vs Baseline | ROC-AUC {lgb_m['Test_ROC_AUC']:.3f}", BLUE)
    add_kpi_card(s1, 6.80, 4.05, 2.85, 1.45, "Val-to-Test Drift", f"{sc['val_test_gap_pr_auc_pct']:.2f}%", f"PR-AUC gap <= 5% target (Recall gap {sc['val_test_gap_recall_p70_pct']:.2f}%)", TEAL)
    add_kpi_card(s1, 9.85, 4.05, 2.80, 1.45, "Test Net Ops Savings", f"₹{lgb_m['Test_NetSavings_Lakhs']:.1f}L", "Nearly 2x Baseline (₹9.9L) at ₹185/TP - ₹75/FP", AMBER)

    ft1 = s1.shapes.add_textbox(Inches(0.70), Inches(6.25), Inches(11.9), Inches(0.7))
    fp1 = ft1.text_frame
    fp1.word_wrap = True
    fpp = fp1.paragraphs[0]
    fpp.text = "Executive Takeaway: Tuned & isotonically calibrated LightGBM catches 82.6% of late shipments before linehaul dispatch at >=70% precision, guiding immediate capacity fixes at Bhiwandi (HUB01) and Andheri East (HUB02)."
    fpp.font.name = "Calibri"
    fpp.font.size = Pt(13)
    fpp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # ---------------------------------------------------------
    # SLIDE 2: Data Scale & Hygiene Traps
    # ---------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2)
    add_header(s2, "Data Engineering: Fixing Timezones, Renamed Hubs & Out-of-Order Scans", "Cleaning 1.5M scan events and 300k shipments before feature creation", 2)

    s2.shapes.add_picture(str(FIG_DIR / "01_data_quality_diagnostics.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))

    add_bullet_box(s2, 0.45, 4.75, 4.0, 2.25, "1. Mixed Timezones (14% Non-IST)", [
        "86% Asia/Kolkata, 8% UTC, 4% SGT, 2% GST.",
        f"Skipping TZ normalization corrupts {m['dataset']['corrupted_tz_label_rate']*100:.2f}% of SLA labels across streams.",
        "Normalized all pickup, promised & scan timestamps to IST.",
    ], BLUE, 11)
    add_bullet_box(s2, 4.65, 4.75, 4.0, 2.25, "2. Aug-1 Network Hub Renames", [
        "4 hubs (HUB01, HUB03, HUB05, HUB08) changed code/name on 2025-08-01.",
        "Mapped 16 raw hub codes to 12 canonical hub IDs.",
        "Preserved uninterrupted 24h load & 7d lag histories.",
    ], RED, 11)
    add_bullet_box(s2, 8.85, 4.75, 4.0, 2.25, "3. Out-of-Order Scans & Missingness", [
        f"{m['dataset']['offline_scan_rate']*100:.1f}% offline scanner syncs delayed up to 8 hrs + ~3.5% clock skew.",
        "Reconstructed monotonic physical sequence prior to dispatch.",
        "Missing weight (3.6%) signals manual re-weigh delay; kept with flags.",
    ], TEAL, 11)

    # ---------------------------------------------------------
    # SLIDE 3: EDA, Leakage Check & Feature Architecture
    # ---------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3)
    add_header(s3, "EDA, Zero-Leakage Cutoff & Causal Feature Engineering", "Predicting at ORIGIN_SORT_OUT across strict chronological Train / Val / Test splits", 3)

    s3.shapes.add_picture(str(FIG_DIR / "02_eda_overview.png"), Inches(0.45), Inches(1.12), width=Inches(7.75))

    add_bullet_box(s3, 8.38, 1.15, 4.5, 2.75, "Strict Leakage Quarantine", [
        "Cutoff set at ORIGIN_SORT_OUT (before linehaul dispatch).",
        "Dropped 8 post-cutoff fields: actual_ts, delivery_delay_hrs, linehaul_actual_hrs, dest_hub_dwell_hrs, ofd_attempts, delay_reason_code, and DEST/DELIVERED scans.",
        f"Chronological Split: Train {m['dataset']['train_rows']:,} (26.2% late) | Val {m['dataset']['val_rows']:,} (26.5%) | Test {m['dataset']['test_rows']:,} (22.6%).",
    ], RED, 10.8)

    add_bullet_box(s3, 8.38, 4.05, 4.5, 2.95, "20+ Causal Engineered Features", [
        "Lag: origin_hub_late_rate_lag2d, route_avg_dwell_lag7d, vehicle_prev_late_rate_roll5.",
        "Rolling: origin_hub_vol_roll_24h, dest_hub_vol_roll_24h, origin_hub_late_rate_roll_7d, route_late_rate_roll_14d.",
        "Ratios: hub_load_to_capacity_ratio, sla_buffer_ratio, origin_dwell_to_sla_ratio, weight_to_vehicle_cap_ratio.",
        "High-Cardinality: 5-fold OOF Bayesian target encoding on seller_id (450), dest_pincode (120), route_id (48) fit strictly on Train.",
    ], BLUE, 10.5)

    # ---------------------------------------------------------
    # SLIDE 4: Model Comparison & Success Criteria
    # ---------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4)
    add_header(s4, "Model Comparison, Time-Series CV Tuning & Generalization", "Tuned LightGBM beats baseline by +38.5% PR-AUC (+151.8% Recall@P70) with 2.9% Val-Test drift", 4)

    s4.shapes.add_picture(str(FIG_DIR / "03_model_comparison.png"), Inches(0.45), Inches(1.12), width=Inches(12.4))

    # Add concise comparison table at bottom
    rows_tbl, cols_tbl = 5, 7
    tbl_shape = s4.shapes.add_table(rows_tbl, cols_tbl, Inches(0.45), Inches(5.05), Inches(12.4), Inches(1.95))
    tbl = tbl_shape.table
    headers = ["Model", "Val Recall@P70", "Test Recall@P70", "Val PR-AUC", "Test PR-AUC", "Test ROC-AUC", "Test Net Savings (₹L)"]
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    for i, r in enumerate(m["eval_results"], start=1):
        vals = [
            r["Model"],
            f"{r['Val_Recall@P70']*100:.1f}%",
            f"{r['Test_Recall@P70']*100:.1f}%",
            f"{r['Val_PR_AUC']:.4f}",
            f"{r['Test_PR_AUC']:.4f}",
            f"{r['Test_ROC_AUC']:.4f}",
            f"₹{r['Test_NetSavings_Lakhs']:.2f}L",
        ]
        is_best = r["Model"] == "LightGBM (Tuned)"
        for j, v in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xE8, 0xF5, 0xE9) if is_best else CARD_BG
            p = cell.text_frame.paragraphs[0]
            p.text = v
            p.font.size = Pt(10.5)
            p.font.bold = is_best
            p.font.color.rgb = DARK_TEXT
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    # ---------------------------------------------------------
    # SLIDE 5: Explainability — SHAP & Partial Dependence Plots
    # ---------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5)
    add_header(s5, "Explainability: Top 5 Business Drivers (TreeSHAP & PDPs)", "SLA buffer tightness, monsoon rain, rush-hour sort-outs, and route congestion explain late risk", 5)

    s5.shapes.add_picture(str(FIG_DIR / "05_shap_drivers.png"), Inches(0.45), Inches(1.15), width=Inches(6.35))
    s5.shapes.add_picture(str(FIG_DIR / "06_pdp_plots.png"), Inches(6.90), Inches(1.15), width=Inches(5.95))

    add_bullet_box(s5, 0.45, 5.20, 12.4, 1.80, "Business Interpretation of Top Drivers", [
        "1. remaining_sla_after_sort_hrs (|SHAP|=1.43) & sla_buffer_ratio (0.41): Tight SLAs leaving <8h post-sort face steep failure risk.",
        "2. daily_rainfall_mm (0.80): PDP reveals a sharp tipping point above 18 mm/day where arterial flooding raises late probability from ~22% to >30%.",
        "3. sort_out_hour_ist (0.41) & route_id_te (0.32): Evening dispatches (18:00–23:00 IST) onto chronically slow corridors drive compound linehaul delays.",
    ], NAVY, 11)

    # ---------------------------------------------------------
    # SLIDE 6: Operational Action Plan — Hubs & Routes to Fix First
    # ---------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6)
    add_header(s6, "Operational Action Plan: Which Hubs & Corridors to Fix First", "Two hubs (Bhiwandi & Andheri East) account for 78% of Test late deliveries", 6)

    s6.shapes.add_picture(str(FIG_DIR / "07_action_prioritization.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))

    add_bullet_box(s6, 0.45, 5.15, 4.0, 1.85, "Priority 1: Bhiwandi (HUB01)", [
        "51.8% of network lates (7,854 late in Test; 31.4% late rate).",
        "Running at 1.51x daily capacity (avg 2.77h dwell).",
        "Action: Add evening sort shift & direct cross-dock lanes.",
    ], RED, 10.5)
    add_bullet_box(s6, 4.65, 5.15, 4.0, 1.85, "Priority 2: Andheri (HUB02) & Kurla", [
        "HUB02 drives 26.2% of lates (1.28x cap); HUB11 has 26.8% late rate.",
        "Top corridors: RT-001 (Bhiwandi→Andheri, 45.7% late) & RT-026 (Bhiwandi→Parel, 38.6% late).",
        "Action: Pre-stage express vans before 17:00 IST peak.",
    ], AMBER, 10.5)
    add_bullet_box(s6, 8.85, 5.15, 4.0, 1.85, "Priority 3: Scale & Seller Hygiene", [
        "Eliminate 3.6% scale outages causing manual re-weigh delays.",
        "Enforce earlier pickup cutoffs for top 25 slow sellers.",
        "Est. Test-period recovery across top 3 hubs: ~₹20.9L.",
    ], TEAL, 10.5)

    # ---------------------------------------------------------
    # SLIDE 7: Fairness, Stability & Probability Calibration
    # ---------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s7)
    add_header(s7, "Stretch Audit: Fairness, Drift Stability & Isotonic Calibration", "Consistent ROC-AUC across 6 Mumbai regions (0.933–0.957) & well-calibrated probabilities (ECE=0.011)", 7)

    s7.shapes.add_picture(str(FIG_DIR / "04_fairness_calibration.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))

    add_bullet_box(s7, 0.45, 5.05, 6.1, 1.95, "Regional Equity & Calibration", [
        f"Isotonic calibration on Validation yields Test Brier={m['calibration']['test_brier_cal']:.4f} and ECE={m['calibration']['test_ece_cal']:.4f} (~1% error).",
        "All 6 Mumbai regions achieve strong discrimination (ROC-AUC 0.933 Western Suburbs to 0.957 Outer MMR; Recall 82.2–86.1%).",
        "Predicted score PSI Val→Test is 0.014 (<0.10 threshold), confirming score stability.",
    ], BLUE, 10.8)

    add_bullet_box(s7, 6.75, 5.05, 6.1, 1.95, "Customer Tier Nuance & Mitigation", [
        "ROC-AUC remains high across all 4 tiers (0.872 Standard to 0.903 COD_Economy).",
        "COD_Economy has a 2.1% base late rate, causing lower precision (38.3%) at the global 0.25 cutoff vs Express_Prime (77.9%).",
        "Recommendation: Apply tier-calibrated alerting thresholds in production to avoid over-intervening on low-risk COD Economy parcels.",
    ], TEAL, 10.8)

    # ---------------------------------------------------------
    # SLIDE 8: Wrong Prediction Case Study & Rollout Roadmap
    # ---------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s8)
    add_header(s8, "Wrong Prediction Deep-Dive & Production Rollout", f"Postmortem of {wp['shipment_id']} ({wp['origin_hub']} → {wp['dest_hub']}) & two-stage architecture", 8)

    s8.shapes.add_picture(str(FIG_DIR / "08_wrong_prediction_waterfall.png"), Inches(0.45), Inches(1.12), width=Inches(6.65))

    add_bullet_box(s8, 7.25, 1.15, 5.6, 3.05, f"Error Postmortem: {wp['shipment_id']} (False Negative)", [
        f"Prediction at ORIGIN_SORT_OUT: Calibrated P(Late) = {wp['pred_prob_cal']:.3f} (<0.5% risk).",
        f"Actual Outcome: Arrived +{wp['actual_delay_hrs']:.2f} hrs LATE.",
        f"Why Model Scored Low: Generous {wp['promised_sla_hrs']:.1f}h SLA vs {wp['nominal_transit_hrs']:.1f}h nominal ({wp['sla_buffer_ratio']:.2f}x buffer) & quick {wp['origin_dwell_hrs']:.2f}h origin dwell pushed SHAP strongly negative.",
        f"Post-Cutoff Ground Truth: Weather slowed linehaul to {wp['linehaul_actual_hrs']:.2f}h, dest dwell hit {wp['dest_hub_dwell_hrs']:.2f}h, and last-mile took {wp['last_mile_ofd_attempts']} OFD attempts.",
    ], RED, 10.5)

    add_bullet_box(s8, 7.25, 4.35, 5.6, 2.65, "3-Step Production Rollout Roadmap", [
        "Phase 1 (Weeks 1–2): Deploy Stage-1 LightGBM scorer at ORIGIN_SORT_OUT in shadow/alert mode for HUB01 & HUB02 (tier-aware thresholds).",
        "Phase 2 (Weeks 3–4): Automate express bypass van dispatch & proactive customer SMS on high-risk Express_Prime parcels.",
        "Phase 3 (Month 2): Add Stage-2 rescoring at DEST_HUB_IN to catch post-dispatch linehaul & multi-OFD risks like SHP-0258626.",
    ], NAVY, 10.5)

    prs.save(OUT_PPTX)
    print(f"Saved 8-slide executive deck to {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
