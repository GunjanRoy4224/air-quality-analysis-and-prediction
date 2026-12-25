
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC = REPO_ROOT / "data" / "processed"
RES = REPO_ROOT / "results"
FIG = RES / "figures"

st.set_page_config(page_title="Chennai Air Quality Analysis", layout="wide")
st.title("Chennai Air Quality Analysis & Prediction")
st.caption(
    "CPCB daily monitoring data — Manali (site 306, Industrial, 2020–2024 clean + 2025 flagged) "
    "and Velachery (site 288, Residential, 2024)."
)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def show_img(filename: str, caption: str | None = None) -> None:
    p = FIG / filename
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)


if not (PROC / "chennai_2024_combined.csv").exists():
    st.error("Processed CSVs not found. Run `ES225_A1_notebook.ipynb` through `ES225_A4_notebook.ipynb` first.")
    st.stop()

comb24 = load_csv(PROC / "chennai_2024_combined.csv")
comb24["timestamp"] = pd.to_datetime(comb24["timestamp"])
naaqs = load_csv(RES / "naaqs_evaluation_2024.csv")
station_cmp = load_csv(RES / "station_comparison_2024.csv")
task_a = load_csv(RES / "task_a_pm10_metrics.csv")
task_b = load_csv(RES / "task_b_forecasting_metrics.csv")

tabs = st.tabs([
    "Overview & A1 Audit",
    "A2 EDA & Plots",
    "Seasonal & Station",
    "A3 NAAQS & Regression",
    "A4 ML Models",
    "Forecasting (2024)",
    "Final Conclusion",
])

with tabs[0]:
    m24 = comb24[comb24["station"] == "Manali"]
    v24 = comb24[comb24["station"] == "Velachery"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Manali 2024 Mean PM2.5", f"{m24['PM2.5 (µg/m³)'].mean():.2f} µg/m³")
    c2.metric("Velachery 2024 Mean PM2.5", f"{v24['PM2.5 (µg/m³)'].mean():.2f} µg/m³")
    c3.metric("Manali 2024 Mean PM10", f"{m24['PM10 (µg/m³)'].mean():.2f} µg/m³")
    c4.metric("Velachery 2024 Mean PM10", f"{v24['PM10 (µg/m³)'].mean():.2f} µg/m³")

    st.warning(
        "**A1 Data Quality Finding:** In the 2025 rows of the Manali 2020–2025 Excel workbook, "
        "**189 out of 190 valid paired days** have `PM2.5 > PM10` (2025 mean PM2.5 = 60.58 vs mean PM10 = 25.27 µg/m³), "
        "indicating a sensor or column-swap issue. 2025 is flagged and excluded from clean 2020–2024 trends and forecasting."
    )
    show_img("manali_2020_2025_annual_and_anomaly_audit.png", "Manali 2020–2025 annual means and PM2.5 > PM10 anomaly count")
    show_img("missingness_heatmap_manali_2020_2025.png", "Manali 2020–2025 missing data percentage by year (raw preserved)")

with tabs[1]:
    st.subheader("Interactive 2024 Daily Pollutant Comparison")
    pollutant = st.selectbox(
        "Select Pollutant",
        ["PM2.5 (µg/m³)", "PM10 (µg/m³)", "NO2 (µg/m³)", "SO2 (µg/m³)", "CO (mg/m³)", "Ozone (µg/m³)"],
    )
    piv = comb24.pivot(index="timestamp", columns="station", values=pollutant)
    st.line_chart(piv, use_container_width=True)

    st.subheader("Manali 2024 Descriptive Statistics")
    if (RES / "descriptive_stats_manali_2024.csv").exists():
        st.dataframe(load_csv(RES / "descriptive_stats_manali_2024.csv"), use_container_width=True)

    show_img("a2_seasonal_histograms_manali_2024.png", "Season-wise histograms (IMD Tamil Nadu seasons)")
    show_img("a2_seasonal_boxplots_manali_2024.png", "Season-wise boxplots (IMD Tamil Nadu seasons)")
    show_img("correlation_heatmap_manali_2024.png", "Correlation heatmap (observed data, circular wind)")
    show_img("a2_temporal_line_plots_manali_2024.png", "Daily temporal line plots (Manali 2024)")
    show_img("a2_scatter_plots_manali_2024.png", "Univariate scatter plots (Manali 2024)")

with tabs[2]:
    show_img("seasonal_pm_imd_chennai_2024.png", "PM2.5 and PM10 by IMD Tamil Nadu season: Manali vs Velachery (2024)")
    st.subheader("Manali vs Velachery (2024) — Welch's t-test & Hedges' g")
    st.dataframe(station_cmp, use_container_width=True)

with tabs[3]:
    st.subheader("CPCB NAAQS Evaluation (Averaging-Period Safe)")
    st.dataframe(naaqs, use_container_width=True)
    st.info(
        "CO and Ozone only have 8-hour and 1-hour CPCB standards, so they are marked "
        "**Not directly testable** from 24-hour daily averages."
    )
    if (RES / "a3_imputation_comparison_manali_2024.csv").exists():
        st.subheader("Q3 — Mean vs Median vs Mode Imputation (Manali 2024)")
        st.dataframe(load_csv(RES / "a3_imputation_comparison_manali_2024.csv"), use_container_width=True)
        show_img("a3_imputation_pm10_comparison.png", "PM10 distribution: raw vs simple imputation")

    if (RES / "a3_pm25_vs_pm10_regression.csv").exists():
        st.subheader("Q4 — Simple Linear Regression: PM2.5 → PM10 (Manali 2024)")
        st.dataframe(load_csv(RES / "a3_pm25_vs_pm10_regression.csv"), use_container_width=True)
        show_img("a3_pm25_vs_pm10_regression.png", "OLS regression line for PM10 on PM2.5")

with tabs[4]:
    if (RES / "a4_q1_ridge_lasso_metrics.csv").exists():
        st.subheader("Q1 — Ridge vs Lasso for PM2.5 (Manali 2024)")
        st.dataframe(load_csv(RES / "a4_q1_ridge_lasso_metrics.csv"), use_container_width=True)

    st.subheader("Q2 — PCA on Criteria Pollutants (PC1 + PC2 = 54.56%)")
    show_img("pca_scree_and_biplot.png", "PCA scree plot and biplot (Manali 2024)")

    st.subheader("Q3 & Q4 — Same-Day PM10 Estimation (Leakage-Free Pipelines)")
    st.dataframe(task_a, use_container_width=True)
    show_img("a4_decision_tree_pm10.png", "Decision Tree Regressor for PM10 (depth = 4)")
    show_img("task_a_model_comparison.png", "Train vs Test R² and tuned Random Forest feature importances")

with tabs[5]:
    st.subheader("Next-Day Forecasting — 2024 Held-Out Test Year")
    st.caption("Trained on clean Manali 2020–2023 data using strictly past-only lag features and TimeSeriesSplit(5).")
    st.dataframe(task_b, use_container_width=True)
    show_img("task_b_forecast_pm25_2024.png", "Next-day PM2.5 forecast vs actual 2024")
    show_img("task_b_forecast_pm10_2024.png", "Next-day PM10 forecast vs actual 2024")

with tabs[6]:
    st.subheader("Final Conclusion &  Project Summary")
    st.write(
        "This project studied daily CPCB air quality and weather data from **Manali (Industrial, site 306)** "
        "and **Velachery (Residential, site 288)** in Chennai across four standalone notebooks — from raw data auditing "
        "all the way to machine learning and next-day forecasting."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean Multi-Year Rows", "1,827 days")
    c2.metric("2025 Anomaly Flagged", "189 / 190 pairs")
    c3.metric("Best PM10 Nowcast R²", "0.8297 (Tuned RF)")
    c4.metric("Best PM2.5 Forecast R²", "0.5677 (Ridge)")

    st.markdown("### 1. Assignment 1 — Data Quality & Multi-Year Audit (Manali 2020–2025)")
    st.markdown(
        "- Found major early gaps: **2020** had `PM10` **100% missing** and `Ozone` **94.3% missing**.\n"
        "- Caught a serious **2025 sensor/column-swap anomaly**: **189 out of 190 valid paired days** had `PM2.5 > PM10` "
        "(mean `PM2.5 = 60.58` vs mean `PM10 = 25.27 µg/m³`). 2025 was excluded from clean trends and forecasting.\n"
        "- Across clean **2020–2024** days, `PM2.5` averaged **31.67 µg/m³** and `PM10` averaged **59.37 µg/m³**."
    )

    st.markdown("### 2. Assignment 2 — Descriptive Stats & Seasonality (Manali 2024)")
    st.markdown(
        "- Kept all original missing values untouched (no silent mean filling) and used real 2024 dates.\n"
        "- Most pollutants are **right-skewed** (low baseline with occasional sharp spikes), especially `Benzene`, `SO2`, `Toluene`, and `PM10`.\n"
        "- Using **IMD Tamil Nadu seasons**, pollution is **highest in Winter (Jan–Feb) and Northeast Monsoon (Oct–Dec)** "
        "and **lowest in Southwest Monsoon (Jun–Sep)** thanks to stronger winds and rain washout."
    )

    st.markdown("### 3. Assignment 3 — Standards, Spatial Contrast, Imputation & Regression")
    st.markdown(
        "- **CPCB NAAQS (Manali 2024):** `PM10` averaged **63.30 µg/m³** (53 days / 15.0% above the 24-hr limit of `100`), "
        "and `PM2.5` exceeded `60 µg/m³` on **30 days (8.5%)**. `CO` and `Ozone` were marked **not directly testable** "
        "because they only have 8-hr/1-hr standards.\n"
        "- **Industrial vs Residential:** Manali was much higher in VOCs (`Toluene`, `Benzene`, `MP-Xylene`) and slightly higher in PM, "
        "while Velachery was much higher in `NH3`, `NO2`, and `NOx`.\n"
        "- **Simple Imputation:** Mean imputation keeps the average unchanged; Median/Mode shift it slightly lower on skewed data; "
        "all three reduce variance.\n"
        "- **PM2.5 → PM10 Linear Regression:** `PM10 = 1.7399 + 1.9067 × PM2.5` (**R² = 0.7269**, **RSS = 160,099.73**)."
    )

    st.markdown("### 4. Assignment 4 — Machine Learning & Next-Day Forecasting")
    st.markdown(
        "- All preprocessing (`SimpleImputer`, `StandardScaler`) ran **inside scikit-learn `Pipeline` on training data only** (no leakage).\n"
        "- **Q1 (`PM2.5`):** Ridge stayed stable around **R² ≈ 0.718**, while Lasso dropped weaker features to zero as `α` increased.\n"
        "- **Q2 (PCA):** First 2 principal components captured **54.56%** of criteria-pollutant variance.\n"
        "- **Q3 & Q4 (Same-day `PM10`):** Tuning Random Forest cut overfitting (train–test gap `0.1933 → 0.1256`) and improved Test **R² to 0.8297** "
        "(vs untuned RF `0.7889` and Decision Tree `0.7583`).\n"
        "- **Next-Day Forecasting (2024 Holdout):** On `PM2.5`, **Ridge (`α=50`)** beat Persistence (**R² = 0.5677** vs `0.4984`, "
        "`RMSE = 11.75` vs `12.66 µg/m³`). On `PM10`, Persistence remained stronger (**R² = 0.7211**) because 2020–2021 `PM10` data was sparse."
    )

    st.markdown("### Limitations & Future Scope")
    st.markdown(
        "- 2025 Manali CPCB data `PM2.5 > PM10` anomaly.\n"
        "- Add hourly data for proper 8-hour/1-hour `CO` and `Ozone` NAAQS checks.\n"
    )
    st.success("All numbers in this summary come directly from the saved CSVs generated by the 4 standalone notebooks in `src/`.")
