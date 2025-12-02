# Chennai Air Quality Analysis & Prediction

Project analyzing daily CPCB air quality and weather data from **Manali (Industrial, site 306)** and **Velachery Residential Area (Residential, site 288)** in Chennai, Tamil Nadu.

---

## Project Structure & Flow

```text
data/raw_data/             Original read-only CPCB CSV & Excel files
data/processed/            Cleaned CSV outputs 
src/
  ES225_A1_notebook.ipynb  
  ES225_A2_notebook.ipynb  
  ES225_A3_notebook.ipynb  
  ES225_A4_notebook.ipynb  
results/                   Saved CSV tables, summary JSON, and 15 PNG figures in figures/
final_reports/             Reports Pdf (Submission_A1 – Submission_A4)
app/dashboard.py           Streamlit dashboard reading saved CSVs and PNG figures
docs/                      Original assignment briefs and reference papers
```

---

## Datasets Used

| Raw File | Station | Rows | Period | Notes |
|---|---|---:|---|---|
| `Air_Pollutio_Data_Chennai_Manali_dailyAvg_20-25.xlsx` | Manali (`site_306`, Industrial) | 2,054 | `2020-01-01` – `2025-08-15` | Clean 2020–2024 subset = **1,827 rows**; **2025 excluded** due to sensor anomaly |
| `Raw_data_1Day_2024_site_306_Manali_Chennai_CPCB_1Day.csv` | Manali (`site_306`, Industrial) | 366 | `2024-01-01` – `2024-12-31` | Includes 4 VOCs; 5 completely empty columns dropped |
| `Raw_data_1Day_2024_site_288_Velachery_Res._Area_Chennai_CPCB_1Day.csv` | Velachery (`site_288`, Residential) | 366 | `2024-01-01` – `2024-12-31` | Used in A3 for Industrial vs Residential comparison |

---

## Key Findings

### Assignment 1 — Multi-Year Data Quality Audit (Manali 2020–2025)
- **Early-year gaps:** In 2020, `PM10` is **100% missing**, `Ozone` is **94.3% missing**, and `BP` is **55.2% missing**. In 2021, `PM10` is **29.9% missing** and `Ozone` is **33.7% missing**.
- **2025 sensor / column-swap anomaly:** **189 out of 190 valid paired days** in 2025 have `PM2.5 > PM10` (mean PM2.5 = **60.58 µg/m³** vs mean PM10 = **25.27 µg/m³**), which is physically impossible. All 2025 rows are flagged and excluded from clean trends and forecasting.
- **Clean 2020–2024 averages:** `PM2.5` mean = **31.67 µg/m³** (max `205.88`), `PM10` mean = **59.37 µg/m³** (max `348.48`), `RH` mean = **78.41%**, `WS` mean = **1.21 m/s**.

### Assignment 2 — Descriptive Stats & Seasonal Patterns (Manali 2024)
- **All missing values kept as-is** (no silent mean filling) with real 2024 timestamps.
- **IMD Tamil Nadu seasons used:** Winter (`Jan–Feb`), Pre-Monsoon (`Mar–May`), Southwest Monsoon (`Jun–Sep`), Northeast Monsoon (`Oct–Dec`).
- **Right-skewed pollutants:** `Benzene` (skew `5.86`), `MP-Xylene` (`4.69`), `SO2` (`4.28`), `Toluene` (`3.69`), `Eth-Benzene` (`3.66`), `NH3` (`3.01`), and `PM10` (`2.47`) stay low on most days with occasional sharp spikes. `CO` is nearly symmetric (`-0.06`).
- **Top correlations:** `WS–VWS (+0.98)`, `NO2–NOx (+0.96)`, `NO–NOx (+0.93)`, `Eth-Benzene–MP-Xylene (+0.92)`, and `PM2.5–PM10 (+0.85)`.
- Generates all 5 required plot sets in `results/figures/`: season-wise histograms, season-wise boxplots, correlation heatmap, temporal line plots, and univariate scatter plots.

### Assignment 3 — Standards, Spatial Contrast, Imputation & Regression
- **Exploratory NAAQS (Manali 2024):**
  - `PM10`: mean **63.30 µg/m³** (annual limit `60`), **53 days (15.0%)** above 24-hr limit `100 µg/m³`.
  - `PM2.5`: mean **32.40 µg/m³** (annual limit `40`), **30 days (8.5%)** above 24-hr limit `60 µg/m³`.
  - `CO` and `Ozone` only have 8-hr/1-hr CPCB standards, so they are marked **not directly testable** from 24-hr daily averages. `NH3` uses `100` (annual) and `400` (24-hr).
- **IMD Seasonal Tests (Manali 2024):** All major pollutants vary significantly across seasons (Kruskal-Wallis `p < 0.001`), with large NE vs SW Monsoon contrasts (`NO2 g = 1.87`, `Ozone g = 1.39`, `PM10 g = 1.35`).
- **Manali (Industrial) vs Velachery (Residential):**
  - Higher in **Manali:** `Toluene` (`g = +1.36`), `Benzene` (`g = +0.95`), `MP-Xylene` (`g = +0.89`), `CO` (`g = +0.53`), `PM10` (`g = +0.44`), `PM2.5` (`g = +0.26`).
  - Higher in **Velachery:** `NH3` (`g = -1.42`), `NO2` (`g = -1.33`), `NOx` (`g = -0.97`), `NO` (`g = -0.41`), `Ozone` (`g = -0.26`).
- **Q3 Imputation (Manali 2024 only):** Mean imputation preserves the mean, while Median and Mode pull it slightly down on skewed pollutants. All three reduce variance.
- **Q4 Linear Regression (`PM2.5 → PM10`, Manali 2024, `n = 353` pairs):**
  - `PM10 = 1.7399 + 1.9067 × PM2.5`
  - **R² = `0.7269`**, **RMSE = `21.296 µg/m³`**, **RSS = `160,099.73`**.

### Assignment 4 — Machine Learning & Next-Day Forecasting (Zero Data Leakage)
All preprocessing (`SimpleImputer`, `StandardScaler`) is fitted **strictly inside scikit-learn `Pipeline` on training data only**.
- **Dataset choice:** **Manali 2024** is used for **Q1–Q4** (only ~2–3.5% missing `PM10`/`Ozone` and includes VOCs, vs ~27% missing in 2020–2024). **Manali 2020–2024 clean** is used for **Task B next-day forecasting**.
- **Q1 (`PM2.5` Ridge vs Lasso):** Ridge stays steady at Test **R² ≈ `0.718`** up to `α = 1.0`. Lasso drops 1 feature at `α = 0.1`, 3 at `α = 1.0`, 7 at `α = 10.0`, and all 8 at `α = 100.0`.
- **Q2 (PCA):** First 2 principal components explain **`54.56%`** of variance across the 7 criteria pollutants.
- **Q3 & Q4 (Same-Day `PM10` Estimation, Manali 2024):**

| Model | Train R² | Test R² | R² Gap | Test MSE | Test RMSE (µg/m³) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.7973 | 0.6742 | 0.1231 | 370.4 | 19.25 |
| Ridge (tuned, `α=10`) | 0.7964 | 0.6915 | 0.1049 | 350.7 | 18.73 |
| Lasso (tuned, `α=1`) | 0.7954 | 0.6840 | 0.1114 | 359.2 | 18.95 |
| Decision Tree (depth=4) | 0.8978 | 0.7583 | 0.1395 | 274.8 | 16.58 |
| Random Forest (untuned, 100 trees) | 0.9822 | 0.7889 | 0.1933 | 240.0 | 15.49 |
| **Random Forest (tuned, 200 trees)** | **0.9553** | **0.8297** | **0.1256** | **193.6** | **13.91** |

- **Task B — Next-Day Forecasting (2020–2023 Train, Unseen 2024 Test Year):**
  - **PM2.5:** **Ridge Regression (`α=50`)** beats Persistence (`R² = 0.5677` vs `0.4984`, `RMSE = 11.75` vs `12.66 µg/m³`).
  - **PM10:** **Persistence Baseline** remains strongest (`R² = 0.7211`, `RMSE = 21.76 µg/m³`), reflecting sparse 2020–2021 `PM10` training coverage.

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the 4 standalone notebooks in order (1 -> 2 -> 3 -> 4)
jupyter notebook src/

# 3. Launch the local Streamlit dashboard
streamlit run app/dashboard.py
```

---

## Limitations
- **2025 Manali data excluded** due to `PM2.5 > PM10` anomalies on 189/190 valid paired days.
- **No hourly data** available, so formal 8-hour/1-hour CPCB compliance checks for `CO` and `Ozone` cannot be computed.
