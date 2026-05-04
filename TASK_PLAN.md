#  Sales & Demand Forecasting for Businesses

## Future Interns — Machine Learning Task 1 (2026)

---

## 1. Task Understanding

### What is this task about?

We need to build an **end-to-end Sales/Demand Forecasting System** that takes historical business sales data, learns patterns (trends, seasonality, cyclic behavior), and predicts future sales — all presented in a way that a **non-technical business stakeholder** (store owner, startup founder, business manager) can understand and act upon.

### Why does this matter?

| Business Need          | How Forecasting Helps                          |
|------------------------|------------------------------------------------|
| Inventory Planning     | Know *what* and *how much* to stock next month  |
| Cash Flow Management   | Predict revenue to plan expenses                |
| Staffing               | Schedule more staff during predicted peak days   |
| Loss Prevention        | Avoid overstocking perishable or seasonal items  |
| Strategic Decisions    | Plan promotions, expansions, or cost-cutting     |

### Core Deliverables

| # | Deliverable                                      | Format                     |
|---|--------------------------------------------------|----------------------------|
| 1 | A trained sales/demand forecasting model          | Python script / Notebook   |
| 2 | Clear visualizations of future predictions        | Charts (Matplotlib/Plotly) |
| 3 | Business explanation — what the forecast means    | Markdown / Notebook cells  |
| 4 | Actionable planning advice for a business owner   | Written summary            |

---

## 2. Dataset Selection

### Chosen Dataset: ** Superstore Sales Dataset**

- **Source**: [Kaggle – Superstore Dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)
- **Why this one?**
  - Beginner-friendly yet rich enough for real analysis
  - Contains product categories, regions, customer segments, and time-series sales data
  - Well-structured with minimal preprocessing needed
  - Good for demonstrating both regression and time-series approaches

### Key Columns We'll Use

| Column         | Type        | Role                                       |
|----------------|-------------|---------------------------------------------|
| `Order Date`   | DateTime    | Time axis for forecasting                    |
| `Sales`        | Float       | **Target variable** — what we predict        |
| `Category`     | Categorical | Product grouping (Furniture, Office, Tech)   |
| `Sub-Category` | Categorical | Granular product type                        |
| `Region`       | Categorical | Geographic segmentation                      |
| `Segment`      | Categorical | Customer type (Consumer, Corporate, Home)    |
| `Quantity`     | Integer     | Units sold                                   |
| `Discount`     | Float       | Discount applied                             |
| `Profit`       | Float       | Profit earned (secondary analysis)           |

> [!NOTE]
> If we can't download from Kaggle directly, we'll generate a realistic synthetic dataset with similar properties.

---

## 3. Technical Architecture

```mermaid
flowchart TD
    A[" Raw Dataset<br/>(Superstore CSV)"] --> B[" Data Cleaning<br/>& Preprocessing"]
    B --> C[" Feature Engineering<br/>(Time-based features)"]
    C --> D[" EDA & Visualization<br/>(Trends, Seasonality)"]
    D --> E[" Model Training<br/>(Multiple Approaches)"]
    E --> F[" Model Evaluation<br/>(MAE, RMSE, MAPE)"]
    F --> G[" Future Forecasting<br/>(Next 30/90 days)"]
    G --> H[" Business Dashboard<br/>(Visualizations + Insights)"]

    style A fill:#1e3a5f,color:#fff
    style B fill:#2d5a3d,color:#fff
    style C fill:#5a3d2d,color:#fff
    style D fill:#3d2d5a,color:#fff
    style E fill:#5a2d3d,color:#fff
    style F fill:#2d5a5a,color:#fff
    style G fill:#5a5a2d,color:#fff
    style H fill:#3d5a2d,color:#fff
```

---

## 4. Implementation Plan — Phase by Phase

### Phase 1: Data Loading & Cleaning

**Goal**: Get clean, analysis-ready data.

| Step                                | Details                                             |
|-------------------------------------|-----------------------------------------------------|
| Load CSV into Pandas DataFrame      | `pd.read_csv()`                                      |
| Parse `Order Date` as datetime      | `pd.to_datetime()`                                   |
| Handle missing values               | Impute or drop (document decisions)                  |
| Remove duplicates                   | `df.drop_duplicates()`                               |
| Validate data types                 | Ensure numerics are numeric, categories are strings  |
| Handle outliers                     | IQR method or domain-based capping                   |
| Sort by date                        | Chronological ordering for time-series               |

**Output**: Clean DataFrame saved as `data/cleaned_superstore.csv`

---

### Phase 2: Exploratory Data Analysis (EDA)

**Goal**: Understand patterns before modeling.

| Analysis                            | Visualization                                       |
|-------------------------------------|-----------------------------------------------------|
| Overall sales trend over time       | Line plot (monthly aggregated)                       |
| Seasonality patterns                | Monthly/quarterly box plots                          |
| Sales by Category                   | Bar chart + time-series per category                 |
| Sales by Region                     | Grouped bar chart                                    |
| Correlation analysis                | Heatmap (Sales vs. Quantity, Discount, Profit)       |
| Distribution of Sales               | Histogram + KDE                                      |
| Top performing Sub-Categories       | Horizontal bar chart                                 |

**Key Questions to Answer**:
- Is there a clear upward/downward trend?
- Which months are peak sales months?
- Does discount impact sales positively or negatively?
- Which product categories drive the most revenue?

---

### Phase 3: Feature Engineering

**Goal**: Create time-based and business features for the model.

| Feature               | Type       | Description                                  |
|-----------------------|------------|----------------------------------------------|
| `year`                | Numeric    | Extracted from Order Date                    |
| `month`               | Numeric    | Month number (1-12)                          |
| `day_of_week`         | Numeric    | 0=Monday, 6=Sunday                           |
| `day_of_month`        | Numeric    | Day number (1-31)                            |
| `quarter`             | Numeric    | Q1, Q2, Q3, Q4                               |
| `week_of_year`        | Numeric    | ISO week number                              |
| `is_weekend`          | Binary     | 1 if Saturday/Sunday                         |
| `is_month_start`      | Binary     | First day of month                           |
| `is_month_end`        | Binary     | Last day of month                            |
| `month_sin/cos`       | Float      | Cyclical encoding of month                   |
| `rolling_mean_7d`     | Float      | 7-day rolling average of sales               |
| `rolling_mean_30d`    | Float      | 30-day rolling average of sales              |
| `lag_7`, `lag_30`     | Float      | Sales values from 7 and 30 days ago          |
| `category_encoded`    | Numeric    | Label/One-hot encoding of Category           |

---

### Phase 4: Model Building

**Goal**: Train multiple models and compare.

We'll implement **3 approaches** (from simple → advanced):

#### Approach 1: Linear Regression (Baseline)
- Simple, interpretable
- Uses engineered features
- Serves as a performance baseline

#### Approach 2: Random Forest Regressor
- Handles non-linear relationships
- Feature importance analysis
- More robust to noise

#### Approach 3: XGBoost / Gradient Boosting
- State-of-the-art for tabular data
- Handles seasonality well with proper features
- Best expected performance

#### (Bonus) Approach 4: Prophet / ARIMA
- Classical time-series approach
- Native trend/seasonality decomposition
- Good for comparison

**Train/Test Split Strategy**:
- **Time-based split** (NOT random!) — Train on earlier data, test on later data
- Example: Train on 2014-2016, test on 2017
- This simulates real forecasting conditions

---

### Phase 5: Model Evaluation

**Goal**: Quantify accuracy with business-relevant metrics.

| Metric | Full Name                       | Why It Matters                                |
|--------|---------------------------------|-----------------------------------------------|
| MAE    | Mean Absolute Error             | Average dollar error — easy to interpret       |
| RMSE   | Root Mean Squared Error         | Penalizes large errors more                    |
| MAPE   | Mean Absolute Percentage Error  | "We're off by X%" — most business-friendly     |
| R²     | R-Squared                       | How much variance is explained                 |

**Additional Analysis**:
- Residual plots (are errors random or systematic?)
- Error distribution across categories/regions
- Worst prediction analysis — when does the model fail?

---

### Phase 6: Forecasting & Visualization

**Goal**: Predict future sales and present results clearly.

#### Forecast Outputs
- **30-day forecast** — Short-term operational planning
- **90-day forecast** — Medium-term strategic planning
- **Monthly aggregated forecast** — High-level view

#### Visualizations (Business-Friendly)

| Visualization                        | Purpose                                        |
|--------------------------------------|-------------------------------------------------|
| Actual vs. Predicted (test set)      | Show model accuracy                             |
| Future forecast with confidence band | Show predictions + uncertainty                   |
| Monthly sales forecast bar chart     | Easy comparison for managers                     |
| Category-wise forecast               | Which products will sell more?                   |
| Seasonal decomposition plot          | Show trend + seasonality separately              |
| Year-over-Year comparison            | This year vs. last year                          |

---

### Phase 7: Business Report & Insights

**Goal**: Translate model output into actionable business advice.

**Report Structure**:
1. **Executive Summary** — "Here's what our forecast says"
2. **Key Findings** — Trends, peak seasons, top products
3. **Forecast Presentation** — Charts with annotations
4. **Business Recommendations**:
   - When to increase inventory
   - Which products to promote and when
   - Expected revenue for next quarter
   - Risk factors and confidence levels
5. **Model Limitations** — What the forecast can't predict

---

## 5. Tech Stack & Dependencies

| Tool/Library     | Version  | Purpose                                |
|------------------|----------|----------------------------------------|
| Python           | 3.10+    | Core programming language              |
| Pandas           | Latest   | Data manipulation                      |
| NumPy            | Latest   | Numerical operations                   |
| Scikit-learn     | Latest   | ML models & evaluation                 |
| XGBoost          | Latest   | Gradient boosting model                |
| Matplotlib       | Latest   | Static visualizations                  |
| Seaborn          | Latest   | Statistical visualizations             |
| Plotly           | Latest   | Interactive charts (optional)          |
| Jupyter Notebook | Latest   | Development & presentation             |
| Statsmodels      | Latest   | Time-series decomposition              |

---

## 6. Project File Structure

```
Task-1/
├── TASK_PLAN.md                    # Project plan
├── requirements.txt                # Python dependencies
├── data/
│   ├── raw/                        # Original dataset
│   │   └── superstore.csv
│   └── processed/                  # Cleaned data
│       └── cleaned_superstore.csv
├── notebooks/
│   ├── 01_data_cleaning.ipynb       # Phase 1: Data cleaning
│   ├── 02_eda.ipynb                 # Phase 2: Exploratory analysis
│   ├── 03_feature_engineering.ipynb # Phase 3: Feature creation
│   ├── 04_model_training.ipynb      # Phase 4: Model building
│   ├── 05_evaluation.ipynb          # Phase 5: Model evaluation
│   └── 06_forecasting.ipynb         # Phase 6: Forecast & visuals
├── src/
│   ├── data_preprocessing.py        # Reusable cleaning functions
│   ├── feature_engineering.py       # Feature creation pipeline
│   ├── model_training.py            # Model training utilities
│   └── visualization.py            # Plotting functions
├── models/
│   └── best_model.pkl               # Saved trained model
├── outputs/
│   ├── figures/                     # Saved charts & plots
│   └── forecast_results.csv        # Prediction outputs
└── BUSINESS_REPORT.md              # Final business-friendly report
```

---

## 7. Execution Timeline

| Day   | Phase                         | Key Activities                                |
|-------|-------------------------------|-----------------------------------------------|
| Day 1 | Setup + Data Cleaning         | Environment, dataset, cleaning pipeline        |
| Day 2 | EDA + Feature Engineering     | Analysis, insights, feature creation           |
| Day 3 | Model Training + Evaluation   | Train 3+ models, compare, select best          |
| Day 4 | Forecasting + Visualization   | Generate forecasts, create business charts      |
| Day 5 | Business Report + Polish      | Write report, clean notebooks, final review     |

---

## 8. Success Criteria

| Criteria                                       | Target                           |
|------------------------------------------------|----------------------------------|
| Data is clean and well-documented              |  No missing values in final set |
| At least 3 models compared                     |  LR, RF, XGBoost minimum        |
| MAPE on test set                               |  < 20% (good for retail data)   |
| Business-friendly visualizations               |  At least 6 distinct charts      |
| Forecast covers future period                  |  30-day and 90-day forecasts     |
| Non-technical report included                  |  Executive summary style         |
| Code is clean and reproducible                 |  Runs end-to-end from raw data   |

---

## 9. Risk Factors & Mitigations

| Risk                                    | Mitigation                                          |
|-----------------------------------------|-----------------------------------------------------|
| Dataset too small for deep learning     | Use traditional ML (RF, XGBoost) — works great      |
| Kaggle download requires account        | Use alternative source or generate synthetic data    |
| Overfitting on small time-series        | Use time-based CV, not random splits                 |
| Poor performance on noisy retail data   | Aggregate to weekly/monthly for smoother patterns    |
| Business report feels too technical     | Review with non-technical lens, use plain language   |

---

## 10. What Makes This Submission Stand Out

> [!TIP]
> To go beyond the baseline and make this submission memorable:

1. **Interactive Dashboard** — Use Plotly for hover-over insights
2. **Category-Level Forecasts** — Don't just forecast total sales; break it down
3. **Confidence Intervals** — Show the range of predictions, not just a single line
4. **What-If Scenarios** — "If we increase discount by 10%, what happens to sales?"
5. **Clear Storytelling** — Every chart should have a title, annotation, and business implication
6. **Professional Presentation** — Clean notebook with markdown headers, no raw code dumps

---

## User Review Required

> [!IMPORTANT]
> **Please confirm the following before I start building:**
> 1. Are you comfortable with the **Superstore Sales Dataset** from Kaggle, or do you have a different dataset in mind?
> 2. Do you want me to build this as **Jupyter Notebooks** (recommended for submission), **Python scripts**, or **both**?
> 3. Should I include **interactive Plotly charts** or stick to **static Matplotlib** charts?
> 4. Do you have a **Kaggle account** to download the dataset, or should I find an alternative source / generate synthetic data?

---

## Open Questions

> [!WARNING]
> These decisions will impact the implementation:

- **Aggregation level**: Should we forecast at **daily**, **weekly**, or **monthly** granularity? (Monthly is most business-friendly; daily gives more data points for the model)
- **Scope**: Should we build one model for **total sales**, or separate models **per category/region**?
- **Bonus features**: Should I invest time in Prophet/ARIMA (classical time-series) or focus on ML-based approaches?

---

## Verification Plan

### Automated Tests
- Run the full pipeline end-to-end from raw data to forecast
- Validate all models produce predictions with correct shapes
- Check that evaluation metrics (MAE, RMSE, MAPE) are computed and within expected ranges
- Verify all plot files are generated in `outputs/figures/`

### Manual Verification
- Visual inspection of all charts for correctness and readability
- Review business report for clarity and actionability
- Ensure notebooks render correctly with all outputs visible

---

*Plan created by Senior ML Developer | May 2026*
