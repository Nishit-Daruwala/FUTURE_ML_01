"""
Visualization Module
====================
Professional plotting functions for EDA and business-friendly charts.
Uses Matplotlib + Seaborn for publication-quality visualizations.

Author: Senior ML Developer
Project: Future Interns — Sales & Demand Forecasting (Task 1)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path

# ─── Global Style Configuration ──────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({
    "figure.figsize": (14, 6),
    "figure.dpi": 120,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "primary": "#2563EB",
    "secondary": "#7C3AED",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
    "info": "#0891B2",
    "palette": ["#2563EB", "#7C3AED", "#059669", "#D97706", "#DC2626", "#0891B2"],
    "gradient": ["#1E3A5F", "#2563EB", "#60A5FA", "#93C5FD"],
}

SAVE_DIR = Path("outputs/figures")
SAVE_DIR.mkdir(parents=True, exist_ok=True)


def _save_fig(fig, name: str):
    """Save figure to outputs/figures/"""
    path = SAVE_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"   💾 Saved: {path}")


# =============================================================================
# 1. MONTHLY SALES TREND
# =============================================================================

def plot_monthly_sales_trend(df: pd.DataFrame, save: bool = True):
    """Line plot of monthly aggregated sales with trend line."""
    monthly = df.groupby(pd.Grouper(key="order_date", freq="ME"))["sales"].sum().reset_index()
    
    fig, ax = plt.subplots(figsize=(16, 6))
    
    ax.plot(monthly["order_date"], monthly["sales"], 
            color=COLORS["primary"], linewidth=2, marker="o", markersize=4, label="Monthly Sales")
    
    # Add trend line
    x_num = np.arange(len(monthly))
    z = np.polyfit(x_num, monthly["sales"], 1)
    p = np.poly1d(z)
    ax.plot(monthly["order_date"], p(x_num), 
            color=COLORS["danger"], linewidth=2, linestyle="--", alpha=0.7, label="Trend Line")
    
    ax.fill_between(monthly["order_date"], monthly["sales"], alpha=0.15, color=COLORS["primary"])
    
    ax.set_title("📈 Monthly Sales Trend Over Time", fontsize=16, pad=15)
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Sales ($)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "01_monthly_sales_trend")
    
    return fig


# =============================================================================
# 2. SEASONALITY BOX PLOT
# =============================================================================

def plot_seasonality(df: pd.DataFrame, save: bool = True):
    """Monthly box plots showing seasonal patterns."""
    df_plot = df.copy()
    df_plot["month"] = df_plot["order_date"].dt.month
    df_plot["month_name"] = df_plot["order_date"].dt.strftime("%b")
    
    # Order months correctly
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    sns.boxplot(data=df_plot, x="month_name", y="sales", order=month_order,
                palette="coolwarm", ax=ax, showfliers=False)
    
    ax.set_title("🗓️ Sales Seasonality — Monthly Distribution", fontsize=16, pad=15)
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales ($)")
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "02_seasonality_boxplot")
    
    return fig


# =============================================================================
# 3. SALES BY CATEGORY
# =============================================================================

def plot_sales_by_category(df: pd.DataFrame, save: bool = True):
    """Category-wise sales breakdown — bar chart + time series."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    # Bar chart — total sales per category
    cat_sales = df.groupby("category")["sales"].sum().sort_values(ascending=True)
    colors = [COLORS["info"], COLORS["primary"], COLORS["secondary"]]
    
    cat_sales.plot(kind="barh", ax=axes[0], color=colors, edgecolor="white")
    axes[0].set_title("💼 Total Sales by Category", fontsize=14)
    axes[0].set_xlabel("Total Sales ($)")
    
    for i, v in enumerate(cat_sales.values):
        axes[0].text(v + 5000, i, f"${v:,.0f}", va="center", fontsize=10, fontweight="bold")
    
    # Time series per category
    for cat, color in zip(df["category"].unique(), COLORS["palette"]):
        cat_data = df[df["category"] == cat].groupby(
            pd.Grouper(key="order_date", freq="ME"))["sales"].sum()
        axes[1].plot(cat_data.index, cat_data.values, label=cat, linewidth=1.8, color=color)
    
    axes[1].set_title("📊 Monthly Sales by Category", fontsize=14)
    axes[1].set_ylabel("Sales ($)")
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=45)
    
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "03_sales_by_category")
    
    return fig


# =============================================================================
# 4. SALES BY REGION
# =============================================================================

def plot_sales_by_region(df: pd.DataFrame, save: bool = True):
    """Regional sales comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Pie chart
    region_sales = df.groupby("region")["sales"].sum()
    colors = ["#2563EB", "#7C3AED", "#059669", "#D97706"]
    
    wedges, texts, autotexts = axes[0].pie(
        region_sales, labels=region_sales.index, autopct="%1.1f%%",
        colors=colors, startangle=90, textprops={"fontsize": 11}
    )
    axes[0].set_title("🌍 Sales Distribution by Region", fontsize=14)
    
    # Bar chart with profit overlay
    region_data = df.groupby("region").agg(
        total_sales=("sales", "sum"),
        total_profit=("profit", "sum")
    ).sort_values("total_sales", ascending=True)
    
    x = np.arange(len(region_data))
    w = 0.35
    
    axes[1].barh(x - w/2, region_data["total_sales"], w, label="Sales", color=COLORS["primary"], alpha=0.8)
    axes[1].barh(x + w/2, region_data["total_profit"], w, label="Profit", color=COLORS["success"], alpha=0.8)
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(region_data.index)
    axes[1].set_title("📊 Sales vs Profit by Region", fontsize=14)
    axes[1].legend()
    
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "04_sales_by_region")
    
    return fig


# =============================================================================
# 5. CORRELATION HEATMAP
# =============================================================================

def plot_correlation_heatmap(df: pd.DataFrame, save: bool = True):
    """Correlation matrix of numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, ax=ax, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    
    ax.set_title("🔗 Feature Correlation Heatmap", fontsize=16, pad=15)
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "05_correlation_heatmap")
    
    return fig


# =============================================================================
# 6. TOP SUB-CATEGORIES
# =============================================================================

def plot_top_subcategories(df: pd.DataFrame, top_n: int = 15, save: bool = True):
    """Horizontal bar chart of top-performing sub-categories."""
    sub_sales = df.groupby("sub_category")["sales"].sum().sort_values(ascending=True).tail(top_n)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(sub_sales)))
    sub_sales.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    
    for i, v in enumerate(sub_sales.values):
        ax.text(v + 2000, i, f"${v:,.0f}", va="center", fontsize=9, fontweight="bold")
    
    ax.set_title(f"🏆 Top {top_n} Sub-Categories by Sales", fontsize=16, pad=15)
    ax.set_xlabel("Total Sales ($)")
    ax.set_ylabel("")
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "06_top_subcategories")
    
    return fig


# =============================================================================
# 7. SALES DISTRIBUTION
# =============================================================================

def plot_sales_distribution(df: pd.DataFrame, save: bool = True):
    """Histogram + KDE of sales values."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Histogram with KDE
    sns.histplot(df["sales"], bins=50, kde=True, ax=axes[0], color=COLORS["primary"], alpha=0.6)
    axes[0].set_title("📊 Sales Value Distribution", fontsize=14)
    axes[0].set_xlabel("Sales ($)")
    axes[0].axvline(df["sales"].median(), color=COLORS["danger"], linestyle="--", 
                     label=f"Median: ${df['sales'].median():.0f}")
    axes[0].axvline(df["sales"].mean(), color=COLORS["success"], linestyle="--",
                     label=f"Mean: ${df['sales'].mean():.0f}")
    axes[0].legend()
    
    # Log-scaled
    sns.histplot(np.log1p(df["sales"]), bins=50, kde=True, ax=axes[1], color=COLORS["secondary"], alpha=0.6)
    axes[1].set_title("📊 Sales Distribution (Log Scale)", fontsize=14)
    axes[1].set_xlabel("Log(Sales + 1)")
    
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "07_sales_distribution")
    
    return fig


# =============================================================================
# 8. DISCOUNT vs SALES ANALYSIS
# =============================================================================

def plot_discount_impact(df: pd.DataFrame, save: bool = True):
    """Scatter plot + trend showing how discounts affect sales and profit."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Discount vs Sales
    sns.scatterplot(data=df, x="discount", y="sales", alpha=0.3, 
                    color=COLORS["primary"], ax=axes[0], s=20)
    
    # Trend line
    discount_bins = df.groupby(df["discount"].round(1)).agg(avg_sales=("sales", "mean")).reset_index()
    axes[0].plot(discount_bins["discount"], discount_bins["avg_sales"], 
                 color=COLORS["danger"], linewidth=2, marker="o", label="Avg Sales per Discount")
    axes[0].set_title("🏷️ Discount vs Sales", fontsize=14)
    axes[0].set_xlabel("Discount")
    axes[0].set_ylabel("Sales ($)")
    axes[0].legend()
    
    # Discount vs Profit
    sns.scatterplot(data=df, x="discount", y="profit", alpha=0.3,
                    color=COLORS["secondary"], ax=axes[1], s=20)
    axes[1].axhline(y=0, color=COLORS["danger"], linestyle="--", alpha=0.7)
    axes[1].set_title("🏷️ Discount vs Profit", fontsize=14)
    axes[1].set_xlabel("Discount")
    axes[1].set_ylabel("Profit ($)")
    
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "08_discount_impact")
    
    return fig


# =============================================================================
# 9. FORECAST VISUALIZATION (used in Phase 6)
# =============================================================================

def plot_actual_vs_predicted(y_actual, y_predicted, dates=None, title="Actual vs Predicted Sales", save: bool = True, filename="actual_vs_predicted"):
    """Compare actual vs predicted values."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [3, 1]})
    
    x = dates if dates is not None else range(len(y_actual))
    
    axes[0].plot(x, y_actual, color=COLORS["primary"], linewidth=1.5, label="Actual", alpha=0.8)
    axes[0].plot(x, y_predicted, color=COLORS["danger"], linewidth=1.5, label="Predicted", alpha=0.8)
    axes[0].fill_between(x, y_actual, y_predicted, alpha=0.1, color=COLORS["warning"])
    axes[0].set_title(f"📈 {title}", fontsize=16, pad=15)
    axes[0].set_ylabel("Sales ($)")
    axes[0].legend(fontsize=12)
    
    # Residuals
    residuals = np.array(y_actual) - np.array(y_predicted)
    axes[1].bar(x, residuals, color=np.where(residuals >= 0, COLORS["success"], COLORS["danger"]), alpha=0.6, width=1)
    axes[1].axhline(y=0, color="black", linewidth=0.5)
    axes[1].set_title("Residuals (Actual - Predicted)", fontsize=12)
    axes[1].set_ylabel("Error ($)")
    axes[1].set_xlabel("Date" if dates is not None else "Index")
    
    plt.tight_layout()
    
    if save:
        _save_fig(fig, filename)
    
    return fig


# =============================================================================
# 10. FUTURE FORECAST VISUALIZATION
# =============================================================================

def plot_future_forecast(historical_dates, historical_sales, forecast_dates, forecast_values, 
                          confidence_lower=None, confidence_upper=None, 
                          title="Sales Forecast", save: bool = True, filename="future_forecast"):
    """Plot historical data + future forecast with confidence bands."""
    fig, ax = plt.subplots(figsize=(18, 7))
    
    # Historical
    ax.plot(historical_dates, historical_sales, 
            color=COLORS["primary"], linewidth=1.5, label="Historical Sales", alpha=0.8)
    
    # Forecast
    ax.plot(forecast_dates, forecast_values,
            color=COLORS["danger"], linewidth=2.5, label="Forecast", linestyle="--")
    
    # Confidence band
    if confidence_lower is not None and confidence_upper is not None:
        ax.fill_between(forecast_dates, confidence_lower, confidence_upper,
                        alpha=0.15, color=COLORS["danger"], label="Confidence Interval")
    
    # Divider line
    ax.axvline(x=historical_dates.iloc[-1] if hasattr(historical_dates, 'iloc') else historical_dates[-1], 
               color="gray", linestyle=":", linewidth=1.5, alpha=0.7, label="Forecast Start")
    
    ax.set_title(f"🔮 {title}", fontsize=18, pad=15)
    ax.set_xlabel("Date", fontsize=13)
    ax.set_ylabel("Sales ($)", fontsize=13)
    ax.legend(fontsize=12, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", rotation=45)
    
    plt.tight_layout()
    
    if save:
        _save_fig(fig, filename)
    
    return fig


# =============================================================================
# 11. MODEL COMPARISON BAR CHART
# =============================================================================

def plot_model_comparison(results_dict: dict, save: bool = True):
    """
    Compare models side by side.
    results_dict: {model_name: {MAE: x, RMSE: y, MAPE: z, R2: w}}
    """
    models = list(results_dict.keys())
    metrics = list(next(iter(results_dict.values())).keys())
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 6))
    if len(metrics) == 1:
        axes = [axes]
    
    colors = COLORS["palette"][:len(models)]
    
    for idx, metric in enumerate(metrics):
        values = [results_dict[m][metric] for m in models]
        bars = axes[idx].bar(models, values, color=colors, edgecolor="white", width=0.6)
        
        for bar, val in zip(bars, values):
            axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * max(values),
                          f"{val:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
        
        axes[idx].set_title(metric, fontsize=14, fontweight="bold")
        axes[idx].set_ylabel(metric)
        axes[idx].tick_params(axis="x", rotation=30)
    
    fig.suptitle("🏅 Model Performance Comparison", fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    if save:
        _save_fig(fig, "model_comparison")
    
    return fig


# =============================================================================
# 12. RUN ALL EDA PLOTS
# =============================================================================

def run_full_eda(df: pd.DataFrame):
    """Generate all EDA visualizations."""
    print("=" * 60)
    print("  GENERATING EDA VISUALIZATIONS")
    print("=" * 60)
    
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    
    print("\n📊 1/7: Monthly sales trend...")
    plot_monthly_sales_trend(df)
    
    print("\n📊 2/7: Seasonality box plot...")
    plot_seasonality(df)
    
    print("\n📊 3/7: Sales by category...")
    plot_sales_by_category(df)
    
    print("\n📊 4/7: Sales by region...")
    plot_sales_by_region(df)
    
    print("\n📊 5/7: Correlation heatmap...")
    plot_correlation_heatmap(df)
    
    print("\n📊 6/7: Top sub-categories...")
    plot_top_subcategories(df)
    
    print("\n📊 7/7: Sales distribution...")
    plot_sales_distribution(df)
    
    print("\n📊 Bonus: Discount impact...")
    plot_discount_impact(df)
    
    print("\n" + "=" * 60)
    print("  ✅ ALL EDA VISUALIZATIONS GENERATED")
    print(f"  📁 Saved to: {SAVE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    df = pd.read_csv("data/processed/cleaned_superstore.csv")
    run_full_eda(df)
