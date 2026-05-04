"""
Feature Engineering Module
==========================
Time-based and business feature creation pipeline for sales forecasting.

Author: Senior ML Developer
Project: Future Interns — Sales & Demand Forecasting (Task 1)
"""

import pandas as pd
import numpy as np
from pathlib import Path


# =============================================================================
# 1. TIME-BASED FEATURES
# =============================================================================

def add_time_features(df: pd.DataFrame, date_col: str = "order_date") -> pd.DataFrame:
    """
    Extract comprehensive time-based features from a datetime column.
    
    Features created:
    - year, month, day, day_of_week, day_of_year
    - quarter, week_of_year
    - is_weekend, is_month_start, is_month_end, is_quarter_start, is_quarter_end
    - month_sin, month_cos (cyclical encoding)
    - day_of_week_sin, day_of_week_cos (cyclical encoding)
    """
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    
    # Basic extractions
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["day_of_week"] = dt.dt.dayofweek       # 0=Mon, 6=Sun
    df["day_of_year"] = dt.dt.dayofyear
    df["quarter"] = dt.dt.quarter
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    
    # Boolean features
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    df["is_month_start"] = dt.dt.is_month_start.astype(int)
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    df["is_quarter_start"] = dt.dt.is_quarter_start.astype(int)
    df["is_quarter_end"] = dt.dt.is_quarter_end.astype(int)
    
    # Cyclical encoding (captures the circular nature of months/days)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    
    n_features = 16
    print(f"✅ Added {n_features} time-based features from '{date_col}'")
    
    return df


# =============================================================================
# 2. LAG FEATURES (for daily aggregated data)
# =============================================================================

def add_lag_features(df: pd.DataFrame, target_col: str = "daily_sales", 
                      lags: list = None) -> pd.DataFrame:
    """
    Add lagged values of the target variable.
    
    Lags capture autocorrelation — yesterday's/last week's sales
    are strong predictors of today's sales.
    """
    df = df.copy()
    
    if lags is None:
        lags = [1, 7, 14, 28, 30]
    
    for lag in lags:
        col_name = f"{target_col}_lag_{lag}"
        df[col_name] = df[target_col].shift(lag)
    
    print(f"✅ Added {len(lags)} lag features: {lags}")
    return df


# =============================================================================
# 3. ROLLING WINDOW FEATURES
# =============================================================================

def add_rolling_features(df: pd.DataFrame, target_col: str = "daily_sales",
                          windows: list = None) -> pd.DataFrame:
    """
    Add rolling statistics (mean, std, min, max) over various windows.
    
    These smooth out noise and capture trends at different timescales.
    """
    df = df.copy()
    
    if windows is None:
        windows = [7, 14, 30]
    
    count = 0
    for window in windows:
        df[f"{target_col}_rolling_mean_{window}"] = df[target_col].rolling(window=window, min_periods=1).mean()
        df[f"{target_col}_rolling_std_{window}"] = df[target_col].rolling(window=window, min_periods=1).std()
        df[f"{target_col}_rolling_min_{window}"] = df[target_col].rolling(window=window, min_periods=1).min()
        df[f"{target_col}_rolling_max_{window}"] = df[target_col].rolling(window=window, min_periods=1).max()
        count += 4
    
    print(f"✅ Added {count} rolling features for windows: {windows}")
    return df


# =============================================================================
# 4. EXPANDING (CUMULATIVE) FEATURES
# =============================================================================

def add_expanding_features(df: pd.DataFrame, target_col: str = "daily_sales") -> pd.DataFrame:
    """
    Add cumulative/expanding features.
    
    - Expanding mean: running average up to current point
    - Expanding sum: cumulative total sales
    """
    df = df.copy()
    
    df[f"{target_col}_expanding_mean"] = df[target_col].expanding(min_periods=1).mean()
    df[f"{target_col}_cumulative_sum"] = df[target_col].cumsum()
    
    print("✅ Added 2 expanding/cumulative features")
    return df


# =============================================================================
# 5. CATEGORY ENCODING (for transaction-level data)
# =============================================================================

def encode_categories(df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
    """
    Label-encode categorical columns for ML models.
    
    Returns the encoded DataFrame plus a mapping dictionary for reference.
    """
    df = df.copy()
    
    if columns is None:
        columns = ["category", "sub_category", "segment", "region", "ship_mode"]
    
    mappings = {}
    for col in columns:
        if col in df.columns:
            df[f"{col}_encoded"] = df[col].astype("category").cat.codes
            mappings[col] = dict(zip(
                df[col].astype("category").cat.codes,
                df[col]
            ))
    
    print(f"✅ Encoded {len(mappings)} categorical columns: {list(mappings.keys())}")
    return df, mappings


# =============================================================================
# 6. INTERACTION FEATURES
# =============================================================================

def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features that capture combined effects.
    
    - sales_per_quantity: average price per item
    - profit_margin: profit as % of sales
    - discount_amount: actual discount value
    """
    df = df.copy()
    
    if "sales" in df.columns and "quantity" in df.columns:
        df["sales_per_quantity"] = df["sales"] / df["quantity"].replace(0, 1)
    
    if "profit" in df.columns and "sales" in df.columns:
        df["profit_margin"] = df["profit"] / df["sales"].replace(0, 1)
    
    if "discount" in df.columns and "sales" in df.columns:
        # Original price = sales / (1 - discount), so discount_amount = original - sales
        df["discount_amount"] = df["sales"] * df["discount"] / (1 - df["discount"]).replace(0, 1)
    
    print("✅ Added 3 interaction features (sales_per_quantity, profit_margin, discount_amount)")
    return df


# =============================================================================
# 7. MASTER PIPELINE — TRANSACTION-LEVEL
# =============================================================================

def engineer_transaction_features(df: pd.DataFrame, save_path: str = None) -> pd.DataFrame:
    """
    Full feature engineering pipeline for transaction-level data.
    Used for regression-based models (RF, XGBoost).
    """
    print("=" * 60)
    print("  FEATURE ENGINEERING — Transaction Level")
    print("=" * 60)
    
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    
    print("\n📌 1/3: Time-based features...")
    df = add_time_features(df)
    
    print("\n📌 2/3: Interaction features...")
    df = add_interaction_features(df)
    
    print("\n📌 3/3: Category encoding...")
    df, mappings = encode_categories(df)
    
    print(f"\n✅ Final shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"💾 Saved to: {save_path}")
    
    return df


# =============================================================================
# 8. MASTER PIPELINE — DAILY TIME-SERIES
# =============================================================================

def engineer_daily_features(df: pd.DataFrame, save_path: str = None) -> pd.DataFrame:
    """
    Full feature engineering pipeline for daily aggregated data.
    Used for time-series forecasting models.
    """
    print("=" * 60)
    print("  FEATURE ENGINEERING — Daily Time-Series")
    print("=" * 60)
    
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    
    print("\n📌 1/4: Time-based features...")
    df = add_time_features(df)
    
    print("\n📌 2/4: Lag features...")
    df = add_lag_features(df)
    
    print("\n📌 3/4: Rolling window features...")
    df = add_rolling_features(df)
    
    print("\n📌 4/4: Expanding features...")
    df = add_expanding_features(df)
    
    # Drop rows where lag/rolling features are NaN (start of series)
    n_before = len(df)
    df = df.dropna().reset_index(drop=True)
    n_dropped = n_before - len(df)
    
    print(f"\n⚠️  Dropped {n_dropped} rows with NaN from lag/rolling features")
    print(f"✅ Final shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"💾 Saved to: {save_path}")
    
    return df


if __name__ == "__main__":
    # Transaction-level features
    print("\n" + "=" * 60)
    print("  Running transaction-level feature engineering...")
    print("=" * 60)
    tx_df = pd.read_csv("data/processed/cleaned_superstore.csv")
    tx_df = engineer_transaction_features(tx_df, "data/processed/features_transaction.csv")
    
    # Daily-level features
    print("\n" + "=" * 60)
    print("  Running daily-level feature engineering...")
    print("=" * 60)
    daily_df = pd.read_csv("data/processed/daily_sales.csv")
    daily_df = engineer_daily_features(daily_df, "data/processed/features_daily.csv")
