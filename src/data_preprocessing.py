"""
Data Preprocessing Module
=========================
Reusable cleaning functions for the Superstore Sales dataset.
Handles: loading, type conversion, missing values, duplicates, 
outlier treatment, date parsing, and aggregation.

Author: Senior ML Developer
Project: Future Interns — Sales & Demand Forecasting (Task 1)
"""

import pandas as pd
import numpy as np
from pathlib import Path


# =============================================================================
# 1. DATA LOADING
# =============================================================================

def load_raw_data(filepath: str, encoding: str = "latin1") -> pd.DataFrame:
    """
    Load the raw Superstore CSV file.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    encoding : str
        File encoding (default: latin1 for Superstore dataset).
    
    Returns
    -------
    pd.DataFrame
        Raw DataFrame as-is from the CSV.
    """
    df = pd.read_csv(filepath, encoding=encoding)
    print(f"✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# =============================================================================
# 2. COLUMN STANDARDIZATION
# =============================================================================

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names to snake_case for consistency.
    
    Converts 'Order Date' → 'order_date', 'Ship Mode' → 'ship_mode', etc.
    """
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    print(f"✅ Standardized {len(df.columns)} column names to snake_case")
    return df


# =============================================================================
# 3. DATE PARSING
# =============================================================================

def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert date columns from string to datetime.
    Parses 'order_date' and 'ship_date' columns.
    """
    df = df.copy()
    
    for col in ["order_date", "ship_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="mixed", dayfirst=False)
            print(f"✅ Parsed '{col}': {df[col].min().date()} → {df[col].max().date()}")
    
    # Sort by order date chronologically
    df = df.sort_values("order_date").reset_index(drop=True)
    print("✅ DataFrame sorted by order_date (ascending)")
    
    return df


# =============================================================================
# 4. DATA TYPE VALIDATION
# =============================================================================

def validate_and_fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure correct data types for each column.
    - Numeric columns stay numeric
    - Categorical columns become category dtype (memory efficient)
    - Postal codes treated as string (not numeric)
    """
    df = df.copy()
    
    # Numeric columns — ensure they are float/int
    numeric_cols = ["sales", "quantity", "discount", "profit"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Categorical columns — convert for memory efficiency
    categorical_cols = [
        "ship_mode", "segment", "country", "city", "state",
        "region", "category", "sub_category"
    ]
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")
    
    # Postal code should be string, not numeric
    if "postal_code" in df.columns:
        df["postal_code"] = df["postal_code"].astype(str)
    
    print(f"✅ Validated data types for {len(numeric_cols)} numeric + {len(categorical_cols)} categorical columns")
    return df


# =============================================================================
# 5. MISSING VALUE HANDLING
# =============================================================================

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect and handle missing values.
    
    Strategy:
    - Numeric columns: fill with median (robust to outliers)
    - Categorical columns: fill with mode (most frequent)
    - Date columns: drop rows (can't impute dates meaningfully)
    """
    df = df.copy()
    
    total_missing = df.isnull().sum().sum()
    
    if total_missing == 0:
        print("✅ No missing values found — dataset is complete!")
        return df
    
    print(f"⚠️  Found {total_missing} missing values. Handling...")
    
    # Show missing counts per column
    missing_cols = df.isnull().sum()
    missing_cols = missing_cols[missing_cols > 0]
    print(f"   Missing by column:\n{missing_cols.to_string()}")
    
    # Handle by type
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        
        if df[col].dtype in ["float64", "int64"]:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"   → Filled '{col}' with median: {median_val:.2f}")
        
        elif df[col].dtype in ["object", "category"]:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"   → Filled '{col}' with mode: {mode_val}")
        
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            count_before = len(df)
            df = df.dropna(subset=[col])
            print(f"   → Dropped {count_before - len(df)} rows with missing '{col}'")
    
    print(f"✅ All missing values handled. Remaining: {df.isnull().sum().sum()}")
    return df


# =============================================================================
# 6. DUPLICATE REMOVAL
# =============================================================================

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove exact duplicate rows.
    Keeps the first occurrence.
    """
    df = df.copy()
    
    n_dupes = df.duplicated().sum()
    
    if n_dupes == 0:
        print("✅ No duplicate rows found")
    else:
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        print(f"✅ Removed {n_dupes} duplicate rows → {len(df)} rows remaining")
    
    return df


# =============================================================================
# 7. OUTLIER TREATMENT
# =============================================================================

def treat_outliers(df: pd.DataFrame, columns: list = None, method: str = "iqr", factor: float = 1.5) -> pd.DataFrame:
    """
    Detect and cap outliers using IQR method.
    
    Parameters
    ----------
    columns : list
        Columns to check for outliers. Defaults to ['sales', 'profit'].
    method : str
        Outlier detection method ('iqr' supported).
    factor : float
        IQR multiplier (default 1.5 for standard, 3.0 for extreme only).
    
    Note: We CAP outliers (winsorize) rather than remove them, because
    extreme sales values are often legitimate (bulk orders, high-value items).
    """
    df = df.copy()
    
    if columns is None:
        columns = ["sales", "profit"]
    
    for col in columns:
        if col not in df.columns:
            continue
        
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - factor * IQR
        upper = Q3 + factor * IQR
        
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        
        if n_outliers > 0:
            df[col] = df[col].clip(lower=lower, upper=upper)
            print(f"✅ Capped {n_outliers} outliers in '{col}' to [{lower:.2f}, {upper:.2f}]")
        else:
            print(f"✅ No outliers in '{col}' (IQR×{factor})")
    
    return df


# =============================================================================
# 8. DROP UNNECESSARY COLUMNS
# =============================================================================

def drop_unnecessary_columns(df: pd.DataFrame, drop_cols: list = None) -> pd.DataFrame:
    """
    Remove columns that won't be used in forecasting.
    
    Columns like 'row_id', 'order_id', 'customer_id', 'customer_name',
    'product_id', 'product_name' are identifiers, not predictive features.
    We keep them in raw but drop for modeling.
    """
    df = df.copy()
    
    if drop_cols is None:
        drop_cols = ["row_id"]  # Only drop row_id by default; keep others for analysis
    
    existing_drops = [c for c in drop_cols if c in df.columns]
    
    if existing_drops:
        df = df.drop(columns=existing_drops)
        print(f"✅ Dropped {len(existing_drops)} columns: {existing_drops}")
    else:
        print("✅ No columns to drop")
    
    return df


# =============================================================================
# 9. ADD SHIPPING DURATION
# =============================================================================

def add_shipping_duration(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate days between order and shipment.
    This can be a useful feature — shipping delays may correlate with sales patterns.
    """
    df = df.copy()
    
    if "order_date" in df.columns and "ship_date" in df.columns:
        df["shipping_days"] = (df["ship_date"] - df["order_date"]).dt.days
        
        # Fix negative shipping days (data errors)
        neg_count = (df["shipping_days"] < 0).sum()
        if neg_count > 0:
            df.loc[df["shipping_days"] < 0, "shipping_days"] = 0
            print(f"⚠️  Fixed {neg_count} negative shipping durations → set to 0")
        
        print(f"✅ Added 'shipping_days' column (mean: {df['shipping_days'].mean():.1f} days)")
    
    return df


# =============================================================================
# 10. AGGREGATE TO DAILY SALES (for time-series modeling)
# =============================================================================

def aggregate_daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction-level data to daily total sales.
    Used for time-series forecasting models.
    
    Returns
    -------
    pd.DataFrame with columns: order_date, daily_sales, daily_quantity,
    daily_profit, num_orders
    """
    daily = (
        df.groupby("order_date")
        .agg(
            daily_sales=("sales", "sum"),
            daily_quantity=("quantity", "sum"),
            daily_profit=("profit", "sum"),
            num_orders=("sales", "count"),
        )
        .reset_index()
    )
    
    # Fill missing dates with 0 (days with no sales)
    date_range = pd.date_range(start=daily["order_date"].min(), 
                                end=daily["order_date"].max(), 
                                freq="D")
    daily = daily.set_index("order_date").reindex(date_range, fill_value=0).reset_index()
    daily = daily.rename(columns={"index": "order_date"})
    
    print(f"✅ Aggregated to daily: {len(daily)} days ({daily['order_date'].min().date()} → {daily['order_date'].max().date()})")
    print(f"   Avg daily sales: ${daily['daily_sales'].mean():.2f}")
    
    return daily


# =============================================================================
# 11. MASTER CLEANING PIPELINE
# =============================================================================

def run_full_cleaning_pipeline(raw_filepath: str, save_path: str = None) -> tuple:
    """
    Execute the complete data cleaning pipeline.
    
    Parameters
    ----------
    raw_filepath : str
        Path to the raw CSV file.
    save_path : str, optional
        Path to save cleaned CSV. If None, doesn't save.
    
    Returns
    -------
    tuple of (cleaned_df, daily_df)
        cleaned_df: Transaction-level cleaned data (for EDA & feature engineering)
        daily_df: Daily aggregated data (for time-series modeling)
    """
    print("=" * 60)
    print("  DATA CLEANING PIPELINE — Superstore Sales Dataset")
    print("=" * 60)
    
    # Step 1: Load
    print("\n📌 Step 1/8: Loading raw data...")
    df = load_raw_data(raw_filepath)
    
    # Step 2: Standardize columns
    print("\n📌 Step 2/8: Standardizing column names...")
    df = standardize_columns(df)
    
    # Step 3: Parse dates
    print("\n📌 Step 3/8: Parsing date columns...")
    df = parse_dates(df)
    
    # Step 4: Validate data types
    print("\n📌 Step 4/8: Validating data types...")
    df = validate_and_fix_dtypes(df)
    
    # Step 5: Handle missing values
    print("\n📌 Step 5/8: Handling missing values...")
    df = handle_missing_values(df)
    
    # Step 6: Remove duplicates
    print("\n📌 Step 6/8: Removing duplicates...")
    df = remove_duplicates(df)
    
    # Step 7: Drop unnecessary columns
    print("\n📌 Step 7/8: Dropping unnecessary columns...")
    df = drop_unnecessary_columns(df)
    
    # Step 8: Add shipping duration
    print("\n📌 Step 8/8: Computing shipping duration...")
    df = add_shipping_duration(df)
    
    # Summary
    print("\n" + "=" * 60)
    print("  CLEANING COMPLETE")
    print("=" * 60)
    print(f"  Final shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Date range : {df['order_date'].min().date()} → {df['order_date'].max().date()}")
    print(f"  Sales total: ${df['sales'].sum():,.2f}")
    print(f"  Missing    : {df.isnull().sum().sum()}")
    print("=" * 60)
    
    # Save cleaned data
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"\n💾 Saved cleaned data to: {save_path}")
    
    # Also create daily aggregation
    print("\n📌 Bonus: Creating daily aggregation for time-series...")
    daily_df = aggregate_daily_sales(df)
    
    daily_path = str(Path(save_path).parent / "daily_sales.csv") if save_path else None
    if daily_path:
        daily_df.to_csv(daily_path, index=False)
        print(f"💾 Saved daily aggregation to: {daily_path}")
    
    return df, daily_df


# =============================================================================
# 12. DATA QUALITY REPORT
# =============================================================================

def generate_quality_report(df: pd.DataFrame) -> dict:
    """
    Generate a data quality summary report.
    
    Returns a dictionary with key quality metrics.
    """
    report = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_values": df.isnull().sum().sum(),
        "missing_pct": (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100,
        "duplicates": df.duplicated().sum(),
        "memory_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
        "numeric_cols": len(df.select_dtypes(include=[np.number]).columns),
        "categorical_cols": len(df.select_dtypes(include=["category", "object"]).columns),
        "date_cols": len(df.select_dtypes(include=["datetime64"]).columns),
    }
    
    print("\n📊 DATA QUALITY REPORT")
    print("-" * 40)
    for key, val in report.items():
        if isinstance(val, float):
            print(f"  {key:25s}: {val:.2f}")
        else:
            print(f"  {key:25s}: {val}")
    print("-" * 40)
    
    return report


# =============================================================================
# STANDALONE EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Run the full pipeline when executed directly
    cleaned_df, daily_df = run_full_cleaning_pipeline(
        raw_filepath="data/raw/superstore.csv",
        save_path="data/processed/cleaned_superstore.csv"
    )
    
    # Generate quality report
    generate_quality_report(cleaned_df)
