"""
Model Training Module
=====================
Training utilities for multiple forecasting models.
Includes: Linear Regression, Random Forest, XGBoost, and evaluation helpers.

Author: Senior ML Developer
Project: Future Interns — Sales & Demand Forecasting (Task 1)
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠️  XGBoost not installed. Will skip XGBoost model.")


# =============================================================================
# 1. TIME-BASED TRAIN/TEST SPLIT
# =============================================================================

def time_based_split(df: pd.DataFrame, date_col: str = "order_date", 
                      test_ratio: float = 0.2) -> tuple:
    """
    Split data chronologically — train on earlier data, test on later data.
    
    This is CRITICAL for time-series: random splits cause data leakage.
    
    Returns
    -------
    train_df, test_df : tuple of DataFrames
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    
    split_idx = int(len(df) * (1 - test_ratio))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    print(f"✅ Time-based split:")
    print(f"   Train: {len(train_df)} rows ({train_df[date_col].min().date()} → {train_df[date_col].max().date()})")
    print(f"   Test:  {len(test_df)} rows ({test_df[date_col].min().date()} → {test_df[date_col].max().date()})")
    
    return train_df, test_df


# =============================================================================
# 2. PREPARE FEATURES & TARGET
# =============================================================================

def prepare_Xy(df: pd.DataFrame, target_col: str = "daily_sales",
               exclude_cols: list = None) -> tuple:
    """
    Separate features (X) and target (y).
    
    Automatically excludes non-numeric, date, and identifier columns.
    """
    if exclude_cols is None:
        exclude_cols = ["order_date", "ship_date", "order_id", "customer_id",
                        "customer_name", "product_id", "product_name",
                        "country", "city", "state", "postal_code",
                        "category", "sub_category", "segment", "region", "ship_mode"]
    
    # Keep only numeric columns, excluding target and specified columns
    feature_cols = [c for c in df.columns 
                    if c != target_col 
                    and c not in exclude_cols
                    and df[c].dtype in [np.float64, np.int64, np.int32, np.float32]]
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    print(f"✅ Prepared X: {X.shape[1]} features, y: '{target_col}'")
    
    return X, y, feature_cols


# =============================================================================
# 3. EVALUATION METRICS
# =============================================================================

def evaluate_model(y_true, y_pred, model_name: str = "Model") -> dict:
    """
    Compute regression evaluation metrics.
    
    Returns dict with MAE, RMSE, MAPE, R2.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # MAPE — handle zero values
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    
    results = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": round(mape, 2),
        "R2": round(r2, 4),
    }
    
    print(f"\n📊 {model_name} Results:")
    print(f"   MAE  = ${mae:,.2f}")
    print(f"   RMSE = ${rmse:,.2f}")
    print(f"   MAPE = {mape:.2f}%")
    print(f"   R²   = {r2:.4f}")
    
    return results


# =============================================================================
# 4. TRAIN LINEAR REGRESSION
# =============================================================================

def train_linear_regression(X_train, y_train, X_test, y_test) -> tuple:
    """
    Train and evaluate a Linear Regression model.
    Baseline model — simple, fast, interpretable.
    """
    print("\n" + "=" * 50)
    print("  📐 Training Linear Regression (Baseline)")
    print("=" * 50)
    
    # Scale features for LR
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    results = evaluate_model(y_test.values, y_pred, "Linear Regression")
    
    return model, y_pred, results, scaler


# =============================================================================
# 5. TRAIN RANDOM FOREST
# =============================================================================

def train_random_forest(X_train, y_train, X_test, y_test, 
                         n_estimators: int = 200, max_depth: int = 15,
                         random_state: int = 42) -> tuple:
    """
    Train and evaluate a Random Forest Regressor.
    Handles non-linear patterns, provides feature importance.
    """
    print("\n" + "=" * 50)
    print("  🌲 Training Random Forest Regressor")
    print("=" * 50)
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    results = evaluate_model(y_test.values, y_pred, "Random Forest")
    
    # Feature importance
    importance = pd.Series(model.feature_importances_, index=X_train.columns)
    top_features = importance.sort_values(ascending=False).head(10)
    print("\n   Top 10 Features:")
    for feat, imp in top_features.items():
        print(f"      {feat:35s}: {imp:.4f}")
    
    return model, y_pred, results


# =============================================================================
# 6. TRAIN XGBOOST
# =============================================================================

def train_xgboost(X_train, y_train, X_test, y_test,
                   n_estimators: int = 300, max_depth: int = 8,
                   learning_rate: float = 0.05, random_state: int = 42) -> tuple:
    """
    Train and evaluate an XGBoost Regressor.
    State-of-the-art for tabular data — best expected performance.
    """
    print("\n" + "=" * 50)
    print("  🚀 Training XGBoost Regressor")
    print("=" * 50)
    
    if not HAS_XGBOOST:
        print("⚠️  XGBoost not available. Using GradientBoostingRegressor instead.")
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
        )
    else:
        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            verbosity=0,
            n_jobs=-1,
        )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    results = evaluate_model(y_test.values, y_pred, "XGBoost")
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        importance = pd.Series(model.feature_importances_, index=X_train.columns)
        top_features = importance.sort_values(ascending=False).head(10)
        print("\n   Top 10 Features:")
        for feat, imp in top_features.items():
            print(f"      {feat:35s}: {imp:.4f}")
    
    return model, y_pred, results


# =============================================================================
# 7. TRAIN ALL MODELS
# =============================================================================

def train_all_models(X_train, y_train, X_test, y_test) -> dict:
    """
    Train all three models and return comparison results.
    
    Returns
    -------
    dict with keys: model objects, predictions, and metrics for each model.
    """
    print("\n" + "=" * 60)
    print("  TRAINING ALL MODELS")
    print("=" * 60)
    
    all_results = {}
    
    # 1. Linear Regression
    lr_model, lr_pred, lr_metrics, lr_scaler = train_linear_regression(
        X_train, y_train, X_test, y_test)
    all_results["Linear Regression"] = {
        "model": lr_model, "predictions": lr_pred, 
        "metrics": lr_metrics, "scaler": lr_scaler
    }
    
    # 2. Random Forest
    rf_model, rf_pred, rf_metrics = train_random_forest(
        X_train, y_train, X_test, y_test)
    all_results["Random Forest"] = {
        "model": rf_model, "predictions": rf_pred, "metrics": rf_metrics
    }
    
    # 3. XGBoost
    xgb_model, xgb_pred, xgb_metrics = train_xgboost(
        X_train, y_train, X_test, y_test)
    all_results["XGBoost"] = {
        "model": xgb_model, "predictions": xgb_pred, "metrics": xgb_metrics
    }
    
    # Summary table
    print("\n" + "=" * 60)
    print("  📋 MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Model':<25s} {'MAE':>10s} {'RMSE':>10s} {'MAPE':>10s} {'R²':>10s}")
    print("  " + "-" * 65)
    
    for name, data in all_results.items():
        m = data["metrics"]
        print(f"  {name:<25s} ${m['MAE']:>8,.2f} ${m['RMSE']:>8,.2f} {m['MAPE']:>8.2f}% {m['R2']:>9.4f}")
    
    # Select best model by RMSE
    best_name = min(all_results, key=lambda x: all_results[x]["metrics"]["RMSE"])
    print(f"\n  🏆 Best Model: {best_name} (lowest RMSE)")
    
    return all_results, best_name


# =============================================================================
# 8. SAVE MODEL
# =============================================================================

def save_model(model, filepath: str = "models/best_model.pkl"):
    """Save trained model to disk using joblib."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    print(f"💾 Model saved to: {filepath}")


def load_model(filepath: str = "models/best_model.pkl"):
    """Load a saved model from disk."""
    model = joblib.load(filepath)
    print(f"📂 Model loaded from: {filepath}")
    return model


# =============================================================================
# 9. TIME SERIES CROSS-VALIDATION
# =============================================================================

def time_series_cv(X, y, model, n_splits: int = 5, model_name: str = "Model") -> dict:
    """
    Perform time-series cross-validation.
    
    Uses TimeSeriesSplit which respects temporal ordering —
    each fold uses earlier data for training and later data for testing.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    mae_scores = []
    rmse_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        
        mae_scores.append(mean_absolute_error(y_val, y_pred))
        rmse_scores.append(np.sqrt(mean_squared_error(y_val, y_pred)))
    
    results = {
        "MAE_mean": np.mean(mae_scores),
        "MAE_std": np.std(mae_scores),
        "RMSE_mean": np.mean(rmse_scores),
        "RMSE_std": np.std(rmse_scores),
    }
    
    print(f"\n📊 {model_name} — {n_splits}-Fold Time Series CV:")
    print(f"   MAE:  {results['MAE_mean']:.2f} ± {results['MAE_std']:.2f}")
    print(f"   RMSE: {results['RMSE_mean']:.2f} ± {results['RMSE_std']:.2f}")
    
    return results


# =============================================================================
# 10. GENERATE FUTURE FORECASTS
# =============================================================================

def generate_future_forecast(model, last_known_data: pd.DataFrame,
                              feature_cols: list, n_days: int = 90,
                              target_col: str = "daily_sales") -> pd.DataFrame:
    """
    Generate future sales forecasts by iteratively predicting one day at a time.
    
    Uses the last known data and recursively feeds predictions back as features
    for the next day's prediction.
    
    Parameters
    ----------
    model : trained model
    last_known_data : DataFrame with the most recent rows (need enough for max lag)
    feature_cols : list of feature column names used during training
    n_days : number of days to forecast
    target_col : name of the target column
    
    Returns
    -------
    DataFrame with forecast_date and predicted_sales columns
    """
    from src.feature_engineering import add_time_features, add_lag_features, add_rolling_features
    
    print(f"\n🔮 Generating {n_days}-day forecast...")
    
    forecast_data = last_known_data.copy()
    predictions = []
    
    last_date = pd.to_datetime(forecast_data["order_date"]).max()
    
    for i in range(n_days):
        next_date = last_date + pd.Timedelta(days=i+1)
        
        # Create a new row with known date
        new_row = pd.DataFrame({"order_date": [next_date], target_col: [np.nan]})
        
        # Add other columns that may exist
        for col in ["daily_quantity", "daily_profit", "num_orders"]:
            if col in forecast_data.columns:
                new_row[col] = forecast_data[col].iloc[-7:].mean()
        
        temp_df = pd.concat([forecast_data, new_row], ignore_index=True)
        
        # Re-engineer features
        temp_df = add_time_features(temp_df)
        temp_df = add_lag_features(temp_df, target_col=target_col)
        temp_df = add_rolling_features(temp_df, target_col=target_col)
        
        # Get the last row's features
        last_row = temp_df.iloc[[-1]]
        
        # Select only training features
        available_features = [f for f in feature_cols if f in last_row.columns]
        X_pred = last_row[available_features].fillna(0)
        
        # Predict
        pred = model.predict(X_pred)[0]
        pred = max(pred, 0)  # Sales can't be negative
        
        # Store prediction
        predictions.append({"forecast_date": next_date, "predicted_sales": pred})
        
        # Update the forecast data with the predicted value
        forecast_data.loc[len(forecast_data)] = temp_df.iloc[-1].copy()
        forecast_data.loc[forecast_data.index[-1], target_col] = pred
    
    forecast_df = pd.DataFrame(predictions)
    
    print(f"✅ Forecast complete: {n_days} days")
    print(f"   Period: {forecast_df['forecast_date'].min().date()} → {forecast_df['forecast_date'].max().date()}")
    print(f"   Avg predicted daily sales: ${forecast_df['predicted_sales'].mean():,.2f}")
    print(f"   Total predicted sales: ${forecast_df['predicted_sales'].sum():,.2f}")
    
    return forecast_df


if __name__ == "__main__":
    print("Model training module loaded. Use train_all_models() to train.")
