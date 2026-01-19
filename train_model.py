import pandas as pd
import lightgbm as lgb
import pickle
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the enriched dataset with historical features
# This dataset includes 7-day historical lag features (optimal window from experiments)
data_path = 'data/flight_data_enriched.csv'

if not os.path.exists(data_path):
    print(f"Error: {data_path} not found. Please run feature_engineer.py first.")
    exit()

print("="*70)
print("FLIGHT DELAY PREDICTION MODEL - REGRESSION (Minutes)")
print("Using 7-day historical window (optimal from experiments)")
print("="*70)

df = pd.read_csv(data_path)
df['fl_date'] = pd.to_datetime(df['fl_date'])
df = df.sort_values('fl_date').reset_index(drop=True)

print(f"\n✓ Loaded {len(df):,} records")
print(f"✓ Date range: {df['fl_date'].min().date()} to {df['fl_date'].max().date()}")

# Remove rows with missing target
df = df.dropna(subset=['arr_delay'])
print(f"✓ Valid records: {len(df):,}")

# 2. Define features (using optimal 7-day window configuration)
base_features = [
    'month', 'day_of_week', 'hour', 'distance', 'dep_delay',
    'is_weekend', 'is_holiday_season', 'is_summer',
    'is_morning', 'is_afternoon', 'is_evening'
]

hist_7d_features = [
    'route_delay_7d', 'route_delay_std_7d', 'route_delay_max_7d', 'route_flights_7d',
    'airline_delay_7d', 'airline_ontime_rate_7d',
    'origin_dep_delay_7d', 'origin_traffic_7d',
    'dest_arr_delay_7d', 'dest_traffic_7d'
]

feature_cols = base_features + hist_7d_features
print(f"\n✓ Total features: {len(feature_cols)}")

# Also store categorical columns for later encoding
categorical_info = ['op_unique_carrier', 'origin', 'dest', 'route']

# 3. Prepare data - time-based split (last 20% for testing)
split_date = df['fl_date'].quantile(0.8)
train_df = df[df['fl_date'] < split_date].copy()
test_df = df[df['fl_date'] >= split_date].copy()

print(f"\n✓ Train: {len(train_df):,} flights ({train_df['fl_date'].min().date()} to {train_df['fl_date'].max().date()})")
print(f"✓ Test: {len(test_df):,} flights ({test_df['fl_date'].min().date()} to {test_df['fl_date'].max().date()})")

X_train = train_df[feature_cols].fillna(0)
y_train = train_df['arr_delay']
X_test = test_df[feature_cols].fillna(0)
y_test = test_df['arr_delay']

# 4. Train LightGBM Regressor (predicting delay minutes)
print("\n" + "="*70)
print("TRAINING MODEL...")
print("="*70)

model = lgb.LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    num_leaves=31,
    random_state=42,
    verbose=-1
)

print("Training LightGBM Regressor...")
model.fit(
    X_train, 
    y_train, 
    eval_set=[(X_test, y_test)], 
    eval_metric='rmse',
    callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
)

# 5. Evaluate Model Performance
print("\n" + "="*70)
print("MODEL PERFORMANCE")
print("="*70)

y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

train_mae = mean_absolute_error(y_train, y_pred_train)
test_mae = mean_absolute_error(y_test, y_pred_test)
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

test_median_error = np.median(np.abs(y_test - y_pred_test))
test_within_15min = (np.abs(y_test - y_pred_test) <= 15).mean() * 100
test_within_30min = (np.abs(y_test - y_pred_test) <= 30).mean() * 100

print(f"\n{'Metric':<30} {'Train':<15} {'Test':<15}")
print("-"*60)
print(f"{'Mean Absolute Error':<30} {train_mae:>10.2f} min   {test_mae:>10.2f} min")
print(f"{'Root Mean Squared Error':<30} {train_rmse:>10.2f} min   {test_rmse:>10.2f} min")
print(f"{'R² Score':<30} {train_r2:>14.4f}   {test_r2:>14.4f}")
print(f"{'Median Absolute Error':<30} {'':>15} {test_median_error:>10.2f} min")
print(f"{'Within ±15 minutes':<30} {'':>15} {test_within_15min:>13.1f}%")
print(f"{'Within ±30 minutes':<30} {'':>15} {test_within_30min:>13.1f}%")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n{'='*70}")
print("TOP 15 MOST IMPORTANT FEATURES")
print("="*70)
for idx, row in feature_importance.head(15).iterrows():
    print(f"  {row['feature']:<35} {row['importance']:>8.0f}")

# 6. Save the Model and Metadata
os.makedirs("model", exist_ok=True)
model_package = {
    "model": model,
    "feature_names": feature_cols,
    "categorical_info": categorical_info,
    "performance": {
        "test_mae": float(test_mae),
        "test_rmse": float(test_rmse),
        "test_r2": float(test_r2),
        "test_within_15min": float(test_within_15min),
        "test_within_30min": float(test_within_30min)
    },
    "model_type": "regression",
    "target": "arr_delay_minutes",
    "historical_window": 7,
    "training_date": pd.Timestamp.now().isoformat()
}

with open(os.path.join("model", "delay_model.pkl"), "wb") as f:
    pickle.dump(model_package, f)

print(f"\n{'='*70}")
print("✅ SUCCESS: Model saved to model/delay_model.pkl")
print("="*70)
print(f"\nModel Details:")
print(f"  • Type: Regression (predicts delay in minutes)")
print(f"  • Target: Arrival Delay (arr_delay)")
print(f"  • Historical Window: 7 days")
print(f"  • Features: {len(feature_cols)}")
print(f"  • Test MAE: {test_mae:.2f} minutes")
print(f"  • Test RMSE: {test_rmse:.2f} minutes")
print(f"  • Accuracy within ±15 min: {test_within_15min:.1f}%")
print("\n" + "="*70)
print("TRAINING COMPLETE")
print("="*70)
print("\nNext: Update app_gui.py to use the new regression model")
print("      for predicting delay minutes instead of binary delayed/not-delayed")
