"""
Minimum Data Requirement Experiment
Tests models with different historical window sizes to find optimal lookback period
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_FILE = 'data/flight_data_enriched.csv'
WINDOW_SIZES = [7, 14, 21, 30]  # Days of historical data to test

print("="*70)
print("MINIMUM DATA REQUIREMENT EXPERIMENT")
print("="*70)

# Load enriched data
print("\n[1/4] Loading enriched dataset...")
df = pd.read_csv(DATA_FILE)
df['fl_date'] = pd.to_datetime(df['fl_date'])
df = df.sort_values('fl_date').reset_index(drop=True)
print(f"✓ Loaded {len(df):,} records")
print(f"✓ Date range: {df['fl_date'].min().date()} to {df['fl_date'].max().date()}")

# Remove rows with missing target
df = df.dropna(subset=['arr_delay'])
print(f"✓ Records with valid delays: {len(df):,}")

# Define features
print("\n[2/4] Preparing feature sets...")
print("-" * 70)

# Base features (no historical data required)
base_features = [
    'month', 'day_of_week', 'hour', 'distance', 'dep_delay',
    'is_weekend', 'is_holiday_season', 'is_summer',
    'is_morning', 'is_afternoon', 'is_evening'
]

# Historical features (7-day window)
hist_7d_features = [
    'route_delay_7d', 'route_delay_std_7d', 'route_delay_max_7d', 'route_flights_7d',
    'airline_delay_7d', 'airline_ontime_rate_7d',
    'origin_dep_delay_7d', 'origin_traffic_7d',
    'dest_arr_delay_7d', 'dest_traffic_7d'
]

# Historical features (14-day window)
hist_14d_features = hist_7d_features + [
    'route_delay_14d', 'airline_delay_14d'
]

# Historical features (30-day window)
hist_30d_features = hist_14d_features + [
    'route_delay_30d'
]

# Create time-based split (last 20% for testing)
split_date = df['fl_date'].quantile(0.8)
train_df = df[df['fl_date'] < split_date].copy()
test_df = df[df['fl_date'] >= split_date].copy()

print(f"\nTrain set: {len(train_df):,} flights ({train_df['fl_date'].min().date()} to {train_df['fl_date'].max().date()})")
print(f"Test set:  {len(test_df):,} flights ({test_df['fl_date'].min().date()} to {test_df['fl_date'].max().date()})")

# Experiment configurations
experiments = [
    {"name": "Baseline (No Historical Data)", "features": base_features, "days": 0},
    {"name": "With 7-Day History", "features": base_features + hist_7d_features, "days": 7},
    {"name": "With 14-Day History", "features": base_features + hist_14d_features, "days": 14},
    {"name": "With 30-Day History", "features": base_features + hist_30d_features, "days": 30},
]

print(f"\nExperiments to run: {len(experiments)}")

# Run experiments
print("\n[3/4] Running experiments...")
print("="*70)

results = []

for exp in experiments:
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {exp['name']}")
    print(f"Historical window: {exp['days']} days | Features: {len(exp['features'])}")
    print('='*70)
    
    # Prepare data
    X_train = train_df[exp['features']].copy()
    y_train = train_df['arr_delay'].copy()
    X_test = test_df[exp['features']].copy()
    y_test = test_df['arr_delay'].copy()
    
    # Fill any NaN with 0
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)
    
    print(f"\nTraining samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")
    print(f"Features: {len(exp['features'])}")
    
    # Train LightGBM model
    print("\nTraining LightGBM Regressor...")
    
    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    
    model.fit(
        X_train, 
        y_train,
        eval_set=[(X_test, y_test)],
        eval_metric='rmse',
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
    )
    
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Calculate metrics
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    
    # Calculate additional metrics
    test_median_error = np.median(np.abs(y_test - y_pred_test))
    test_within_15min = (np.abs(y_test - y_pred_test) <= 15).mean() * 100
    test_within_30min = (np.abs(y_test - y_pred_test) <= 30).mean() * 100
    
    # Store results
    result = {
        "experiment": exp['name'],
        "days_history": exp['days'],
        "num_features": len(exp['features']),
        "train_mae": train_mae,
        "test_mae": test_mae,
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "train_r2": train_r2,
        "test_r2": test_r2,
        "test_median_error": test_median_error,
        "test_within_15min": test_within_15min,
        "test_within_30min": test_within_30min
    }
    results.append(result)
    
    # Print results
    print("\n" + "-"*70)
    print("RESULTS:")
    print("-"*70)
    print(f"{'Metric':<25} {'Train':<15} {'Test':<15}")
    print("-"*70)
    print(f"{'Mean Absolute Error':<25} {train_mae:>10.2f} min   {test_mae:>10.2f} min")
    print(f"{'Root Mean Squared Error':<25} {train_rmse:>10.2f} min   {test_rmse:>10.2f} min")
    print(f"{'R² Score':<25} {train_r2:>14.4f}   {test_r2:>14.4f}")
    print(f"{'Median Absolute Error':<25} {'':>15} {test_median_error:>10.2f} min")
    print(f"{'Within ±15 minutes':<25} {'':>15} {test_within_15min:>13.1f}%")
    print(f"{'Within ±30 minutes':<25} {'':>15} {test_within_30min:>13.1f}%")
    
    # Feature importance
    if exp['days'] > 0:
        feature_importance = pd.DataFrame({
            'feature': exp['features'],
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 10 Important Features:")
        for idx, row in feature_importance.head(10).iterrows():
            print(f"  {row['feature']:<30} {row['importance']:>8.0f}")

# Comparative analysis
print("\n" + "="*70)
print("COMPARATIVE ANALYSIS - ALL EXPERIMENTS")
print("="*70)

results_df = pd.DataFrame(results)

print(f"\n{'Experiment':<35} {'Days':<8} {'Test MAE':<12} {'Test RMSE':<12} {'R²':<10} {'Within ±15min'}")
print("-"*90)
for _, row in results_df.iterrows():
    print(f"{row['experiment']:<35} {row['days_history']:>4}     {row['test_mae']:>8.2f} min   {row['test_rmse']:>8.2f} min   {row['test_r2']:>6.4f}   {row['test_within_15min']:>11.1f}%")

# Calculate improvement percentages
baseline_mae = results_df[results_df['days_history'] == 0]['test_mae'].values[0]
results_df['mae_improvement'] = ((baseline_mae - results_df['test_mae']) / baseline_mae * 100)

print("\n" + "-"*70)
print("IMPROVEMENT OVER BASELINE:")
print("-"*70)
for _, row in results_df[results_df['days_history'] > 0].iterrows():
    print(f"{row['experiment']:<35} {row['mae_improvement']:>6.2f}% improvement in MAE")

# Determine optimal window
best_idx = results_df['test_mae'].idxmin()
best_result = results_df.loc[best_idx]
print("\n" + "="*70)
print(f"OPTIMAL CONFIGURATION: {best_result['experiment']}")
print("="*70)
print(f"  • Historical window: {int(best_result['days_history'])} days")
print(f"  • Test MAE: {best_result['test_mae']:.2f} minutes")
print(f"  • Test RMSE: {best_result['test_rmse']:.2f} minutes")
print(f"  • R² Score: {best_result['test_r2']:.4f}")
print(f"  • Predictions within ±15 min: {best_result['test_within_15min']:.1f}%")
print(f"  • Predictions within ±30 min: {best_result['test_within_30min']:.1f}%")

# Find minimum sufficient window (where improvement plateaus)
mae_improvements = results_df[results_df['days_history'] > 0]['mae_improvement'].values
if len(mae_improvements) > 1:
    marginal_gains = np.diff(mae_improvements)
    # Find first window where marginal gain < 3%
    sufficient_idx = np.where(marginal_gains < 3)[0]
    if len(sufficient_idx) > 0:
        min_window_idx = sufficient_idx[0] + 1  # +1 because diff reduces array size
        min_window = results_df[results_df['days_history'] > 0].iloc[min_window_idx]['days_history']
        print(f"\n  • MINIMUM SUFFICIENT WINDOW: {int(min_window)} days")
        print(f"    (Marginal improvement beyond this point: <3%)")

# Save results
print("\n[4/4] Saving experiment results...")
output = {
    "experiment_date": datetime.now().isoformat(),
    "dataset": {
        "total_records": len(df),
        "train_records": len(train_df),
        "test_records": len(test_df),
        "date_range": f"{df['fl_date'].min().date()} to {df['fl_date'].max().date()}"
    },
    "results": results_df.to_dict(orient='records'),
    "recommendation": {
        "optimal_window_days": int(best_result['days_history']),
        "optimal_test_mae": float(best_result['test_mae']),
        "optimal_test_rmse": float(best_result['test_rmse']),
        "optimal_r2": float(best_result['test_r2']),
        "improvement_over_baseline": float(best_result['mae_improvement'])
    }
}

with open('min_data_experiment_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print("✓ Results saved to: min_data_experiment_results.json")

# Create visualization
print("\nCreating performance comparison plot...")
try:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Model Performance vs. Historical Data Window', fontsize=14, fontweight='bold')
    
    # Plot 1: MAE comparison
    axes[0].plot(results_df['days_history'], results_df['test_mae'], marker='o', linewidth=2, markersize=8, color='steelblue')
    axes[0].set_xlabel('Days of Historical Data', fontsize=11)
    axes[0].set_ylabel('Test MAE (minutes)', fontsize=11)
    axes[0].set_title('Mean Absolute Error vs. Data Window')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=baseline_mae, color='red', linestyle='--', alpha=0.5, label='Baseline')
    axes[0].legend()
    
    # Plot 2: R² comparison
    axes[1].plot(results_df['days_history'], results_df['test_r2'], marker='s', linewidth=2, markersize=8, color='coral')
    axes[1].set_xlabel('Days of Historical Data', fontsize=11)
    axes[1].set_ylabel('R² Score', fontsize=11)
    axes[1].set_title('Model Fit vs. Data Window')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('min_data_experiment_plot.png', dpi=150, bbox_inches='tight')
    print("✓ Plot saved to: min_data_experiment_plot.png")
except Exception as e:
    print(f"⚠ Could not create plot: {e}")

print("\n" + "="*70)
print("EXPERIMENT COMPLETE")
print("="*70)
print("\nKEY FINDINGS:")
print(f"  1. Baseline (no history): {baseline_mae:.2f} min MAE")
print(f"  2. Optimal window: {int(best_result['days_history'])} days → {best_result['test_mae']:.2f} min MAE")
print(f"  3. Improvement: {best_result['mae_improvement']:.1f}%")
print(f"  4. Historical data {'is' if best_result['mae_improvement'] > 10 else 'provides limited'} valuable for this prediction task")
print("\nNext: Update train_model.py with optimal configuration")
