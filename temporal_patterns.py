"""
Temporal Pattern Analysis for Flight Delays
Analyzes how delays vary by time and identifies historical dependencies
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json

# Configuration
DATA_FILE = 'data/flight_data_2024.csv'
ANALYSIS_SIZE = 100000  # Analyze 100K flights for patterns

print("="*70)
print("TEMPORAL PATTERN ANALYSIS - FLIGHT DELAYS 2024")
print("="*70)

# Load sample data
print(f"\n[1/6] Loading {ANALYSIS_SIZE:,} flight records...")
df = pd.read_csv(DATA_FILE, nrows=ANALYSIS_SIZE, low_memory=False)
df['fl_date'] = pd.to_datetime(df['fl_date'])
df = df.sort_values('fl_date')
print(f"✓ Data loaded: {df['fl_date'].min().date()} to {df['fl_date'].max().date()}")

# Filter out cancelled flights for delay analysis
df_active = df[df['cancelled'] == 0].copy()
print(f"✓ Active flights: {len(df_active):,} (excluding {(df['cancelled']==1).sum()} cancelled)")

# Pattern 1: Hour of Day Analysis
print("\n[2/6] Analyzing delay patterns by HOUR OF DAY...")
print("-" * 70)

df_active['hour'] = df_active['crs_dep_time'] // 100
hourly_delays = df_active.groupby('hour')['arr_delay'].agg(['mean', 'median', 'std', 'count'])
hourly_delays = hourly_delays.sort_index()

print("\nDelay by Departure Hour:")
print(f"{'Hour':<8} {'Mean Delay':<12} {'Median':<10} {'Std Dev':<10} {'Flights'}")
print("-" * 60)
for hour, row in hourly_delays.iterrows():
    if row['count'] > 50:  # Only show hours with significant data
        print(f"{int(hour):02d}:00   {row['mean']:>8.1f} min   {row['median']:>6.1f}   {row['std']:>7.1f}   {int(row['count']):>7,}")

peak_hour = hourly_delays['mean'].idxmax()
print(f"\n✓ Worst hour for delays: {int(peak_hour):02d}:00 (avg {hourly_delays.loc[peak_hour, 'mean']:.1f} min delay)")

# Pattern 2: Day of Week Analysis
print("\n[3/6] Analyzing delay patterns by DAY OF WEEK...")
print("-" * 70)

day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_delays = df_active.groupby('day_of_week')['arr_delay'].agg(['mean', 'median', 'std', 'count'])

print("\nDelay by Day of Week:")
print(f"{'Day':<12} {'Mean Delay':<12} {'Median':<10} {'Pct Delayed':<12} {'Flights'}")
print("-" * 60)
for dow, row in dow_delays.iterrows():
    day_data = df_active[df_active['day_of_week'] == dow]
    pct_delayed = (day_data['arr_delay'] >= 15).sum() / len(day_data) * 100
    print(f"{day_names[int(dow)]:<12} {row['mean']:>8.1f} min   {row['median']:>6.1f}   {pct_delayed:>8.1f}%   {int(row['count']):>7,}")

worst_day = dow_delays['mean'].idxmax()
print(f"\n✓ Worst day: {day_names[int(worst_day)]} (avg {dow_delays.loc[worst_day, 'mean']:.1f} min delay)")

# Pattern 3: Monthly/Seasonal Analysis
print("\n[4/6] Analyzing delay patterns by MONTH...")
print("-" * 70)

month_delays = df_active.groupby('month')['arr_delay'].agg(['mean', 'median', 'std', 'count'])
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

print("\nDelay by Month:")
print(f"{'Month':<8} {'Mean Delay':<12} {'Median':<10} {'Pct Delayed':<12} {'Flights'}")
print("-" * 60)
for month, row in month_delays.iterrows():
    month_data = df_active[df_active['month'] == month]
    pct_delayed = (month_data['arr_delay'] >= 15).sum() / len(month_data) * 100
    if row['count'] > 100:
        print(f"{month_names[int(month)-1]:<8} {row['mean']:>8.1f} min   {row['median']:>6.1f}   {pct_delayed:>8.1f}%   {int(row['count']):>7,}")

# Pattern 4: Route Analysis
print("\n[5/6] Analyzing delay patterns by ROUTE...")
print("-" * 70)

df_active['route'] = df_active['origin'] + '-' + df_active['dest']
route_delays = df_active.groupby('route')['arr_delay'].agg(['mean', 'median', 'count'])
route_delays = route_delays[route_delays['count'] >= 50].sort_values('mean', ascending=False)

print("\nTop 10 Most Delayed Routes (min 50 flights):")
print(f"{'Route':<15} {'Mean Delay':<12} {'Median':<10} {'Flights'}")
print("-" * 50)
for route, row in route_delays.head(10).iterrows():
    print(f"{route:<15} {row['mean']:>8.1f} min   {row['median']:>6.1f}   {int(row['count']):>7,}")

print("\nTop 10 Most On-Time Routes (min 50 flights):")
print(f"{'Route':<15} {'Mean Delay':<12} {'Median':<10} {'Flights'}")
print("-" * 50)
for route, row in route_delays.tail(10).iterrows():
    print(f"{route:<15} {row['mean']:>8.1f} min   {row['median']:>6.1f}   {int(row['count']):>7,}")

# Pattern 5: Airline Performance
print("\n[6/6] Analyzing delay patterns by AIRLINE...")
print("-" * 70)

airline_delays = df_active.groupby('op_unique_carrier')['arr_delay'].agg(['mean', 'median', 'count'])
airline_delays = airline_delays[airline_delays['count'] >= 500].sort_values('mean', ascending=False)

print("\nAirline Performance (min 500 flights):")
print(f"{'Carrier':<10} {'Mean Delay':<12} {'Median':<10} {'Pct Delayed':<12} {'Flights'}")
print("-" * 60)
for carrier, row in airline_delays.iterrows():
    carrier_data = df_active[df_active['op_unique_carrier'] == carrier]
    pct_delayed = (carrier_data['arr_delay'] >= 15).sum() / len(carrier_data) * 100
    print(f"{carrier:<10} {row['mean']:>8.1f} min   {row['median']:>6.1f}   {pct_delayed:>8.1f}%   {int(row['count']):>7,}")

# Autocorrelation Analysis
print("\n" + "="*70)
print("TEMPORAL DEPENDENCY ANALYSIS (Autocorrelation)")
print("="*70)

# For routes with sufficient data, check if yesterday's delays predict today's
print("\nAnalyzing lag correlation for top routes...")

autocorr_results = []
for route in route_delays.head(20).index:
    route_data = df_active[df_active['route'] == route].copy()
    route_data = route_data.sort_values('fl_date')
    
    if len(route_data) >= 30:  # Need sufficient data
        # Create lag features
        route_data['arr_delay_lag1'] = route_data['arr_delay'].shift(1)
        route_data['arr_delay_lag3'] = route_data['arr_delay'].rolling(3).mean().shift(1)
        route_data['arr_delay_lag7'] = route_data['arr_delay'].rolling(7).mean().shift(1)
        
        # Calculate correlations
        corr_1day = route_data[['arr_delay', 'arr_delay_lag1']].corr().iloc[0, 1]
        corr_3day = route_data[['arr_delay', 'arr_delay_lag3']].corr().iloc[0, 1]
        corr_7day = route_data[['arr_delay', 'arr_delay_lag7']].corr().iloc[0, 1]
        
        if not np.isnan(corr_1day):
            autocorr_results.append({
                'route': route,
                'flights': len(route_data),
                'corr_1day': corr_1day,
                'corr_3day': corr_3day,
                'corr_7day': corr_7day
            })

if autocorr_results:
    autocorr_df = pd.DataFrame(autocorr_results).sort_values('corr_7day', ascending=False)
    
    print(f"\n{'Route':<15} {'Flights':<10} {'1-day':<10} {'3-day':<10} {'7-day':<10}")
    print("-" * 60)
    for _, row in autocorr_df.head(10).iterrows():
        print(f"{row['route']:<15} {row['flights']:<10.0f} {row['corr_1day']:>8.3f}   {row['corr_3day']:>8.3f}   {row['corr_7day']:>8.3f}")
    
    avg_corr_7day = autocorr_df['corr_7day'].mean()
    print(f"\n✓ Average 7-day correlation: {avg_corr_7day:.3f}")
    
    if avg_corr_7day > 0.2:
        print("  → STRONG temporal dependency detected! Historical data is valuable.")
    elif avg_corr_7day > 0.1:
        print("  → MODERATE temporal dependency. Historical data helps but isn't critical.")
    else:
        print("  → WEAK temporal dependency. Current flight factors dominate.")

# Save findings
print("\n" + "="*70)
print("SAVING ANALYSIS RESULTS")
print("="*70)

findings = {
    "temporal_patterns": {
        "worst_hour": int(peak_hour),
        "worst_day": day_names[int(worst_day)],
        "hourly_pattern": hourly_delays[['mean', 'count']].to_dict(),
        "daily_pattern": dow_delays['mean'].to_dict()
    },
    "route_analysis": {
        "most_delayed_routes": route_delays.head(10)['mean'].to_dict(),
        "most_ontime_routes": route_delays.tail(10)['mean'].to_dict()
    },
    "airline_analysis": airline_delays['mean'].to_dict(),
    "autocorrelation": {
        "avg_7day_correlation": float(avg_corr_7day) if autocorr_results else 0,
        "historical_dependency": "strong" if avg_corr_7day > 0.2 else "moderate" if avg_corr_7day > 0.1 else "weak"
    },
    "analysis_timestamp": datetime.now().isoformat()
}

with open('temporal_patterns.json', 'w') as f:
    json.dump(findings, f, indent=2)

print("✓ Patterns saved to: temporal_patterns.json")

# Create visualizations
print("\n[BONUS] Creating visualization plots...")
try:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Flight Delay Temporal Patterns - 2024', fontsize=16, fontweight='bold')
    
    # Plot 1: Hourly pattern
    axes[0, 0].bar(hourly_delays.index, hourly_delays['mean'], color='steelblue', alpha=0.7)
    axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
    axes[0, 0].set_xlabel('Hour of Day')
    axes[0, 0].set_ylabel('Average Delay (minutes)')
    axes[0, 0].set_title('Delay by Hour of Day')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Plot 2: Day of week pattern
    axes[0, 1].bar(range(len(day_names)), dow_delays['mean'], color='coral', alpha=0.7)
    axes[0, 1].set_xticks(range(len(day_names)))
    axes[0, 1].set_xticklabels([d[:3] for d in day_names], rotation=45)
    axes[0, 1].axhline(y=0, color='red', linestyle='--', alpha=0.5)
    axes[0, 1].set_ylabel('Average Delay (minutes)')
    axes[0, 1].set_title('Delay by Day of Week')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # Plot 3: Top airlines
    top_airlines = airline_delays.head(10).sort_values('mean')
    axes[1, 0].barh(range(len(top_airlines)), top_airlines['mean'], color='salmon', alpha=0.7)
    axes[1, 0].set_yticks(range(len(top_airlines)))
    axes[1, 0].set_yticklabels(top_airlines.index)
    axes[1, 0].axvline(x=0, color='red', linestyle='--', alpha=0.5)
    axes[1, 0].set_xlabel('Average Delay (minutes)')
    axes[1, 0].set_title('Most Delayed Airlines')
    axes[1, 0].grid(axis='x', alpha=0.3)
    
    # Plot 4: Delay distribution
    axes[1, 1].hist(df_active['arr_delay'], bins=50, range=(-50, 200), color='mediumseagreen', alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='On-time')
    axes[1, 1].axvline(x=15, color='orange', linestyle='--', linewidth=2, label='Delayed (15min)')
    axes[1, 1].set_xlabel('Arrival Delay (minutes)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Delay Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('temporal_patterns.png', dpi=150, bbox_inches='tight')
    print("✓ Visualization saved to: temporal_patterns.png")
except Exception as e:
    print(f"⚠ Could not create plots: {e}")

print("\n" + "="*70)
print("TEMPORAL ANALYSIS COMPLETE")
print("="*70)
print("\nKey Findings:")
print(f"  • Delays worsen later in the day (peak at {int(peak_hour):02d}:00)")
print(f"  • {day_names[int(worst_day)]} has the most delays")
print(f"  • Historical delays show {'strong' if avg_corr_7day > 0.2 else 'moderate' if avg_corr_7day > 0.1 else 'weak'} correlation")
print(f"  • Top route variation: {route_delays['mean'].max():.1f} vs {route_delays['mean'].min():.1f} min avg delay")
print("\nNext: Run feature_engineer.py to create historical lag features")
