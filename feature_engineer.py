"""
Feature Engineering with Historical Lag Features
Creates temporal features based on past delays for routes, airlines, and airports
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_FILE = 'data/flight_data_2024.csv'
OUTPUT_FILE = 'data/flight_data_enriched.csv'
CHUNK_SIZE = 100000
MAX_RECORDS = 500000  # Process first 500K records for manageable size

print("="*70)
print("FEATURE ENGINEERING - HISTORICAL LAG FEATURES")
print("="*70)

# Step 1: Load and prepare data
print("\n[1/5] Loading flight data...")
df = pd.read_csv(DATA_FILE, nrows=MAX_RECORDS, low_memory=False)
print(f"✓ Loaded {len(df):,} records")

# Convert date and sort
df['fl_date'] = pd.to_datetime(df['fl_date'])
df = df.sort_values('fl_date').reset_index(drop=True)
print(f"✓ Date range: {df['fl_date'].min().date()} to {df['fl_date'].max().date()}")

# Filter out cancelled flights (they don't have delay values)
df_active = df[df['cancelled'] == 0].copy()
print(f"✓ Active flights: {len(df_active):,} (excluding {len(df) - len(df_active):,} cancelled)")

# Create key identifiers
df_active['route'] = df_active['origin'] + '-' + df_active['dest']
df_active['hour'] = df_active['crs_dep_time'] // 100

# Step 2: Create historical features for ROUTES
print("\n[2/5] Engineering ROUTE historical features...")
print("-" * 70)

route_features = []
unique_routes = df_active['route'].unique()
print(f"Processing {len(unique_routes):,} unique routes...")

for i, route in enumerate(unique_routes):
    if (i + 1) % 500 == 0:
        print(f"  Progress: {i+1:,}/{len(unique_routes):,} routes...")
    
    route_df = df_active[df_active['route'] == route].copy()
    
    if len(route_df) < 5:  # Skip routes with very few flights
        continue
    
    # Calculate rolling statistics
    route_df = route_df.sort_values('fl_date')
    
    # 7-day rolling average (shift by 1 to avoid data leakage)
    route_df['route_delay_7d'] = route_df['arr_delay'].rolling(window=7, min_periods=1).mean().shift(1)
    
    # 14-day rolling average
    route_df['route_delay_14d'] = route_df['arr_delay'].rolling(window=14, min_periods=1).mean().shift(1)
    
    # 30-day rolling average
    route_df['route_delay_30d'] = route_df['arr_delay'].rolling(window=30, min_periods=1).mean().shift(1)
    
    # Standard deviation (volatility)
    route_df['route_delay_std_7d'] = route_df['arr_delay'].rolling(window=7, min_periods=1).std().shift(1)
    
    # Max delay in last 7 days
    route_df['route_delay_max_7d'] = route_df['arr_delay'].rolling(window=7, min_periods=1).max().shift(1)
    
    # Count flights in last 7 days (traffic indicator)
    route_df['route_flights_7d'] = route_df['arr_delay'].rolling(window=7, min_periods=1).count().shift(1)
    
    route_features.append(route_df)

print(f"✓ Route features created for {len(route_features):,} routes")

# Combine all route features
df_with_route_features = pd.concat(route_features, ignore_index=True)

# Step 3: Create historical features for AIRLINES
print("\n[3/5] Engineering AIRLINE historical features...")
print("-" * 70)

airline_features = []
unique_airlines = df_with_route_features['op_unique_carrier'].unique()
print(f"Processing {len(unique_airlines):,} airlines...")

for airline in unique_airlines:
    airline_df = df_with_route_features[df_with_route_features['op_unique_carrier'] == airline].copy()
    airline_df = airline_df.sort_values('fl_date')
    
    # 7-day rolling average for airline
    airline_df['airline_delay_7d'] = airline_df['arr_delay'].rolling(window=30, min_periods=1).mean().shift(1)
    
    # 14-day rolling average
    airline_df['airline_delay_14d'] = airline_df['arr_delay'].rolling(window=60, min_periods=1).mean().shift(1)
    
    # Airline on-time performance (% flights delayed <15 min)
    airline_df['airline_ontime_rate_7d'] = (airline_df['arr_delay'] < 15).rolling(window=30, min_periods=1).mean().shift(1)
    
    airline_features.append(airline_df)

df_with_airline_features = pd.concat(airline_features, ignore_index=True)
print(f"✓ Airline features created")

# Step 4: Create historical features for AIRPORTS (origin and destination)
print("\n[4/5] Engineering AIRPORT historical features...")
print("-" * 70)

# Origin airport features
print("  Processing origin airports...")
origin_features = []
unique_origins = df_with_airline_features['origin'].unique()

for origin in unique_origins:
    origin_df = df_with_airline_features[df_with_airline_features['origin'] == origin].copy()
    origin_df = origin_df.sort_values('fl_date')
    
    # Average departure delay from this airport
    origin_df['origin_dep_delay_7d'] = origin_df['dep_delay'].rolling(window=50, min_periods=1).mean().shift(1)
    
    # Airport congestion (flights per day approximation)
    origin_df['origin_traffic_7d'] = origin_df['dep_delay'].rolling(window=50, min_periods=1).count().shift(1) / 7
    
    origin_features.append(origin_df)

df_with_origin_features = pd.concat(origin_features, ignore_index=True)

# Destination airport features
print("  Processing destination airports...")
dest_features = []
unique_dests = df_with_origin_features['dest'].unique()

for dest in unique_dests:
    dest_df = df_with_origin_features[df_with_origin_features['dest'] == dest].copy()
    dest_df = dest_df.sort_values('fl_date')
    
    # Average arrival delay at this airport
    dest_df['dest_arr_delay_7d'] = dest_df['arr_delay'].rolling(window=50, min_periods=1).mean().shift(1)
    
    # Destination airport congestion
    dest_df['dest_traffic_7d'] = dest_df['arr_delay'].rolling(window=50, min_periods=1).count().shift(1) / 7
    
    dest_features.append(dest_df)

df_enriched = pd.concat(dest_features, ignore_index=True)
print(f"✓ Airport features created")

# Step 5: Add time-based features (not historical, but useful)
print("\n[5/5] Adding time-based contextual features...")
print("-" * 70)

df_enriched['day_of_week'] = df_enriched['fl_date'].dt.dayofweek
df_enriched['month'] = df_enriched['fl_date'].dt.month
df_enriched['is_weekend'] = (df_enriched['day_of_week'] >= 5).astype(int)
df_enriched['is_holiday_season'] = df_enriched['month'].isin([11, 12, 1]).astype(int)
df_enriched['is_summer'] = df_enriched['month'].isin([6, 7, 8]).astype(int)

# Time of day categories
df_enriched['is_morning'] = (df_enriched['hour'] >= 6) & (df_enriched['hour'] < 12)
df_enriched['is_afternoon'] = (df_enriched['hour'] >= 12) & (df_enriched['hour'] < 18)
df_enriched['is_evening'] = (df_enriched['hour'] >= 18) & (df_enriched['hour'] < 24)
df_enriched['is_night'] = (df_enriched['hour'] >= 0) & (df_enriched['hour'] < 6)

print("✓ Time features added")

# Fill NaN values in historical features with 0 (for first flights with no history)
historical_cols = [col for col in df_enriched.columns if any(x in col for x in ['_7d', '_14d', '_30d', '_std', '_max', '_traffic', '_ontime'])]
df_enriched[historical_cols] = df_enriched[historical_cols].fillna(0)

# Summary
print("\n" + "="*70)
print("FEATURE ENGINEERING SUMMARY")
print("="*70)

print(f"\nTotal records: {len(df_enriched):,}")
print(f"Date range: {df_enriched['fl_date'].min().date()} to {df_enriched['fl_date'].max().date()}")
print(f"Days covered: {(df_enriched['fl_date'].max() - df_enriched['fl_date'].min()).days}")

print("\nNew features created:")
print("\n  ROUTE FEATURES (6):")
print("    • route_delay_7d         - Avg delay on route in last 7 flights")
print("    • route_delay_14d        - Avg delay on route in last 14 flights")
print("    • route_delay_30d        - Avg delay on route in last 30 flights")
print("    • route_delay_std_7d     - Delay volatility on route")
print("    • route_delay_max_7d     - Max delay on route in last 7 flights")
print("    • route_flights_7d       - Number of flights on route in last 7")

print("\n  AIRLINE FEATURES (3):")
print("    • airline_delay_7d       - Airline's avg delay in last 30 flights")
print("    • airline_delay_14d      - Airline's avg delay in last 60 flights")
print("    • airline_ontime_rate_7d - Airline's on-time % in last 30 flights")

print("\n  AIRPORT FEATURES (4):")
print("    • origin_dep_delay_7d    - Avg departure delay from origin airport")
print("    • origin_traffic_7d      - Origin airport daily traffic volume")
print("    • dest_arr_delay_7d      - Avg arrival delay at destination airport")
print("    • dest_traffic_7d        - Destination airport daily traffic volume")

print("\n  TIME FEATURES (7):")
print("    • is_weekend, is_holiday_season, is_summer")
print("    • is_morning, is_afternoon, is_evening, is_night")

print(f"\nTotal features: {len(df_enriched.columns)}")

# Check data quality
print("\n" + "-"*70)
print("DATA QUALITY CHECK:")
print("-"*70)

missing_pct = (df_enriched.isnull().sum() / len(df_enriched) * 100).sort_values(ascending=False)
if missing_pct.max() > 0:
    print("\nColumns with missing values:")
    for col, pct in missing_pct[missing_pct > 0].head(10).items():
        print(f"  • {col}: {pct:.2f}%")
else:
    print("✓ No missing values!")

# Save enriched dataset
print("\n" + "="*70)
print("SAVING ENRICHED DATASET")
print("="*70)

# Select important columns for model training
model_columns = [
    # Identifiers
    'fl_date', 'op_unique_carrier', 'origin', 'dest', 'route',
    
    # Original features
    'month', 'day_of_week', 'hour', 'distance', 'dep_delay',
    
    # Historical route features
    'route_delay_7d', 'route_delay_14d', 'route_delay_30d',
    'route_delay_std_7d', 'route_delay_max_7d', 'route_flights_7d',
    
    # Historical airline features
    'airline_delay_7d', 'airline_delay_14d', 'airline_ontime_rate_7d',
    
    # Historical airport features
    'origin_dep_delay_7d', 'origin_traffic_7d',
    'dest_arr_delay_7d', 'dest_traffic_7d',
    
    # Time features
    'is_weekend', 'is_holiday_season', 'is_summer',
    'is_morning', 'is_afternoon', 'is_evening',
    
    # Target
    'arr_delay'
]

df_final = df_enriched[model_columns].copy()
df_final.to_csv(OUTPUT_FILE, index=False)
print(f"✓ Enriched dataset saved: {OUTPUT_FILE}")
print(f"✓ Records: {len(df_final):,}")
print(f"✓ Features: {len(df_final.columns)}")

print("\n" + "="*70)
print("FEATURE ENGINEERING COMPLETE")
print("="*70)
print("\nNext steps:")
print("  1. Run min_data_experiment.py to find minimum historical data requirements")
print("  2. Train models with different window sizes (7, 14, 30 days of history)")
print("  3. Identify optimal lookback period for predictions")
