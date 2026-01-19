"""
Data Profiler for Flight Delay Dataset
Analyzes the large flight_data_2024.csv file in chunks to understand structure and patterns
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime

# Configuration
DATA_FILE = 'data/flight_data_2024.csv'
SAMPLE_SIZE = 10000
CHUNK_SIZE = 50000

print("="*70)
print("FLIGHT DATA 2024 - COMPREHENSIVE PROFILING")
print("="*70)

# Step 1: Read first chunk to understand structure
print("\n[1/6] Reading dataset structure...")
df_sample = pd.read_csv(DATA_FILE, nrows=SAMPLE_SIZE)
print(f"✓ Loaded {len(df_sample):,} sample records")
print(f"✓ Total columns: {len(df_sample.columns)}")

# Step 2: Column information
print("\n[2/6] Column inventory:")
print("-" * 70)
for i, col in enumerate(df_sample.columns, 1):
    dtype = df_sample[col].dtype
    non_null = df_sample[col].notna().sum()
    null_pct = (df_sample[col].isna().sum() / len(df_sample)) * 100
    print(f"{i:2d}. {col:25s} | {str(dtype):10s} | Nulls: {null_pct:5.1f}%")

# Step 3: Count total records efficiently
print("\n[3/6] Counting total records...")
total_rows = 0
for chunk in pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE):
    total_rows += len(chunk)
print(f"✓ Total records: {total_rows:,} flights")

# Step 4: Date range analysis
print("\n[4/6] Analyzing date range...")
dates = pd.to_datetime(df_sample['fl_date'])
print(f"✓ Date range (sample): {dates.min().date()} to {dates.max().date()}")
print(f"✓ Span: {(dates.max() - dates.min()).days} days")

# Step 5: Delay statistics
print("\n[5/6] Analyzing delay patterns...")
print("-" * 70)

# Arrival delay analysis
arr_delay = df_sample['arr_delay'].dropna()
print(f"\nARRIVAL DELAY (arr_delay):")
print(f"  • Valid records: {len(arr_delay):,} / {len(df_sample):,}")
print(f"  • Mean: {arr_delay.mean():.2f} minutes")
print(f"  • Median: {arr_delay.median():.2f} minutes")
print(f"  • Std Dev: {arr_delay.std():.2f} minutes")
print(f"  • Min: {arr_delay.min():.1f} minutes (early)")
print(f"  • Max: {arr_delay.max():.1f} minutes (late)")
print(f"  • On-time (<15min): {(arr_delay < 15).sum() / len(arr_delay) * 100:.1f}%")
print(f"  • Delayed (≥15min): {(arr_delay >= 15).sum() / len(arr_delay) * 100:.1f}%")
print(f"  • Severely delayed (≥60min): {(arr_delay >= 60).sum() / len(arr_delay) * 100:.1f}%")

# Departure delay analysis
dep_delay = df_sample['dep_delay'].dropna()
print(f"\nDEPARTURE DELAY (dep_delay):")
print(f"  • Valid records: {len(dep_delay):,}")
print(f"  • Mean: {dep_delay.mean():.2f} minutes")
print(f"  • Median: {dep_delay.median():.2f} minutes")

# Cancellations
cancelled_pct = (df_sample['cancelled'].sum() / len(df_sample)) * 100
print(f"\nCANCELLATIONS:")
print(f"  • Cancelled flights: {df_sample['cancelled'].sum():,} ({cancelled_pct:.2f}%)")
print(f"  • Diverted flights: {df_sample['diverted'].sum():,}")

# Delay cause breakdown (only for delayed flights)
delayed_flights = df_sample[df_sample['arr_delay'] > 0]
print(f"\nDELAY CAUSE BREAKDOWN (for {len(delayed_flights):,} delayed flights):")
print(f"  • Carrier delay: {delayed_flights['carrier_delay'].sum():.0f} total minutes")
print(f"  • Weather delay: {delayed_flights['weather_delay'].sum():.0f} total minutes")
print(f"  • NAS delay: {delayed_flights['nas_delay'].sum():.0f} total minutes")
print(f"  • Security delay: {delayed_flights['security_delay'].sum():.0f} total minutes")
print(f"  • Late aircraft delay: {delayed_flights['late_aircraft_delay'].sum():.0f} total minutes")

# Step 6: Key features summary
print("\n[6/6] Operational statistics...")
print("-" * 70)

print(f"\nAIRLINES (carriers):")
top_airlines = df_sample['op_unique_carrier'].value_counts().head(10)
for carrier, count in top_airlines.items():
    print(f"  • {carrier}: {count:,} flights ({count/len(df_sample)*100:.1f}%)")

print(f"\nTOP ORIGIN AIRPORTS:")
top_origins = df_sample['origin'].value_counts().head(10)
for airport, count in top_origins.items():
    print(f"  • {airport}: {count:,} flights")

print(f"\nTOP DESTINATION AIRPORTS:")
top_dests = df_sample['dest'].value_counts().head(10)
for airport, count in top_dests.items():
    print(f"  • {airport}: {count:,} flights")

print(f"\nFLIGHT DISTANCES:")
print(f"  • Mean: {df_sample['distance'].mean():.0f} miles")
print(f"  • Median: {df_sample['distance'].median():.0f} miles")
print(f"  • Range: {df_sample['distance'].min():.0f} - {df_sample['distance'].max():.0f} miles")

# Save summary statistics
print("\n" + "="*70)
print("SAVING SUMMARY STATISTICS")
print("="*70)

summary = {
    "dataset": {
        "file": DATA_FILE,
        "total_records": int(total_rows),
        "total_columns": len(df_sample.columns),
        "date_range": {
            "start": str(dates.min().date()),
            "end": str(dates.max().date()),
            "days": int((dates.max() - dates.min()).days)
        }
    },
    "delays": {
        "arrival_delay": {
            "mean": float(arr_delay.mean()),
            "median": float(arr_delay.median()),
            "std": float(arr_delay.std()),
            "min": float(arr_delay.min()),
            "max": float(arr_delay.max()),
            "pct_ontime": float((arr_delay < 15).sum() / len(arr_delay) * 100),
            "pct_delayed": float((arr_delay >= 15).sum() / len(arr_delay) * 100),
            "pct_severe": float((arr_delay >= 60).sum() / len(arr_delay) * 100)
        },
        "departure_delay": {
            "mean": float(dep_delay.mean()),
            "median": float(dep_delay.median())
        }
    },
    "operations": {
        "cancellation_rate": float(cancelled_pct),
        "top_airlines": top_airlines.head(5).to_dict(),
        "top_origins": top_origins.head(5).to_dict(),
        "top_destinations": top_dests.head(5).to_dict(),
        "avg_distance_miles": float(df_sample['distance'].mean())
    },
    "analysis_timestamp": datetime.now().isoformat()
}

with open('dataset_profile.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("✓ Summary saved to: dataset_profile.json")
print("\n" + "="*70)
print("PROFILING COMPLETE")
print("="*70)
print("\nNext steps:")
print("  1. Run temporal_patterns.py to analyze time-based patterns")
print("  2. Run feature_engineer.py to create historical lag features")
print("  3. Run min_data_experiment.py to find minimum data requirements")
