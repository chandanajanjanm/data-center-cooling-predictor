
from pathlib import Path
import pandas as pd

FILE_PATH = Path("data/processed/merged_dataset.csv")

print("Checking merged dataset...")

# Check column names and structure
header = pd.read_csv(FILE_PATH, nrows=0)
columns = header.columns

print("\nCOLUMN VALIDATION")
print("Total columns:", len(columns))
print("First column:", columns[0])
print("Inlet columns:", sum(c.startswith("inlet_") for c in columns))
print("Outlet columns:", sum(c.startswith("outlet_") for c in columns))
print("Power columns:", sum(c.startswith("power_") for c in columns))

# Validate data in manageable chunks
total_rows = 0
missing_values = 0
duplicate_timestamps = 0
previous_timestamp = None
first_timestamp = None
last_timestamp = None
timestamps_in_order = True

for chunk in pd.read_csv(FILE_PATH, chunksize=100):
    timestamps = pd.to_datetime(chunk["timestamp"])

    if first_timestamp is None:
        first_timestamp = timestamps.iloc[0]

    if previous_timestamp is not None:
        if timestamps.iloc[0] <= previous_timestamp:
            timestamps_in_order = False

    if not timestamps.is_monotonic_increasing:
        timestamps_in_order = False

    duplicate_timestamps += timestamps.duplicated().sum()
    missing_values += chunk.isnull().sum().sum()

    previous_timestamp = timestamps.iloc[-1]
    last_timestamp = previous_timestamp
    total_rows += len(chunk)

    if total_rows % 5000 == 0:
        print(f"Validated {total_rows:,} rows", flush=True)

print("\nVALIDATION RESULTS")
print("Total rows:", total_rows)
print("Total columns:", len(columns))
print("Missing values:", missing_values)
print("Duplicate timestamps:", duplicate_timestamps)
print("Timestamps in order:", timestamps_in_order)
print("First timestamp:", first_timestamp)
print("Last timestamp:", last_timestamp)
