
import pandas as pd

INPUT_FILE = "data/processed/merged_dataset.csv"
OUTPUT_FILE = "data/processed/modeling_dataset.csv"

CHUNK_SIZE = 500

feature_columns = [
    "inlet_mean",
    "inlet_std",
    "inlet_min",
    "inlet_max",
    "outlet_mean",
    "outlet_std",
    "power_mean",
    "power_std",
    "power_min",
    "power_max",
]

all_rows = []

for chunk in pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE):

    result = pd.DataFrame()
    result["timestamp"] = chunk["timestamp"]

    for prefix in ["inlet_", "outlet_", "power_"]:
        columns = [
            col for col in chunk.columns
            if col.startswith(prefix)
        ]

        values = chunk[columns]
        name = prefix.rstrip("_")

        if name == "inlet":
            result["inlet_mean"] = values.mean(axis=1)
            result["inlet_std"] = values.std(axis=1)
            result["inlet_min"] = values.min(axis=1)
            result["inlet_max"] = values.max(axis=1)

        elif name == "outlet":
            result["outlet_mean"] = values.mean(axis=1)
            result["outlet_std"] = values.std(axis=1)

        elif name == "power":
            result["power_mean"] = values.mean(axis=1)
            result["power_std"] = values.std(axis=1)
            result["power_min"] = values.min(axis=1)
            result["power_max"] = values.max(axis=1)

    all_rows.append(result)

print("Combining aggregated rows...")

data = pd.concat(all_rows, ignore_index=True)

# Future inlet-temperature prediction targets
data["target_30min"] = data["inlet_mean"].shift(-3)
data["target_60min"] = data["inlet_mean"].shift(-6)

# Remove rows without future targets
data = data.dropna().reset_index(drop=True)

data.to_csv(OUTPUT_FILE, index=False)

print("\nMODELING DATASET CREATED")
print("Rows:", len(data))
print("Features:", len(feature_columns))
print("Targets: 2")
print("Output:", OUTPUT_FILE)
print("\nColumns:")
print(data.columns.tolist())
print("\nSample:")
print(data.head().round(3).to_string(index=False))
