
import pandas as pd

file_path = "data/processed/merged_dataset.csv"
chunksize = 500

summaries = []

for chunk in pd.read_csv(file_path, chunksize=chunksize):
    result = pd.DataFrame({"timestamp": chunk["timestamp"]})

    for prefix in ["inlet_", "outlet_", "power_"]:
        columns = [c for c in chunk.columns if c.startswith(prefix)]
        values = chunk[columns]

        name = prefix.rstrip("_")

        result[f"{name}_mean"] = values.mean(axis=1)
        result[f"{name}_std"] = values.std(axis=1)
        result[f"{name}_min"] = values.min(axis=1)
        result[f"{name}_max"] = values.max(axis=1)

    summaries.append(result)

stats = pd.concat(summaries, ignore_index=True)

print("\nOVERALL SUMMARY OF NODE-LEVEL MEASUREMENTS")
print(stats.drop(columns="timestamp").describe().round(3).to_string())

print("\nFIRST FIVE TIMESTAMPS")
print(stats.head().round(3).to_string(index=False))

print("\nLAST FIVE TIMESTAMPS")
print(stats.tail().round(3).to_string(index=False))
