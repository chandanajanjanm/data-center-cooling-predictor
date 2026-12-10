
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "inlet": "Marconi_A2_Inlet_Air_Temp.csv.gz",
    "outlet": "Marconi_A2_Outlet_Air_Temp.csv.gz",
    "power": "Marconi_A2_Power_Consumption.csv.gz",
}

CHUNK_SIZE = 500
output_path = OUTPUT_DIR / "merged_dataset.csv"

readers = {
    name: pd.read_csv(
        DATA_DIR / filename,
        compression="gzip",
        chunksize=CHUNK_SIZE
    )
    for name, filename in files.items()
}

total_rows = 0
first_chunk = True

while True:
    chunks = {}

    try:
        for name, reader in readers.items():
            chunks[name] = next(reader)
    except StopIteration:
        if chunks:
            raise RuntimeError("Datasets ended at different positions.")
        break

    timestamps = [chunk["index"] for chunk in chunks.values()]

    if not all(ts.equals(timestamps[0]) for ts in timestamps[1:]):
        raise ValueError("Timestamp mismatch detected in a chunk.")

    merged = pd.DataFrame({"timestamp": timestamps[0]})

    for name, chunk in chunks.items():
        sensor_data = chunk.drop(columns=["index"])
        sensor_data = sensor_data.add_prefix(f"{name}_")
        merged = pd.concat(
            [merged, sensor_data],
            axis=1
        )

    merged.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False
    total_rows += len(merged)

    print(f"Processed {total_rows:,} rows", flush=True)

print("\nMERGE COMPLETED")
print("Total rows:", total_rows)
print("Output:", output_path)
