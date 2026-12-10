from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")

files = [
    "Marconi_A2_Inlet_Air_Temp.csv.gz",
    "Marconi_A2_Outlet_Air_Temp.csv.gz",
    "Marconi_A2_Power_Consumption.csv.gz",
]

timestamps = {}

for filename in files:
    path = DATA_DIR / filename

    df = pd.read_csv(
        path,
        compression="gzip",
        usecols=["index"],
        parse_dates=["index"]
    )

    timestamps[filename] = df["index"]

    print(f"\nDataset: {filename}")
    print("Rows:", len(df))
    print("First timestamp:", df["index"].min())
    print("Last timestamp:", df["index"].max())
    print("Duplicate timestamps:", df["index"].duplicated().sum())

reference = timestamps[files[0]]

print("\nTIMESTAMP COMPARISON")

for filename in files[1:]:
    current = timestamps[filename]

    print(f"\nComparing: {filename}")
    print("Same number of rows:", len(reference) == len(current))
    print("Same timestamps in same order:",
          reference.equals(current))
    print("Missing timestamps:", len(set(reference) - set(current)))
    print("Extra timestamps:", len(set(current) - set(reference)))