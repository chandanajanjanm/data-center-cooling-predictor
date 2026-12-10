
from pathlib import Path
import pandas as pd

# Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

datasets = [
    "Marconi_A2_Inlet_Air_Temp.csv.gz",
    "Marconi_A2_Outlet_Air_Temp.csv.gz",
    "Marconi_A2_Power_Consumption.csv.gz"
]

for filename in datasets:

    file_path = RAW_DATA_DIR / filename

    print("\n" + "=" * 60)
    print("DATASET:", filename)
    print("=" * 60)

    if not file_path.exists():
        print("File not found!")
        continue

    df = pd.read_csv(file_path, compression="gzip")

    print("\nShape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe(include="all"))
