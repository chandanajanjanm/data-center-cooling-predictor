
import numpy as np

data = np.load("data/processed/ann_sequences.npz")

for name in ["train", "val", "test"]:
    X = data[f"X_{name}"]
    y = data[f"y_{name}"]

    print(f"\n{name.upper()} DATA")
    print("=" * 40)

    print("30-min target:")
    print("Mean:", round(y[:, 0].mean(), 4))
    print("Std:", round(y[:, 0].std(), 4))
    print("Min:", round(y[:, 0].min(), 4))
    print("Max:", round(y[:, 0].max(), 4))

    print("\n60-min target:")
    print("Mean:", round(y[:, 1].mean(), 4))
    print("Std:", round(y[:, 1].std(), 4))
    print("Min:", round(y[:, 1].min(), 4))
    print("Max:", round(y[:, 1].max(), 4))

    print("\nLast input inlet mean (scaled):")
    print(round(X[:, -1, 0].mean(), 4))
    print("Last input inlet mean std:")
    print(round(X[:, -1, 0].std(), 4))
