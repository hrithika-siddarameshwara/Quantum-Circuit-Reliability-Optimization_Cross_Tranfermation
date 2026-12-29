from datasets import load_dataset
import os

print("Loading QSBench Amplitude dataset...")

dataset = load_dataset(
    "QSBench/QSBench-Amplitude-v1.0.0-demo"
)

df = dataset["train"].to_pandas()

print("\nDataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))

os.makedirs("dataset", exist_ok=True)

output_file = "dataset/QSBench_Amplitude_5000.csv"

df.to_csv(output_file, index=False)

print("\nDataset saved successfully!")
print("File:", output_file)
print("Rows saved:", len(df))
print("Columns saved:", len(df.columns))