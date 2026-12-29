from datasets import load_dataset
import os

print("Loading QSBench dataset...")

dataset = load_dataset(
    "QSBench/QSBench-Transpilation-v1.0.0-demo"
)

df = dataset["train"].to_pandas()

print("\nDataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# Create dataset folder
os.makedirs("dataset", exist_ok=True)

# Save complete dataset
output_file = "dataset/QSBench_Transpilation_5000.csv"

df.to_csv(output_file, index=False)

print("\nDataset saved successfully!")
print("File:", output_file)
print("Rows saved:", len(df))
print("Columns saved:", len(df.columns))