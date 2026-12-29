import pandas as pd
import os

SOURCE_FILE = "dataset/QSBench_Transpilation_5000.csv"
TARGET_FILE = "dataset/QSBench_Device_2048.csv"

FEATURES = [
    "total_gates",
    "single_qubit_gates",
    "two_qubit_gates",
    "cx_count",
    "h_count",
    "rx_count",
    "ry_count",
    "rz_count",
    "gate_entropy",
    "meyer_wallach"
]

TARGET = "error_Z_global"

print("Loading datasets...")

source = pd.read_csv(SOURCE_FILE)
target = pd.read_csv(TARGET_FILE)

print("Source rows:", len(source))
print("Target rows:", len(target))

# Keep only required columns
source_clean = source[FEATURES + [TARGET]].copy()
target_clean = target[FEATURES + [TARGET]].copy()

# Check missing values
print("\nSource missing values:")
print(source_clean.isnull().sum())

print("\nTarget missing values:")
print(target_clean.isnull().sum())

# Create processed-data directory
os.makedirs("preprocessing/data", exist_ok=True)

# Save cleaned datasets
source_clean.to_csv(
    "preprocessing/data/source_transpilation.csv",
    index=False
)

target_clean.to_csv(
    "preprocessing/data/target_device.csv",
    index=False
)

print("\n======================================")
print("PREPROCESSING COMPLETE")
print("======================================")

print("Source shape:", source_clean.shape)
print("Target shape:", target_clean.shape)

print("\nFeatures:")
for feature in FEATURES:
    print("-", feature)

print("\nTarget:")
print("-", TARGET)