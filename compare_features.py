import pandas as pd

files = {
    "Transpilation": "dataset/QSBench_Transpilation_5000.csv",
    "Device": "dataset/QSBench_Device_2048.csv",
    "Amplitude": "dataset/QSBench_Amplitude_5000.csv"
}

datasets = {}

for name, file in files.items():
    print(f"\nLoading {name}...")
    datasets[name] = pd.read_csv(file)

print("\n======================================")
print("DATASET FEATURE COMPARISON")
print("======================================")

for name, df in datasets.items():
    print(f"\n{name}")
    print("-" * 40)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

# Find columns common to all datasets
common_columns = set(datasets["Transpilation"].columns)

for df in datasets.values():
    common_columns &= set(df.columns)

common_columns = sorted(common_columns)

print("\n======================================")
print("COMMON COLUMNS")
print("======================================")

print("Number of common columns:", len(common_columns))

for column in common_columns:
    print(column)

# Important ML-related columns
important_columns = [
    "n_qubits",
    "depth",
    "total_gates",
    "single_qubit_gates",
    "two_qubit_gates",
    "cx_count",
    "h_count",
    "rx_count",
    "ry_count",
    "rz_count",
    "gate_entropy",
    "meyer_wallach",
    "noise_type",
    "noise_prob",
    "backend_device",
    "error_Z_global",
    "error_X_global",
    "error_Y_global"
]

print("\n======================================")
print("IMPORTANT COLUMN AVAILABILITY")
print("======================================")

for column in important_columns:
    print(f"\n{column}")

    for name, df in datasets.items():
        if column in df.columns:
            print(f"  {name}: YES")
        else:
            print(f"  {name}: NO")