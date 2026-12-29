import pandas as pd

FILE = "dataset/QSBench_Device_2048.csv"

data = pd.read_csv(FILE)

print("======================================")
print("DEVICE DATASET ANALYSIS")
print("======================================")

print("Shape:", data.shape)


# ======================================
# ENVIRONMENT
# ======================================

print("\n======================================")
print("ENVIRONMENT")
print("======================================")

print("\nNoise type:")
print(data["noise_type"].value_counts())

print("\nNoise probability:")
print(data["noise_prob"].value_counts())

print("\nShots:")
print(data["shots"].value_counts())

print("\nBackend:")
print(data["backend_device"].value_counts())

print("\nPrecision:")
print(data["precision_mode"].value_counts())


# ======================================
# CIRCUIT TYPES
# ======================================

print("\n======================================")
print("CIRCUIT TYPES")
print("======================================")

print(data["circuit_type_resolved"].value_counts())


# ======================================
# ERROR STATISTICS
# ======================================

print("\n======================================")
print("ERROR STATISTICS")
print("======================================")

error_columns = [
    "error_Z_global",
    "error_X_global",
    "error_Y_global"
]

print(data[error_columns].describe())


# ======================================
# CORRELATION WITH BASIC FEATURES
# ======================================

print("\n======================================")
print("FEATURE-TARGET CORRELATION")
print("======================================")

features = [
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

print(
    data[features + ["error_Z_global"]]
    .corr()["error_Z_global"]
    .drop("error_Z_global")
    .sort_values(key=abs, ascending=False)
)