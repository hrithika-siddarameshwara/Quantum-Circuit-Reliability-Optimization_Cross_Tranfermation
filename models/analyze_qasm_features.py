import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression

DATA_PATH = "preprocessing/data/qasm_structural_features.csv"
TARGET = "error_Z_global"

df = pd.read_csv(DATA_PATH)

qasm_features = [
    "qasm_gate_count",
    "qasm_single_qubit_gates",
    "qasm_two_qubit_gates",
    "qasm_cx_count",
    "qasm_h_count",
    "qasm_rx_count",
    "qasm_ry_count",
    "qasm_rz_count",
    "qasm_unique_gate_types",
    "qasm_unique_qubit_pairs",
    "qasm_max_qubit_degree"
]

print("\n======================================")
print("QASM FEATURE RELATIONSHIP ANALYSIS")
print("======================================")

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df[qasm_features + [TARGET]].isnull().sum())

print("\n--------------------------------------")
print("CORRELATION WITH TARGET")
print("--------------------------------------")

corr = df[qasm_features + [TARGET]].corr()[TARGET].drop(TARGET)

corr = corr.abs().sort_values(ascending=False)

for feature, value in corr.items():
    print(f"{feature:35s} {value:.6f}")

print("\n--------------------------------------")
print("MUTUAL INFORMATION")
print("--------------------------------------")

X = df[qasm_features].fillna(0)
y = df[TARGET]

mi = mutual_info_regression(
    X,
    y,
    random_state=42
)

mi_results = pd.Series(
    mi,
    index=qasm_features
).sort_values(ascending=False)

for feature, value in mi_results.items():
    print(f"{feature:35s} {value:.6f}")

print("\n--------------------------------------")
print("QASM FEATURE STATISTICS")
print("--------------------------------------")

print(df[qasm_features].describe().T)

print("\n======================================")
print("ANALYSIS COMPLETE")
print("======================================")