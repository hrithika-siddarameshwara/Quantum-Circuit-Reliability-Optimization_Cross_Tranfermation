import pandas as pd
import numpy as np


FILE_B = "dataset/paired_quantum_environments_5000.csv"
FILE_C = "dataset/environment_c_bitflip_5000.csv"


print("=" * 60)
print("ENVIRONMENT B vs C VALIDATION")
print("=" * 60)


b = pd.read_csv(FILE_B)
c = pd.read_csv(FILE_C)


# ============================================================
# BASIC VALIDATION
# ============================================================

print("\nEnvironment B shape:", b.shape)
print("Environment C shape:", c.shape)


print("\nMissing values:")
print("B:", b.isna().sum().sum())
print("C:", c.isna().sum().sum())


print("\nUnique circuit IDs:")
print("B:", b["circuit_id"].nunique())
print("C:", c["circuit_id"].nunique())


# ============================================================
# SAME CIRCUITS?
# ============================================================

b_ids = set(b["circuit_id"])
c_ids = set(c["circuit_id"])

print("\nCircuit ID comparison:")
print("IDs in B:", len(b_ids))
print("IDs in C:", len(c_ids))
print("Common IDs:", len(b_ids & c_ids))
print("Only in B:", len(b_ids - c_ids))
print("Only in C:", len(c_ids - b_ids))


# ============================================================
# FEATURE COMPARISON
# ============================================================

features = [
    "circuit_id",
    "seed",
    "circuit_type",
    "n_qubits",
    "total_gates",
    "single_qubit_gates",
    "two_qubit_gates",
    "h_count",
    "rx_count",
    "ry_count",
    "rz_count",
    "cx_count",
    "cp_count",
    "circuit_depth",
    "circuit_size",
]


print("\nChecking whether circuit features match...")

merged = b[
    features
].merge(
    c[features],
    on="circuit_id",
    suffixes=("_B", "_C")
)


numeric_features = [
    "seed",
    "n_qubits",
    "total_gates",
    "single_qubit_gates",
    "two_qubit_gates",
    "h_count",
    "rx_count",
    "ry_count",
    "rz_count",
    "cx_count",
    "cp_count",
    "circuit_depth",
    "circuit_size",
]


mismatches = []

for feature in numeric_features:

    mismatch = (
        merged[f"{feature}_B"]
        !=
        merged[f"{feature}_C"]
    ).sum()

    mismatches.append(
        (feature, mismatch)
    )


print("\nFeature mismatches:")

for feature, count in mismatches:
    print(
        f"{feature:25s}: {count}"
    )


type_mismatch = (
    merged["circuit_type_B"]
    !=
    merged["circuit_type_C"]
).sum()

print(
    f"{'circuit_type':25s}: {type_mismatch}"
)


# ============================================================
# TARGET COMPARISON
# ============================================================

print("\n" + "-" * 60)
print("TARGET STATISTICS")
print("-" * 60)

print("\nEnvironment B:")
print(
    b["distribution_error"].describe()
)

print("\nEnvironment C:")
print(
    c["distribution_error"].describe()
)


# ============================================================
# CORRELATION
# ============================================================

print("\n" + "-" * 60)
print("FEATURE CORRELATION WITH TARGET")
print("-" * 60)

for feature in numeric_features[2:]:

    correlation = c[
        feature
    ].corr(
        c["distribution_error"]
    )

    print(
        f"{feature:25s}: {correlation:.6f}"
    )


# ============================================================
# CIRCUIT TYPE
# ============================================================

print("\n" + "-" * 60)
print("ENVIRONMENT C BY CIRCUIT TYPE")
print("-" * 60)

print(
    c.groupby("circuit_type")[
        "distribution_error"
    ].agg([
        "count",
        "mean",
        "std",
        "min",
        "max"
    ])
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("VALIDATION COMPLETE")
print("=" * 60)