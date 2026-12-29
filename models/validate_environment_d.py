import pandas as pd


B_FILE = "dataset/paired_quantum_environments_5000.csv"
D_FILE = "dataset/environment_d_readout_5000.csv"


print("=" * 60)
print("ENVIRONMENT B vs D VALIDATION")
print("=" * 60)

b = pd.read_csv(B_FILE)
d = pd.read_csv(D_FILE)


print("\nDataset shapes:")
print("B:", b.shape)
print("D:", d.shape)


print("\nMissing values:")
print("B:", b.isna().sum().sum())
print("D:", d.isna().sum().sum())


print("\nUnique circuit IDs:")
print("B:", b["circuit_id"].nunique())
print("D:", d["circuit_id"].nunique())


# ============================================================
# CIRCUIT ID CHECK
# ============================================================

b_ids = set(b["circuit_id"])
d_ids = set(d["circuit_id"])

print("\nCircuit ID comparison:")
print("IDs in B:", len(b_ids))
print("IDs in D:", len(d_ids))
print("Common IDs:", len(b_ids & d_ids))
print("Only in B:", len(b_ids - d_ids))
print("Only in D:", len(d_ids - b_ids))


# ============================================================
# FEATURE CHECK
# ============================================================

features = [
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


merged = b[
    ["circuit_id", "circuit_type"] + features
].merge(
    d[
        ["circuit_id", "circuit_type"] + features
    ],
    on="circuit_id",
    suffixes=("_B", "_D")
)


print("\nFeature mismatches:")

for feature in features:

    mismatch = (
        merged[f"{feature}_B"]
        != merged[f"{feature}_D"]
    ).sum()

    print(
        f"{feature:25s}: {mismatch}"
    )


type_mismatch = (
    merged["circuit_type_B"]
    != merged["circuit_type_D"]
).sum()

print(
    f"{'circuit_type':25s}: {type_mismatch}"
)


# ============================================================
# TARGET STATISTICS
# ============================================================

print("\n" + "-" * 60)
print("TARGET STATISTICS")
print("-" * 60)

print("\nEnvironment B:")
print(
    b["distribution_error"].describe()
)

print("\nEnvironment D:")
print(
    d["distribution_error"].describe()
)


# ============================================================
# CORRELATIONS
# ============================================================

numeric_features = [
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


print("\n" + "-" * 60)
print("ENVIRONMENT D CORRELATIONS")
print("-" * 60)

for feature in numeric_features:

    correlation = d[
        feature
    ].corr(
        d["distribution_error"]
    )

    print(
        f"{feature:25s}: {correlation:.6f}"
    )


# ============================================================
# BY CIRCUIT TYPE
# ============================================================

print("\n" + "-" * 60)
print("ENVIRONMENT D BY CIRCUIT TYPE")
print("-" * 60)

print(
    d.groupby("circuit_type")[
        "distribution_error"
    ].agg([
        "count",
        "mean",
        "std",
        "min",
        "max"
    ])
)


print("\n" + "=" * 60)
print("VALIDATION COMPLETE")
print("=" * 60)