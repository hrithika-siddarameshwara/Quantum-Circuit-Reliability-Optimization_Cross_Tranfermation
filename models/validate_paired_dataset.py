import pandas as pd
import json
import numpy as np


DATA_PATH = "dataset/paired_quantum_environments_5000.csv"

df = pd.read_csv(DATA_PATH)


print("=" * 60)
print("PAIRED DATASET VALIDATION")
print("=" * 60)


# ------------------------------------------------------------
# 1. Basic information
# ------------------------------------------------------------

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
for column in df.columns:
    print("-", column)


# ------------------------------------------------------------
# 2. Missing values
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("MISSING VALUES")
print("-" * 60)

missing = df.isnull().sum()

print(
    missing[missing > 0]
)

if missing.sum() == 0:
    print("No missing values.")


# ------------------------------------------------------------
# 3. Circuit IDs
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("CIRCUIT ID VALIDATION")
print("-" * 60)

print("Total rows:", len(df))
print("Unique circuit IDs:", df["circuit_id"].nunique())

duplicates = df["circuit_id"].duplicated().sum()

print("Duplicate circuit IDs:", duplicates)


# ------------------------------------------------------------
# 4. Circuit types
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("CIRCUIT TYPE DISTRIBUTION")
print("-" * 60)

print(
    df["circuit_type"].value_counts()
)


# ------------------------------------------------------------
# 5. Environment validation
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("ENVIRONMENT VALIDATION")
print("-" * 60)

print(
    "Environment A:",
    df["environment_A"].unique()
)

print(
    "Environment B:",
    df["environment_B"].unique()
)

print(
    "Noise A:",
    df["noise_A"].unique()
)

print(
    "Noise B 1Q:",
    df["noise_B_1q"].unique()
)

print(
    "Noise B 2Q:",
    df["noise_B_2q"].unique()
)


# ------------------------------------------------------------
# 6. Shots
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("SHOT VALIDATION")
print("-" * 60)

print(
    df["shots"].value_counts()
)


# ------------------------------------------------------------
# 7. Target statistics
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("TARGET STATISTICS")
print("-" * 60)

print(
    df["distribution_error"].describe()
)


# ------------------------------------------------------------
# 8. Target range validation
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("TARGET RANGE")
print("-" * 60)

print(
    "Minimum:",
    df["distribution_error"].min()
)

print(
    "Maximum:",
    df["distribution_error"].max()
)

invalid_target = (
    (df["distribution_error"] < 0) |
    (df["distribution_error"] > 1)
).sum()

print(
    "Invalid target values:",
    invalid_target
)


# ------------------------------------------------------------
# 9. Circuit feature statistics
# ------------------------------------------------------------

feature_columns = [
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
    "circuit_size"
]

print("\n" + "-" * 60)
print("CIRCUIT FEATURE STATISTICS")
print("-" * 60)

print(
    df[feature_columns].describe().T
)


# ------------------------------------------------------------
# 10. Correlation with target
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("CORRELATION WITH DISTRIBUTION ERROR")
print("-" * 60)

correlations = (
    df[feature_columns + ["distribution_error"]]
    .corr()["distribution_error"]
    .drop("distribution_error")
    .abs()
    .sort_values(ascending=False)
)

for feature, value in correlations.items():

    print(
        f"{feature:25s} {value:.6f}"
    )


# ------------------------------------------------------------
# 11. Circuit-type target analysis
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("ERROR BY CIRCUIT TYPE")
print("-" * 60)

type_stats = (
    df.groupby("circuit_type")["distribution_error"]
    .agg(
        count="count",
        mean="mean",
        std="std",
        minimum="min",
        maximum="max"
    )
)

print(type_stats)


# ------------------------------------------------------------
# 12. Validate measurement counts
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("MEASUREMENT COUNT VALIDATION")
print("-" * 60)


def count_shots(value):

    try:
        counts = json.loads(value)

        return sum(
            counts.values()
        )

    except Exception:
        return -1


clean_shots = df["clean_counts"].apply(
    count_shots
)

noisy_shots = df["noisy_counts"].apply(
    count_shots
)


print(
    "Clean results with 1024 shots:",
    (clean_shots == 1024).sum(),
    "/",
    len(df)
)

print(
    "Noisy results with 1024 shots:",
    (noisy_shots == 1024).sum(),
    "/",
    len(df)
)


# ------------------------------------------------------------
# 13. Final result
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("VALIDATION COMPLETE")
print("=" * 60)