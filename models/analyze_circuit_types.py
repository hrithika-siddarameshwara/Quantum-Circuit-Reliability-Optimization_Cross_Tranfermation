import pandas as pd

FILE = "dataset/QSBench_Transpilation_5000.csv"

data = pd.read_csv(FILE)

TYPE_COLUMN = "circuit_type_resolved"
TARGET = "error_Z_global"


# ======================================
# CIRCUIT TYPE ANALYSIS
# ======================================

print("======================================")
print("CIRCUIT TYPE ANALYSIS")
print("======================================")

print("\nCircuit counts:")
print(data[TYPE_COLUMN].value_counts())


# ======================================
# ERROR BY CIRCUIT TYPE
# ======================================

print("\n======================================")
print("ERROR BY CIRCUIT TYPE")
print("======================================")

result = (
    data.groupby(TYPE_COLUMN)[TARGET]
    .agg(["count", "mean", "std", "min", "max"])
    .sort_values("std", ascending=False)
)

print(result)


# ======================================
# ABSOLUTE ERROR BY CIRCUIT TYPE
# ======================================

print("\n======================================")
print("ABSOLUTE ERROR BY CIRCUIT TYPE")
print("======================================")

data["absolute_error"] = data[TARGET].abs()

result_abs = (
    data.groupby(TYPE_COLUMN)["absolute_error"]
    .agg(["count", "mean", "std", "min", "max"])
    .sort_values("mean", ascending=False)
)

print(result_abs)