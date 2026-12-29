import pandas as pd
from sklearn.feature_selection import mutual_info_regression

# ==========================================
# LOAD DATA
# ==========================================

FILE = "preprocessing/data/source_transpilation.csv"

data = pd.read_csv(FILE)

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

X = data[FEATURES]
y = data[TARGET]


# ==========================================
# CORRELATION ANALYSIS
# ==========================================

correlations = X.corrwith(y)

print("\n======================================")
print("FEATURE-TARGET CORRELATION")
print("======================================")

print(
    correlations
    .abs()
    .sort_values(ascending=False)
)


# ==========================================
# MUTUAL INFORMATION
# ==========================================

mi = mutual_info_regression(
    X,
    y,
    random_state=42
)

mi_results = pd.DataFrame({
    "Feature": FEATURES,
    "Mutual_Information": mi
})

mi_results = mi_results.sort_values(
    by="Mutual_Information",
    ascending=False
)


print("\n======================================")
print("MUTUAL INFORMATION")
print("======================================")

print(mi_results.to_string(index=False))