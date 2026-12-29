
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "dataset" / "optimization_environment_results.csv"

PREDICTION_OUTPUT = ROOT / "models" / "optimization_selector_predictions.csv"

MODEL_OUTPUT = ROOT / "models" / "optimization_selector_model.joblib"

SEED = 42

ENVIRONMENTS = {
    "B": "error_environment_B",
    "C": "error_environment_C",
    "D": "error_environment_D"
}


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("ML-BASED QUANTUM OPTIMIZATION SELECTOR")
print("=" * 70)

df = pd.read_csv(INPUT_PATH)

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# DATA VALIDATION
# ============================================================

required_columns = [
    "circuit_id",
    "circuit_type",
    "seed",
    "optimization_level",
    "gate_count",
    "circuit_depth",
    "two_qubit_gates",
    *ENVIRONMENTS.values()
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values found in required dataset columns."
    )

if df.duplicated(
    ["circuit_id", "optimization_level"]
).any():
    raise ValueError(
        "Duplicate circuit_id and optimization_level combinations found."
    )

expected_levels = {0, 1, 2, 3}

if set(df["optimization_level"].unique()) != expected_levels:
    raise ValueError(
        "Dataset must contain optimization levels 0, 1, 2 and 3."
    )

print("\nDataset validation passed.")


# ============================================================
# CONVERT DATA TO LONG FORMAT
# ============================================================

records = []

for _, row in df.iterrows():

    for environment, error_column in ENVIRONMENTS.items():

        records.append({
            "circuit_id": row["circuit_id"],
            "circuit_type": row["circuit_type"],
            "seed": row["seed"],
            "optimization_level": row["optimization_level"],
            "gate_count": row["gate_count"],
            "circuit_depth": row["circuit_depth"],
            "two_qubit_gates": row["two_qubit_gates"],
            "environment": environment,
            "distribution_error": row[error_column]
        })


long_df = pd.DataFrame(records)

print("\nLong-format dataset:")
print(long_df.shape)

print("\nEnvironment counts:")
print(long_df["environment"].value_counts())


# ============================================================
# ENVIRONMENT INFORMATION
# ============================================================

environment_map = {

    "B": {
        "gate_noise_1q": 0.01,
        "gate_noise_2q": 0.03,
        "readout_noise": 0.0
    },

    "C": {
        "gate_noise_1q": 0.01,
        "gate_noise_2q": 0.03,
        "readout_noise": 0.0
    },

    "D": {
        "gate_noise_1q": 0.0,
        "gate_noise_2q": 0.0,
        "readout_noise": 1.0
    }
}


long_df["gate_noise_1q"] = (
    long_df["environment"]
    .map(lambda x: environment_map[x]["gate_noise_1q"])
)

long_df["gate_noise_2q"] = (
    long_df["environment"]
    .map(lambda x: environment_map[x]["gate_noise_2q"])
)

long_df["readout_noise"] = (
    long_df["environment"]
    .map(lambda x: environment_map[x]["readout_noise"])
)


# ============================================================
# SPLIT BY CIRCUIT ID
# ============================================================

unique_circuits = long_df["circuit_id"].unique().copy()

rng = np.random.default_rng(SEED)
rng.shuffle(unique_circuits)

split_index = int(0.80 * len(unique_circuits))

train_circuits = unique_circuits[:split_index]
test_circuits = unique_circuits[split_index:]

train_df = long_df[
    long_df["circuit_id"].isin(train_circuits)
].copy()

test_df = long_df[
    long_df["circuit_id"].isin(test_circuits)
].copy()


print("\nCircuit-level split:")
print("Training circuits:", len(train_circuits))
print("Testing circuits :", len(test_circuits))
print("Training rows:", len(train_df))
print("Testing rows :", len(test_df))


# Verify no circuit leakage

assert set(train_circuits).isdisjoint(
    set(test_circuits)
)

assert len(test_df) == len(test_circuits) * 3 * 4

print("\nCircuit-level split verification passed.")


# ============================================================
# FEATURES
# ============================================================

features = [
    "circuit_type",
    "optimization_level",
    "gate_count",
    "circuit_depth",
    "two_qubit_gates",
    "environment",
    "gate_noise_1q",
    "gate_noise_2q",
    "readout_noise"
]

target = "distribution_error"

categorical_features = [
    "circuit_type",
    "environment"
]

numeric_features = [
    feature
    for feature in features
    if feature not in categorical_features
]


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            "passthrough",
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=300,
    random_state=SEED,
    n_jobs=-1,
    min_samples_leaf=2
)


pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            model
        )
    ]
)


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING OPTIMIZATION PERFORMANCE MODEL")
print("=" * 70)

pipeline.fit(
    train_df[features],
    train_df[target]
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

test_df["predicted_error"] = pipeline.predict(
    test_df[features]
)


# ============================================================
# REGRESSION METRICS
# ============================================================

mae = mean_absolute_error(
    test_df[target],
    test_df["predicted_error"]
)

rmse = np.sqrt(
    mean_squared_error(
        test_df[target],
        test_df["predicted_error"]
    )
)

r2 = r2_score(
    test_df[target],
    test_df["predicted_error"]
)

print("\nOverall prediction performance:")
print(f"MAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R2   : {r2:.6f}")


# ============================================================
# SELECT PREDICTED BEST OPTIMIZATION LEVEL
# ============================================================

predicted_best = (
    test_df
    .sort_values(
        [
            "circuit_id",
            "environment",
            "predicted_error",
            "optimization_level"
        ],
        kind="mergesort"
    )
    .drop_duplicates(
        subset=["circuit_id", "environment"],
        keep="first"
    )
)

predicted_best = predicted_best[
    [
        "circuit_id",
        "environment",
        "optimization_level",
        "predicted_error"
    ]
].copy()

predicted_best = predicted_best.rename(
    columns={
        "optimization_level": "predicted_best_level"
    }
)


# ============================================================
# SELECT ACTUAL BEST OPTIMIZATION LEVEL
# ============================================================

actual_best = (
    test_df
    .sort_values(
        [
            "circuit_id",
            "environment",
            "distribution_error",
            "optimization_level"
        ],
        kind="mergesort"
    )
    .drop_duplicates(
        subset=["circuit_id", "environment"],
        keep="first"
    )
)

actual_best = actual_best[
    [
        "circuit_id",
        "environment",
        "optimization_level",
        "distribution_error"
    ]
].copy()

actual_best = actual_best.rename(
    columns={
        "optimization_level": "actual_best_level"
    }
)


# ============================================================
# VERIFY ACTUAL AND PREDICTED SELECTIONS
# ============================================================

assert not actual_best.duplicated(
    ["circuit_id", "environment"]
).any()

assert not predicted_best.duplicated(
    ["circuit_id", "environment"]
).any()

comparison = predicted_best.merge(
    actual_best,
    on=[
        "circuit_id",
        "environment"
    ],
    how="inner",
    validate="one_to_one"
)

expected_rows = len(test_circuits) * 3

if len(comparison) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} comparison rows, "
        f"but found {len(comparison)}."
    )

comparison["correct_selection"] = (
    comparison["predicted_best_level"]
    == comparison["actual_best_level"]
)


# ============================================================
# OPTIMIZATION SELECTION RESULTS
# ============================================================

selection_accuracy = (
    comparison["correct_selection"].mean()
)

print("\n" + "=" * 70)
print("OPTIMIZATION SELECTION RESULTS")
print("=" * 70)

print(
    f"\nOverall selection accuracy: "
    f"{selection_accuracy:.4f}"
)

print(
    f"Overall selection accuracy (%): "
    f"{selection_accuracy * 100:.2f}%"
)


# ============================================================
# SELECTION ACCURACY BY ENVIRONMENT
# ============================================================

print("\nSelection accuracy by environment:")

environment_accuracy = (
    comparison
    .groupby("environment")["correct_selection"]
    .mean()
)

print((environment_accuracy * 100).round(2))


# ============================================================
# ACTUAL OPTIMIZATION DISTRIBUTION
# ============================================================

print("\nActual best optimization level:")

print(
    comparison["actual_best_level"]
    .value_counts()
    .sort_index()
)


# ============================================================
# PREDICTED OPTIMIZATION DISTRIBUTION
# ============================================================

print("\nPredicted best optimization level:")

print(
    comparison["predicted_best_level"]
    .value_counts()
    .sort_index()
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\nConfusion matrix:")

confusion = pd.crosstab(
    comparison["actual_best_level"],
    comparison["predicted_best_level"],
    rownames=["Actual"],
    colnames=["Predicted"],
    dropna=False
).reindex(
    index=[0, 1, 2, 3],
    columns=[0, 1, 2, 3],
    fill_value=0
)

print(confusion)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

comparison.to_csv(
    PREDICTION_OUTPUT,
    index=False
)

print("\nPredictions saved to:")
print(PREDICTION_OUTPUT)


# ============================================================
# SAVE TRAINED MODEL
# ============================================================

joblib.dump(
    pipeline,
    MODEL_OUTPUT
)

print("\nTrained model saved to:")
print(MODEL_OUTPUT)


# ============================================================
# FINAL VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL VERIFICATION")
print("=" * 70)

print("Dataset circuits:", df["circuit_id"].nunique())
print("Training circuits:", len(train_circuits))
print("Testing circuits:", len(test_circuits))
print("Comparison rows:", len(comparison))

print(
    "Duplicate circuit-environment pairs:",
    comparison.duplicated(
        ["circuit_id", "environment"]
    ).sum()
)

print("\n" + "=" * 70)
print("OPTIMIZATION SELECTOR COMPLETE")
print("=" * 70)
