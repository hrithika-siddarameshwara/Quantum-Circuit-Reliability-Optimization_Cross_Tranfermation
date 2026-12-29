import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# FILES
# ============================================================

TRAIN_FILE = "dataset/environment_c_bitflip_5000.csv"
TEST_FILE = "dataset/paired_quantum_environments_5000.csv"


# ============================================================
# FEATURES
# ============================================================

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = [
    "circuit_type"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "distribution_error"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("REVERSE CROSS-ENVIRONMENT TRANSFER EXPERIMENT")
print("=" * 70)

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("\nTraining environment: C - Bit-flip")
print("Training rows:", len(train_df))

print("\nUnseen test environment: B - Depolarizing")
print("Testing rows:", len(test_df))


# ============================================================
# PREPARE DATA
# ============================================================

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            CATEGORICAL_FEATURES
        )
    ],
    remainder="passthrough"
)


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(name, model):

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", model)
        ]
    )

    # Train ONLY on Environment C
    pipeline.fit(
        X_train,
        y_train
    )

    # Test ONLY on Environment B
    predictions = pipeline.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\n" + "-" * 70)
    print(name)
    print("-" * 70)

    print(f"MAE  : {mae:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"R²   : {r2:.6f}")

    return pipeline, predictions


# ============================================================
# BASELINE
# ============================================================

baseline_prediction = np.full(
    len(y_test),
    y_train.mean()
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_prediction
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_prediction
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_prediction
)

print("\n" + "-" * 70)
print("BASELINE: ENVIRONMENT C MEAN")
print("-" * 70)

print(f"MAE  : {baseline_mae:.6f}")
print(f"RMSE : {baseline_rmse:.6f}")
print(f"R²   : {baseline_r2:.6f}")


# ============================================================
# LINEAR REGRESSION
# ============================================================

linear_model = LinearRegression()

linear_pipeline, linear_predictions = evaluate_model(
    "LINEAR REGRESSION: C → B",
    linear_model
)


# ============================================================
# RANDOM FOREST
# ============================================================

random_forest = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf_pipeline, rf_predictions = evaluate_model(
    "RANDOM FOREST: C → B",
    random_forest
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

results = test_df[
    [
        "circuit_id",
        "circuit_type"
    ]
].copy()

results["actual_B_error"] = y_test.values

results["linear_prediction"] = (
    linear_predictions
)

results["random_forest_prediction"] = (
    rf_predictions
)

results.to_csv(
    "models/transfer_C_to_B_predictions.csv",
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("REVERSE TRANSFER EXPERIMENT COMPLETE")
print("=" * 70)

print("""
Training:
Environment C
Bit-flip noise

Testing:
Environment B
Depolarizing noise

Environment B target values were NOT used during training.
""")

print("Predictions saved to:")
print("models/transfer_C_to_B_predictions.csv")

print("=" * 70)