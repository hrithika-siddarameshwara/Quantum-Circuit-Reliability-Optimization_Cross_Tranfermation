import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = "dataset/paired_quantum_environments_5000.csv"

TARGET = "distribution_error"


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("ML BASELINE EXPERIMENT")
print("=" * 60)

df = pd.read_csv(DATA_FILE)

print(f"\nDataset shape: {df.shape}")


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


X = df[FEATURES]
y = df[TARGET]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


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
# FUNCTION TO EVALUATE MODEL
# ============================================================

def evaluate_model(name, model):

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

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

    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    print(f"MAE  : {mae:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"R²   : {r2:.6f}")

    return pipeline


# ============================================================
# MODEL 1: LINEAR REGRESSION
# ============================================================

linear_model = LinearRegression()

linear_pipeline = evaluate_model(
    "Linear Regression",
    linear_model
)


# ============================================================
# MODEL 2: RANDOM FOREST
# ============================================================

random_forest = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf_pipeline = evaluate_model(
    "Random Forest",
    random_forest
)


# ============================================================
# BASELINE: PREDICT THE MEAN
# ============================================================

mean_prediction = np.full(
    len(y_test),
    y_train.mean()
)

baseline_mae = mean_absolute_error(
    y_test,
    mean_prediction
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        mean_prediction
    )
)

baseline_r2 = r2_score(
    y_test,
    mean_prediction
)

print("\n" + "-" * 60)
print("MEAN PREDICTION BASELINE")
print("-" * 60)

print(f"MAE  : {baseline_mae:.6f}")
print(f"RMSE : {baseline_rmse:.6f}")
print(f"R²   : {baseline_r2:.6f}")


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

rf_model = rf_pipeline.named_steps["model"]

categorical_encoder = (
    rf_pipeline
    .named_steps["preprocessing"]
    .named_transformers_["categorical"]
)

category_names = list(
    categorical_encoder.get_feature_names_out(
        CATEGORICAL_FEATURES
    )
)

feature_names = (
    category_names +
    NUMERIC_FEATURES
)

importance = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

print("\n" + "=" * 60)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 60)

print(
    importance_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

importance_df.to_csv(
    "models/feature_importance.csv",
    index=False
)

print("\nFeature importance saved to:")
print("models/feature_importance.csv")

print("\n" + "=" * 60)
print("BASELINE EXPERIMENT COMPLETE")
print("=" * 60)