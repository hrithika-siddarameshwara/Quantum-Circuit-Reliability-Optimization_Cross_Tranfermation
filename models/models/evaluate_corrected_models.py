from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "B_Depolarizing": DATASET_DIR / "corrected_environment_b_5000.csv",
    "C_BitFlip": DATASET_DIR / "corrected_environment_c_5000.csv",
    "D_Readout": DATASET_DIR / "corrected_environment_d_5000.csv",
}


# ==================================================
# FEATURES AND TARGET
# ==================================================

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = ["circuit_type"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "distribution_error"

N_SPLITS = 10
TEST_SIZE = 0.25
BASE_SEED = 42


# ==================================================
# PREPROCESSING
# ==================================================

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


# ==================================================
# METRICS
# ==================================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


# ==================================================
# EVALUATE ONE ENVIRONMENT
# ==================================================

def evaluate_environment(environment_name, dataset_path):

    print("\n" + "=" * 70)
    print(f"EVALUATING: {environment_name}")
    print("=" * 70)

    df = pd.read_csv(dataset_path)

    print(f"Dataset shape: {df.shape}")

    # Verify required columns
    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Separate inputs and target
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Group identical structural feature patterns
    groups = pd.util.hash_pandas_object(
        X,
        index=False
    ).values

    unique_patterns = np.unique(groups)

    print(
        f"Unique structural feature patterns: "
        f"{len(unique_patterns)}"
    )

    splitter = GroupShuffleSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE,
        random_state=BASE_SEED,
    )

    results = []

    # Repeat grouped evaluation
    for split_number, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups=groups),
        start=1,
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        train_groups = groups[train_idx]
        test_groups = groups[test_idx]

        # Verify no structural pattern leakage
        overlap = set(train_groups).intersection(
            set(test_groups)
        )

        if overlap:
            raise ValueError(
                f"Feature-pattern leakage detected in split {split_number}"
            )

        # ------------------------------------------
        # LINEAR REGRESSION
        # ------------------------------------------

        linear_model = Pipeline(
            steps=[
                (
                    "preprocessing",
                    create_preprocessor(),
                ),
                (
                    "model",
                    LinearRegression(),
                ),
            ]
        )

        linear_model.fit(
            X_train,
            y_train,
        )

        linear_predictions = linear_model.predict(
            X_test,
        )

        linear_metrics = calculate_metrics(
            y_test,
            linear_predictions,
        )

        # ------------------------------------------
        # RANDOM FOREST
        # ------------------------------------------

        rf_model = Pipeline(
            steps=[
                (
                    "preprocessing",
                    create_preprocessor(),
                ),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        random_state=BASE_SEED + split_number,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        rf_model.fit(
            X_train,
            y_train,
        )

        rf_predictions = rf_model.predict(
            X_test,
        )

        rf_metrics = calculate_metrics(
            y_test,
            rf_predictions,
        )

        # ------------------------------------------
        # MEAN BASELINE
        # ------------------------------------------

        baseline_prediction = np.full(
            len(y_test),
            y_train.mean(),
        )

        baseline_metrics = calculate_metrics(
            y_test,
            baseline_prediction,
        )

        # ------------------------------------------
        # STORE RESULTS
        # ------------------------------------------

        model_results = [
            ("LinearRegression", linear_metrics),
            ("RandomForest", rf_metrics),
            ("MeanBaseline", baseline_metrics),
        ]

        for model_name, metrics in model_results:

            results.append({
                "environment": environment_name,
                "split": split_number,
                "model": model_name,
                "train_size": len(train_idx),
                "test_size": len(test_idx),
                "train_unique_patterns": len(
                    np.unique(train_groups)
                ),
                "test_unique_patterns": len(
                    np.unique(test_groups)
                ),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
            })

        print(
            f"Split {split_number:02d}/{N_SPLITS} | "
            f"LR MAE={linear_metrics['MAE']:.5f} | "
            f"RF MAE={rf_metrics['MAE']:.5f} | "
            f"Baseline MAE={baseline_metrics['MAE']:.5f}"
        )

    return results


# ==================================================
# MAIN
# ==================================================

def main():

    all_results = []

    # Evaluate all three environments
    for environment_name, dataset_path in DATASETS.items():

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        environment_results = evaluate_environment(
            environment_name,
            dataset_path,
        )

        all_results.extend(
            environment_results
        )

    # ----------------------------------------------
    # DETAILED RESULTS
    # ----------------------------------------------

    detailed_df = pd.DataFrame(
        all_results
    )

    detailed_path = (
        RESULTS_DIR
        / "corrected_model_evaluation_10splits.csv"
    )

    detailed_df.to_csv(
        detailed_path,
        index=False,
    )

    # ----------------------------------------------
    # SUMMARY RESULTS
    # ----------------------------------------------

    summary_df = (
        detailed_df
        .groupby(["environment", "model"])
        .agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
        )
        .reset_index()
    )

    summary_path = (
        RESULTS_DIR
        / "corrected_model_evaluation_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # ----------------------------------------------
    # DISPLAY SUMMARY
    # ----------------------------------------------

    print("\n\n" + "=" * 80)
    print("FINAL SUMMARY — CORRECTED DATASETS")
    print("=" * 80)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    print("\nFiles saved:")
    print(f"Detailed results: {detailed_path}")
    print(f"Summary results:  {summary_path}")

    print("\nEvaluation completed successfully!")


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()