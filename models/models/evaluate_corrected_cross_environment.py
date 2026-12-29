import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)


DATASETS = {
    "B_Depolarizing": DATASET_DIR / "corrected_environment_b_5000.csv",
    "C_BitFlip": DATASET_DIR / "corrected_environment_c_5000.csv",
    "D_Readout": DATASET_DIR / "corrected_environment_d_5000.csv",
}


# ============================================================
# FEATURES
# ============================================================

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
ID_COLUMN = "circuit_id"

N_SPLITS = 10
TEST_SIZE = 0.25
BASE_SEED = 42


# ============================================================
# LOAD DATA
# ============================================================

def load_datasets():

    datasets = {}

    for env_name, file_path in DATASETS.items():

        print(f"Loading {env_name}...")

        df = pd.read_csv(file_path)

        required_columns = (
            [ID_COLUMN]
            + FEATURES
            + [TARGET]
        )

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{env_name} is missing columns: {missing}"
            )

        df = df[
            [ID_COLUMN] + FEATURES + [TARGET]
        ].copy()

        df = df.sort_values(ID_COLUMN).reset_index(drop=True)

        datasets[env_name] = df

        print(f"{env_name}: {df.shape}")

    return datasets


# ============================================================
# VALIDATE MATCHED CIRCUITS
# ============================================================

def validate_datasets(datasets):

    print("\n" + "=" * 70)
    print("VALIDATING CIRCUIT ALIGNMENT")
    print("=" * 70)

    reference_name = list(datasets.keys())[0]
    reference = datasets[reference_name]

    for env_name, df in datasets.items():

        if len(df) != len(reference):
            raise ValueError(
                f"Row count mismatch: {env_name}"
            )

        if not np.array_equal(
            reference[ID_COLUMN].values,
            df[ID_COLUMN].values
        ):
            raise ValueError(
                f"Circuit ID mismatch between "
                f"{reference_name} and {env_name}"
            )

        for feature in FEATURES:

            if not reference[feature].equals(df[feature]):
                raise ValueError(
                    f"Feature mismatch: {feature} "
                    f"between {reference_name} and {env_name}"
                )

        print(
            f"PASS: {env_name} contains the same "
            f"circuit IDs and structural features."
        )

    print("\nAll environments successfully aligned.")


# ============================================================
# PREPROCESSOR
# ============================================================

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
        ],
        remainder="drop"
    )


# ============================================================
# GROUPS
# Prevent identical structural patterns leaking
# ============================================================

def create_groups(X):

    return pd.util.hash_pandas_object(
        X,
        index=False
    ).values


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "MAE": mean_absolute_error(
            y_true,
            y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_true,
                y_pred
            )
        ),

        "R2": r2_score(
            y_true,
            y_pred
        ),
    }


# ============================================================
# CROSS-ENVIRONMENT EVALUATION
# ============================================================

def evaluate_transfer(
    source_name,
    target_name,
    source_df,
    target_df
):

    print("\n" + "=" * 80)
    print(f"TRANSFER: {source_name} --> {target_name}")
    print("=" * 80)

    X_source = source_df[FEATURES]
    y_source = source_df[TARGET]

    X_target = target_df[FEATURES]
    y_target = target_df[TARGET]

    groups = create_groups(X_source)

    splitter = GroupShuffleSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE,
        random_state=BASE_SEED
    )

    results = []

    for split_number, (train_idx, test_idx) in enumerate(
        splitter.split(X_source, y_source, groups),
        start=1
    ):

        X_train = X_source.iloc[train_idx]
        y_train = y_source.iloc[train_idx]

        # Held-out circuit IDs
        test_ids = source_df.iloc[test_idx][ID_COLUMN]

        # Find the exact same circuits in target environment
        target_test = target_df[
            target_df[ID_COLUMN].isin(test_ids)
        ].copy()

        if len(target_test) != len(test_idx):
            raise ValueError(
                "Target environment test IDs do not match!"
            )

        X_test = target_test[FEATURES]
        y_test = target_test[TARGET]

        # Verify no structural pattern leakage
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])

        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise ValueError(
                "Leakage detected: structural groups overlap."
            )

        # ----------------------------------------------------
        # LINEAR REGRESSION
        # ----------------------------------------------------

        lr_model = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                ("model", LinearRegression())
            ]
        )

        lr_model.fit(
            X_train,
            y_train
        )

        lr_predictions = lr_model.predict(
            X_test
        )

        lr_metrics = calculate_metrics(
            y_test,
            lr_predictions
        )

        # ----------------------------------------------------
        # RANDOM FOREST
        # ----------------------------------------------------

        rf_model = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        random_state=BASE_SEED + split_number,
                        n_jobs=-1
                    )
                )
            ]
        )

        rf_model.fit(
            X_train,
            y_train
        )

        rf_predictions = rf_model.predict(
            X_test
        )

        rf_metrics = calculate_metrics(
            y_test,
            rf_predictions
        )

        # ----------------------------------------------------
        # SOURCE TRAINING MEAN BASELINE
        # ----------------------------------------------------

        baseline_predictions = np.full(
            len(y_test),
            y_train.mean()
        )

        baseline_metrics = calculate_metrics(
            y_test,
            baseline_predictions
        )

        # ----------------------------------------------------
        # SAVE RESULTS
        # ----------------------------------------------------

        for model_name, metrics in [
            ("LinearRegression", lr_metrics),
            ("RandomForest", rf_metrics),
            ("MeanBaseline", baseline_metrics),
        ]:

            results.append({
                "source_environment": source_name,
                "target_environment": target_name,
                "split": split_number,
                "model": model_name,
                "train_size": len(train_idx),
                "test_size": len(test_idx),
                **metrics
            })

        print(
            f"Split {split_number:02d}/{N_SPLITS} | "
            f"LR MAE={lr_metrics['MAE']:.5f} | "
            f"RF MAE={rf_metrics['MAE']:.5f} | "
            f"Baseline MAE={baseline_metrics['MAE']:.5f}"
        )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    datasets = load_datasets()

    validate_datasets(datasets)

    environment_names = list(datasets.keys())

    all_results = []

    # Every direction of transfer
    for source_name in environment_names:

        for target_name in environment_names:

            # Skip same-environment experiments
            if source_name == target_name:
                continue

            transfer_results = evaluate_transfer(
                source_name,
                target_name,
                datasets[source_name],
                datasets[target_name]
            )

            all_results.extend(
                transfer_results
            )

    # ========================================================
    # DETAILED RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        all_results
    )

    detailed_path = (
        RESULTS_DIR
        / "corrected_cross_environment_10splits.csv"
    )

    results_df.to_csv(
        detailed_path,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary_df = (
        results_df
        .groupby(
            [
                "source_environment",
                "target_environment",
                "model"
            ]
        )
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
        / "corrected_cross_environment_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    print("\n")
    print("=" * 100)
    print("FINAL CROSS-ENVIRONMENT SUMMARY")
    print("=" * 100)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print("\nFiles saved:")
    print(f"Detailed results: {detailed_path}")
    print(f"Summary results:  {summary_path}")

    print("\nCross-environment evaluation completed!")


if __name__ == "__main__":
    main()