
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

FULL_RESULTS_PATH = "dataset/optimization_environment_results.csv"

PREDICTIONS_PATH = "models/optimization_selector_predictions.csv"

OUTPUT_PATH = "models/final_optimization_analysis.csv"

ENVIRONMENT_COLUMNS = {
    "B": "error_environment_B",
    "C": "error_environment_C",
    "D": "error_environment_D"
}

OPTIMIZATION_LEVELS = [0, 1, 2, 3]

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CORRECTED OPTIMIZATION SELECTOR ANALYSIS")
print("=" * 70)

full_df = pd.read_csv(FULL_RESULTS_PATH)
pred_df = pd.read_csv(PREDICTIONS_PATH)

print("\nFull dataset:", full_df.shape)
print("Prediction dataset:", pred_df.shape)

# ============================================================
# VALIDATE DATA
# ============================================================

required_full = [
    "circuit_id",
    "optimization_level",
    *ENVIRONMENT_COLUMNS.values()
]

required_predictions = [
    "circuit_id",
    "environment",
    "predicted_best_level",
    "predicted_error"
]

for col in required_full:
    if col not in full_df.columns:
        raise ValueError(f"Missing column in full dataset: {col}")

for col in required_predictions:
    if col not in pred_df.columns:
        raise ValueError(f"Missing prediction column: {col}")

if full_df.duplicated(
    ["circuit_id", "optimization_level"]
).any():
    raise ValueError(
        "Duplicate circuit_id and optimization_level records found."
    )

if pred_df.duplicated(
    ["circuit_id", "environment"]
).any():
    raise ValueError(
        "Duplicate circuit-environment predictions found."
    )

if not set(pred_df["environment"]).issubset(
    ENVIRONMENT_COLUMNS.keys()
):
    raise ValueError("Unknown environment found in predictions.")

if not set(pred_df["predicted_best_level"]).issubset(
    OPTIMIZATION_LEVELS
):
    raise ValueError("Invalid predicted optimization level.")

# ============================================================
# IDENTIFY EVALUATION CIRCUITS
# ============================================================

test_circuits = pred_df["circuit_id"].unique()

print("\nEvaluation circuits:", len(test_circuits))

print(
    "Expected prediction rows:",
    len(test_circuits) * len(ENVIRONMENT_COLUMNS)
)

print("Actual prediction rows:", len(pred_df))

# Only evaluate circuits present in the prediction dataset.
evaluation_df = full_df[
    full_df["circuit_id"].isin(test_circuits)
].copy()

# Check that all four optimization levels exist.
level_counts = (
    evaluation_df
    .groupby("circuit_id")["optimization_level"]
    .agg(["count", "nunique"])
)

if not (
    (level_counts["count"] == 4)
    & (level_counts["nunique"] == 4)
).all():
    raise ValueError(
        "Some evaluation circuits do not contain exactly "
        "four optimization levels."
    )

# ============================================================
# CONVERT ACTUAL RESULTS TO LONG FORMAT
# ============================================================

long_df = evaluation_df.melt(
    id_vars=[
        "circuit_id",
        "optimization_level"
    ],
    value_vars=list(ENVIRONMENT_COLUMNS.values()),
    var_name="error_column",
    value_name="actual_error"
)

reverse_map = {
    value: key
    for key, value in ENVIRONMENT_COLUMNS.items()
}

long_df["environment"] = (
    long_df["error_column"].map(reverse_map)
)

long_df = long_df.drop(columns=["error_column"])

# ============================================================
# FIND ACTUAL BEST LEVEL
# ============================================================

# Tie-breaking rule:
# If errors are equal, choose the lowest optimization level.

actual_best = (
    long_df
    .sort_values(
        [
            "circuit_id",
            "environment",
            "actual_error",
            "optimization_level"
        ],
        kind="mergesort"
    )
    .groupby(
        ["circuit_id", "environment"],
        as_index=False
    )
    .first()
)

actual_best = actual_best.rename(
    columns={
        "optimization_level": "actual_best_level",
        "actual_error": "actual_best_error"
    }
)

# ============================================================
# PREPARE PREDICTIONS
# ============================================================

predicted_df = pred_df[
    [
        "circuit_id",
        "environment",
        "predicted_best_level",
        "predicted_error"
    ]
].copy()

# ============================================================
# GET ACTUAL ERROR OF SELECTED LEVEL
# ============================================================

selected_actual = long_df.merge(
    predicted_df[
        [
            "circuit_id",
            "environment",
            "predicted_best_level"
        ]
    ],
    left_on=[
        "circuit_id",
        "environment",
        "optimization_level"
    ],
    right_on=[
        "circuit_id",
        "environment",
        "predicted_best_level"
    ],
    how="inner",
    validate="one_to_one"
)

selected_actual = selected_actual[
    [
        "circuit_id",
        "environment",
        "actual_error"
    ]
].rename(
    columns={
        "actual_error": "selected_actual_error"
    }
)

# ============================================================
# MERGE RESULTS
# ============================================================

comparison = predicted_df.merge(
    actual_best,
    on=["circuit_id", "environment"],
    how="left",
    validate="one_to_one"
)

comparison = comparison.merge(
    selected_actual,
    on=["circuit_id", "environment"],
    how="left",
    validate="one_to_one"
)

if comparison[
    [
        "actual_best_level",
        "actual_best_error",
        "selected_actual_error"
    ]
].isna().any().any():
    raise ValueError("Missing actual evaluation results.")

# ============================================================
# EXACT SELECTION ACCURACY
# ============================================================

comparison["correct_selection"] = (
    comparison["predicted_best_level"]
    == comparison["actual_best_level"]
)

accuracy = (
    comparison["correct_selection"].mean() * 100
)

print("\n" + "=" * 70)
print("EXACT SELECTION ACCURACY")
print("=" * 70)

print(f"\nSelection accuracy: {accuracy:.2f}%")

# ============================================================
# REGRET CALCULATION
# ============================================================

comparison["regret"] = (
    comparison["selected_actual_error"]
    - comparison["actual_best_error"]
).clip(lower=0)

comparison["relative_regret_percent"] = np.where(
    comparison["actual_best_error"] > 0,
    (
        comparison["regret"]
        / comparison["actual_best_error"]
    ) * 100,
    np.where(
        comparison["regret"] == 0,
        0,
        np.nan
    )
)

# ============================================================
# NEAR-OPTIMAL PERFORMANCE
# ============================================================

comparison["within_1_percent"] = (
    comparison["relative_regret_percent"] <= 1
)

comparison["within_5_percent"] = (
    comparison["relative_regret_percent"] <= 5
)

comparison["within_10_percent"] = (
    comparison["relative_regret_percent"] <= 10
)

print("\n" + "=" * 70)
print("REGRET AND NEAR-OPTIMAL RESULTS")
print("=" * 70)

print(
    f"\nAverage absolute regret: "
    f"{comparison['regret'].mean():.6f}"
)

print(
    f"Median absolute regret: "
    f"{comparison['regret'].median():.6f}"
)

print(
    f"Average relative regret: "
    f"{comparison['relative_regret_percent'].mean():.4f}%"
)

print(
    f"Median relative regret: "
    f"{comparison['relative_regret_percent'].median():.4f}%"
)

print(
    f"Within 1%: "
    f"{comparison['within_1_percent'].mean() * 100:.2f}%"
)

print(
    f"Within 5%: "
    f"{comparison['within_5_percent'].mean() * 100:.2f}%"
)

print(
    f"Within 10%: "
    f"{comparison['within_10_percent'].mean() * 100:.2f}%"
)

# ============================================================
# ENVIRONMENT-WISE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("ENVIRONMENT-WISE RESULTS")
print("=" * 70)

environment_results = (
    comparison
    .groupby("environment")
    .agg(
        selection_accuracy=("correct_selection", "mean"),
        average_regret=("regret", "mean"),
        average_relative_regret=(
            "relative_regret_percent", "mean"
        ),
        within_1_percent=("within_1_percent", "mean"),
        within_5_percent=("within_5_percent", "mean"),
        within_10_percent=("within_10_percent", "mean")
    )
)

percentage_columns = [
    "selection_accuracy",
    "average_relative_regret",
    "within_1_percent",
    "within_5_percent",
    "within_10_percent"
]

environment_results[percentage_columns] *= 100

print(environment_results.round(4))

# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("PREDICTED VS ACTUAL OPTIMIZATION LEVEL")
print("=" * 70)

confusion = pd.crosstab(
    comparison["actual_best_level"],
    comparison["predicted_best_level"]
).reindex(
    index=OPTIMIZATION_LEVELS,
    columns=OPTIMIZATION_LEVELS,
    fill_value=0
)

print(confusion)

# ============================================================
# DIAGNOSTIC: ORIGINAL TRAINING ACCURACY
# ============================================================

print("\n" + "=" * 70)
print("ACCURACY DIAGNOSTIC")
print("=" * 70)

if "correct_selection" in pred_df.columns:

    stored_accuracy = (
        pred_df["correct_selection"].mean() * 100
    )

    print(
        f"Accuracy stored in prediction CSV: "
        f"{stored_accuracy:.2f}%"
    )

    print(
        f"Recalculated accuracy: "
        f"{accuracy:.2f}%"
    )

    print(
        f"Difference: "
        f"{accuracy - stored_accuracy:.2f} percentage points"
    )

else:
    print(
        "Prediction CSV does not contain "
        "the original correct_selection column."
    )

print(
    "\nPrediction rows:",
    len(pred_df)
)

print(
    "Unique circuits:",
    pred_df["circuit_id"].nunique()
)

print(
    "Unique circuit-environment pairs:",
    comparison[
        ["circuit_id", "environment"]
    ].drop_duplicates().shape[0]
)

# ============================================================
# SAVE RESULTS
# ============================================================

comparison.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved final analysis to:")
print(OUTPUT_PATH)

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
