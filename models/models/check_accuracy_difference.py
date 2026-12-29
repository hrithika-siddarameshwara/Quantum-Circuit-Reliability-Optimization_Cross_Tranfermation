
import pandas as pd
from pathlib import Path

# Project root directory
ROOT = Path(__file__).resolve().parents[2]

# Locate dataset and prediction files
dataset_path = ROOT / "dataset" / "optimization_environment_results.csv"
prediction_path = ROOT / "models" / "optimization_selector_predictions.csv"

print("\n========== ACCURACY DIAGNOSTIC ==========\n")

if not dataset_path.exists():
    raise FileNotFoundError(f"Dataset not found: {dataset_path}")

if not prediction_path.exists():
    raise FileNotFoundError(f"Prediction file not found: {prediction_path}")

full_df = pd.read_csv(dataset_path)
pred_df = pd.read_csv(prediction_path)

print("Dataset shape:", full_df.shape)
print("Prediction shape:", pred_df.shape)

print("\nPrediction columns:")
print(pred_df.columns.tolist())

# Check stored actual best levels
if "actual_best_level" in pred_df.columns:
    print("\nStored actual best-level distribution:")
    print(pred_df["actual_best_level"].value_counts().sort_index())

# Recalculate actual best levels from original dataset
environment_columns = {
    "B": "error_environment_B",
    "C": "error_environment_C",
    "D": "error_environment_D"
}

actual_results = []

for env, error_col in environment_columns.items():

    if error_col not in full_df.columns:
        raise ValueError(f"Missing column: {error_col}")

    temp = full_df[
        ["circuit_id", "optimization_level", error_col]
    ].copy()

    temp = temp.sort_values(
        ["circuit_id", error_col, "optimization_level"],
        kind="mergesort"
    )

    best = temp.groupby("circuit_id", as_index=False).first()

    best = best.rename(columns={
        "optimization_level": "recalculated_actual_level",
        error_col: "actual_error"
    })

    best["environment"] = env

    actual_results.append(best)

actual_df = pd.concat(actual_results, ignore_index=True)

print("\nRecalculated actual best-level distribution:")
print(actual_df["recalculated_actual_level"].value_counts().sort_index())

# Compare stored labels with recalculated labels
if "actual_best_level" in pred_df.columns:

    comparison = pred_df.merge(
        actual_df[[
            "circuit_id",
            "environment",
            "recalculated_actual_level"
        ]],
        on=["circuit_id", "environment"],
        how="inner"
    )

    print("\nStored vs recalculated actual levels:")
    print(pd.crosstab(
        comparison["actual_best_level"],
        comparison["recalculated_actual_level"]
    ))

    agreement = (
        comparison["actual_best_level"]
        == comparison["recalculated_actual_level"]
    ).mean() * 100

    print(f"\nAgreement between stored and recalculated labels: {agreement:.2f}%")

    if "correct_selection" in pred_df.columns:
        print(
            "\nStored training selection accuracy:",
            f"{pred_df['correct_selection'].mean() * 100:.2f}%"
        )

    print(
        "\nNumber of matching prediction rows:",
        len(comparison)
    )

else:
    print("\nWARNING: actual_best_level column is missing.")

print("\n========== DIAGNOSTIC COMPLETE ==========")
