from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_B_PATH = PROJECT_ROOT / "dataset" / "paired_quantum_environments_5000.csv"
CORRECTED_FEATURES_PATH = PROJECT_ROOT / "dataset" / "corrected_structural_features_5000.csv"
OUTPUT_PATH = PROJECT_ROOT / "dataset" / "corrected_environment_b_5000.csv"

FEATURE_COLUMNS = [
    "n_qubits",
    "circuit_type",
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


def main():
    print("Loading datasets...")

    original = pd.read_csv(ORIGINAL_B_PATH)
    corrected = pd.read_csv(CORRECTED_FEATURES_PATH)

    print(f"Original Environment B: {original.shape}")
    print(f"Corrected features: {corrected.shape}")

    # Validate circuit IDs
    if "circuit_id" not in original.columns or "circuit_id" not in corrected.columns:
        raise ValueError("Both datasets must contain circuit_id.")

    if original["circuit_id"].duplicated().any():
        raise ValueError("Duplicate circuit IDs in original dataset.")

    if corrected["circuit_id"].duplicated().any():
        raise ValueError("Duplicate circuit IDs in corrected features.")

    if len(original) != 5000 or len(corrected) != 5000:
        raise ValueError("Both datasets must contain exactly 5000 rows.")

    if set(original["circuit_id"]) != set(corrected["circuit_id"]):
        raise ValueError("Circuit IDs do not match!")

    # Check corrected feature columns
    missing_features = [
        col for col in FEATURE_COLUMNS
        if col not in corrected.columns
    ]

    if missing_features:
        raise ValueError(f"Missing corrected features: {missing_features}")

    # Select corrected features
    corrected_subset = corrected[
        ["circuit_id"] + FEATURE_COLUMNS
    ].copy()

    # Remove old structural features from original
    original_without_old_features = original.drop(
        columns=[
            col for col in FEATURE_COLUMNS
            if col in original.columns
        ]
    )

    # Merge corrected features
    merged = original_without_old_features.merge(
        corrected_subset,
        on="circuit_id",
        how="inner",
        validate="one_to_one"
    )

    # Restore original circuit order
    merged = (
        merged.set_index("circuit_id")
        .loc[original["circuit_id"]]
        .reset_index()
    )

    # Verify that original non-feature columns remain unchanged
    original_non_feature_columns = [
        col for col in original.columns
        if col not in FEATURE_COLUMNS
    ]

    for col in original_non_feature_columns:
        if not merged[col].equals(original[col]):
            raise ValueError(
                f"Validation failed: original column '{col}' changed!"
            )

    # Final validation
    if len(merged) != 5000:
        raise ValueError("Final dataset does not contain 5000 rows.")

    if merged["circuit_id"].duplicated().any():
        raise ValueError("Duplicate circuit IDs after merging.")

    # Save the corrected dataset
    merged.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 50)
    print("SUCCESS — CORRECTED ENVIRONMENT B CREATED")
    print("=" * 50)

    print(f"Rows: {len(merged)}")
    print(f"Columns: {len(merged.columns)}")
    print(f"Output: {OUTPUT_PATH}")

    print("\nCorrected structural feature summary:")
    print(merged[FEATURE_COLUMNS].describe())

    print("\nValidation results:")
    print("✓ All 5000 circuit IDs matched")
    print("✓ One-to-one merge completed")
    print("✓ Original targets preserved")
    print("✓ Original simulation data preserved")
    print("✓ Corrected structural features inserted")
    print("✓ Original dataset not overwritten")


if __name__ == "__main__":
    main()