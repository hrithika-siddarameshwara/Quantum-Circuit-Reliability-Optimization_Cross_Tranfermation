import numpy as np
import pandas as pd
from qiskit import QuantumCircuit

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "dataset/paired_quantum_environments_5000.csv"

OUTPUT_FILE = (
    "dataset/corrected_structural_features_5000.csv"
)

N_QUBITS = 6
N_SAMPLE = 5000

# ============================================================
# CIRCUIT RECONSTRUCTION
# Original circuit-generation logic WITHOUT measurements
# ============================================================

def generate_logical_circuit(seed):

    local_rng = np.random.default_rng(seed)

    circuit_type = local_rng.choice(
        [
            "random",
            "ghz",
            "rotation",
            "entanglement",
            "qft_like"
        ]
    )

    qc = QuantumCircuit(N_QUBITS)

    # --------------------------------------------------------
    # RANDOM CIRCUIT
    # --------------------------------------------------------

    if circuit_type == "random":

        depth = int(local_rng.integers(4, 9))

        for _ in range(depth):

            for q in range(N_QUBITS):

                gate = local_rng.choice(
                    ["h", "rx", "ry", "rz"]
                )

                angle = float(
                    local_rng.uniform(0, 2 * np.pi)
                )

                if gate == "h":
                    qc.h(q)

                elif gate == "rx":
                    qc.rx(angle, q)

                elif gate == "ry":
                    qc.ry(angle, q)

                elif gate == "rz":
                    qc.rz(angle, q)

            # Random two-qubit interactions

            for _ in range(N_QUBITS // 2):

                q1, q2 = local_rng.choice(
                    N_QUBITS,
                    size=2,
                    replace=False
                )

                qc.cx(q1, q2)

    # --------------------------------------------------------
    # GHZ CIRCUIT
    # --------------------------------------------------------

    elif circuit_type == "ghz":

        qc.h(0)

        for q in range(1, N_QUBITS):
            qc.cx(0, q)

        # Additional rotations

        for q in range(N_QUBITS):

            angle = float(
                local_rng.uniform(
                    0,
                    2 * np.pi
                )
            )

            qc.rz(angle, q)

    # --------------------------------------------------------
    # ROTATION CIRCUIT
    # --------------------------------------------------------

    elif circuit_type == "rotation":

        depth = int(local_rng.integers(5, 12))

        for _ in range(depth):

            for q in range(N_QUBITS):

                qc.rx(
                    float(
                        local_rng.uniform(
                            0,
                            2 * np.pi
                        )
                    ),
                    q
                )

                qc.ry(
                    float(
                        local_rng.uniform(
                            0,
                            2 * np.pi
                        )
                    ),
                    q
                )

                qc.rz(
                    float(
                        local_rng.uniform(
                            0,
                            2 * np.pi
                        )
                    ),
                    q
                )

    # --------------------------------------------------------
    # ENTANGLEMENT CIRCUIT
    # --------------------------------------------------------

    elif circuit_type == "entanglement":

        depth = int(local_rng.integers(3, 8))

        for _ in range(depth):

            for q in range(N_QUBITS):

                qc.ry(
                    float(
                        local_rng.uniform(
                            0,
                            2 * np.pi
                        )
                    ),
                    q
                )

            for q in range(N_QUBITS - 1):
                qc.cx(q, q + 1)

    # --------------------------------------------------------
    # QFT-LIKE CIRCUIT
    # --------------------------------------------------------

    elif circuit_type == "qft_like":

        # Prepare non-trivial input state

        for q in range(N_QUBITS):

            angle = float(
                local_rng.uniform(
                    0.2,
                    np.pi - 0.2
                )
            )

            qc.ry(angle, q)

        # QFT-inspired circuit

        for j in range(N_QUBITS):

            qc.h(j)

            for k in range(j + 1, N_QUBITS):

                qc.cp(
                    np.pi / (
                        2 ** (k - j)
                    ),
                    k,
                    j
                )

    return qc, circuit_type


# ============================================================
# FEATURE EXTRACTION BEFORE MEASUREMENT
# ============================================================

def extract_logical_features(qc):

    operations = qc.count_ops()

    h_count = int(operations.get("h", 0))
    rx_count = int(operations.get("rx", 0))
    ry_count = int(operations.get("ry", 0))
    rz_count = int(operations.get("rz", 0))
    cx_count = int(operations.get("cx", 0))
    cp_count = int(operations.get("cp", 0))

    single_qubit_gates = (
        h_count
        + rx_count
        + ry_count
        + rz_count
    )

    two_qubit_gates = (
        cx_count
        + cp_count
    )

    total_gates = sum(operations.values())

    return {
        "total_gates": total_gates,
        "single_qubit_gates": single_qubit_gates,
        "two_qubit_gates": two_qubit_gates,
        "h_count": h_count,
        "rx_count": rx_count,
        "ry_count": ry_count,
        "rz_count": rz_count,
        "cx_count": cx_count,
        "cp_count": cp_count,
        "circuit_depth": qc.depth(),
        "circuit_size": qc.size()
    }


# ============================================================
# MAIN: EXTRACT FEATURES FOR ALL 5000 CIRCUITS
# ============================================================

def main():

    original_df = pd.read_csv(INPUT_FILE)

    sample_df = original_df.head(N_SAMPLE)

    corrected_rows = []

    print("=" * 60)
    print("CORRECTED LOGICAL FEATURE EXTRACTION")
    print("=" * 60)

    print(f"Circuits to process: {len(sample_df)}")
    print("Measurements are excluded from feature extraction.")
    print()

    # --------------------------------------------------------
    # PROCESS CIRCUITS
    # --------------------------------------------------------

    for index, row in sample_df.iterrows():

        circuit_id = int(row["circuit_id"])
        seed = int(row["seed"])

        qc, reconstructed_type = (
            generate_logical_circuit(seed)
        )

        # Verify circuit type

        if reconstructed_type != row["circuit_type"]:

            raise ValueError(
                f"Circuit type mismatch for circuit "
                f"{circuit_id}: "
                f"original={row['circuit_type']}, "
                f"reconstructed={reconstructed_type}"
            )

        # Extract logical features

        features = extract_logical_features(qc)

        corrected_row = {
            "circuit_id": circuit_id,
            "seed": seed,
            "circuit_type": reconstructed_type,
            "n_qubits": N_QUBITS,
            **features
        }

        corrected_rows.append(corrected_row)

        # Progress output every 500 circuits

        if (len(corrected_rows) % 500 == 0):

            print(
                f"Processed "
                f"{len(corrected_rows)} / "
                f"{len(sample_df)} circuits"
            )

    # --------------------------------------------------------
    # CREATE CORRECTED DATAFRAME
    # --------------------------------------------------------

    corrected_df = pd.DataFrame(
        corrected_rows
    )

    # --------------------------------------------------------
    # VALIDATE ALL GATE COUNTS AGAINST ORIGINAL DATA
    # --------------------------------------------------------

    gate_columns = [
        "h_count",
        "rx_count",
        "ry_count",
        "rz_count",
        "cx_count",
        "cp_count"
    ]

    print("\nValidating gate counts...")

    validation_df = original_df[
        original_df["circuit_id"].isin(
            corrected_df["circuit_id"]
        )
    ].sort_values("circuit_id")

    corrected_sorted = corrected_df.sort_values(
        "circuit_id"
    )

    validation_results = {}

    for column in gate_columns:

        original_values = validation_df[
            column
        ].values

        corrected_values = corrected_sorted[
            column
        ].values

        matches = np.array_equal(
            original_values,
            corrected_values
        )

        validation_results[column] = matches

        print(
            f"{column}: "
            f"{'PASS' if matches else 'FAIL'}"
        )

    # --------------------------------------------------------
    # CHECK ALL VALIDATION RESULTS
    # --------------------------------------------------------

    all_gate_counts_match = all(
        validation_results.values()
    )

    if not all_gate_counts_match:

        print("\nERROR: Gate-count validation failed.")

        print(
            "Corrected dataset will NOT be saved."
        )

        raise ValueError(
            "Gate-count validation failed."
        )

    print(
        "\nSUCCESS: All six gate-count columns "
        "match the original dataset."
    )

    # --------------------------------------------------------
    # CHECK CIRCUIT TYPES
    # --------------------------------------------------------

    original_types = validation_df[
        "circuit_type"
    ].values

    corrected_types = corrected_sorted[
        "circuit_type"
    ].values

    if not np.array_equal(
        original_types,
        corrected_types
    ):

        raise ValueError(
            "Circuit-type validation failed!"
        )

    print(
        "SUCCESS: All circuit types match."
    )

    # --------------------------------------------------------
    # SAVE CORRECTED FEATURES
    # --------------------------------------------------------

    corrected_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("CORRECTED FEATURE EXTRACTION COMPLETE")
    print("=" * 60)

    print(
        f"Rows extracted: "
        f"{len(corrected_df)}"
    )

    print(
        f"Output file: "
        f"{OUTPUT_FILE}"
    )

    print(
        f"Gate-count validation: "
        f"{'PASS' if all_gate_counts_match else 'FAIL'}"
    )

    print(
        "Circuit-type validation: PASS"
    )

    print("\nCircuit type distribution:")

    print(
        corrected_df[
            "circuit_type"
        ].value_counts()
    )

    print("\nCorrected feature summary:")

    print(
        corrected_df[
            [
                "total_gates",
                "single_qubit_gates",
                "two_qubit_gates",
                "circuit_depth",
                "circuit_size"
            ]
        ].describe()
    )


if __name__ == "__main__":

    main()