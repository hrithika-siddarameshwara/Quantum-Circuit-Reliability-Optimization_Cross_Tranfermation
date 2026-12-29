import pandas as pd
import re


# ==========================================
# LOAD DATA
# ==========================================

FILE = "dataset/QSBench_Transpilation_5000.csv"

data = pd.read_csv(FILE)


# ==========================================
# QASM FEATURE EXTRACTION
# ==========================================

def extract_qasm_features(qasm):

    if pd.isna(qasm):
        return {
            "qasm_gate_count": 0,
            "qasm_single_qubit_gates": 0,
            "qasm_two_qubit_gates": 0,
            "qasm_cx_count": 0,
            "qasm_h_count": 0,
            "qasm_rx_count": 0,
            "qasm_ry_count": 0,
            "qasm_rz_count": 0,
            "qasm_unique_gate_types": 0,
            "qasm_unique_qubit_pairs": 0,
            "qasm_max_qubit_degree": 0
        }

    lines = qasm.splitlines()

    gate_counts = {}
    qubit_pairs = set()
    qubit_degree = {}

    total_gates = 0
    single_qubit_gates = 0
    two_qubit_gates = 0

    for line in lines:

        line = line.strip()

        # Ignore QASM declarations
        if (
            not line
            or line.startswith("OPENQASM")
            or line.startswith("include")
            or line.startswith("qreg")
            or line.startswith("creg")
            or line.startswith("gate ")
            or line.startswith("//")
        ):
            continue

        # ----------------------------------
        # Extract gate name
        # ----------------------------------

        match = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)", line)

        if not match:
            continue

        gate = match.group(1).lower()

        # Ignore closing braces
        if gate == "}":
            continue

        gate_counts[gate] = gate_counts.get(gate, 0) + 1

        total_gates += 1

        # ----------------------------------
        # Extract qubits
        # ----------------------------------

        qubits = re.findall(r"q\[(\d+)\]", line)

        unique_qubits = list(dict.fromkeys(qubits))

        if len(unique_qubits) == 1:

            single_qubit_gates += 1

        elif len(unique_qubits) >= 2:

            two_qubit_gates += 1

            q1 = int(unique_qubits[0])
            q2 = int(unique_qubits[1])

            pair = tuple(sorted((q1, q2)))

            qubit_pairs.add(pair)

            qubit_degree[q1] = qubit_degree.get(q1, 0) + 1
            qubit_degree[q2] = qubit_degree.get(q2, 0) + 1


    # ======================================
    # SPECIFIC GATE COUNTS
    # ======================================

    cx_count = gate_counts.get("cx", 0)
    h_count = gate_counts.get("h", 0)
    rx_count = gate_counts.get("rx", 0)
    ry_count = gate_counts.get("ry", 0)
    rz_count = gate_counts.get("rz", 0)

    # ======================================
    # MAXIMUM QUBIT DEGREE
    # ======================================

    if qubit_degree:
        max_qubit_degree = max(qubit_degree.values())
    else:
        max_qubit_degree = 0


    return {
        "qasm_gate_count": total_gates,
        "qasm_single_qubit_gates": single_qubit_gates,
        "qasm_two_qubit_gates": two_qubit_gates,
        "qasm_cx_count": cx_count,
        "qasm_h_count": h_count,
        "qasm_rx_count": rx_count,
        "qasm_ry_count": ry_count,
        "qasm_rz_count": rz_count,
        "qasm_unique_gate_types": len(gate_counts),
        "qasm_unique_qubit_pairs": len(qubit_pairs),
        "qasm_max_qubit_degree": max_qubit_degree
    }


# ==========================================
# APPLY FEATURE EXTRACTION
# ==========================================

print("Extracting QASM features...")

features = data["qasm_transpiled"].apply(
    extract_qasm_features
)

features_df = pd.DataFrame(features.tolist())


# ==========================================
# COMBINE WITH ORIGINAL DATA
# ==========================================

result = pd.concat(
    [
        data[
            [
                "sample_id",
                "circuit_hash",
                "circuit_type_resolved",
                "n_qubits",
                "depth",
                "error_Z_global"
            ]
        ].reset_index(drop=True),

        features_df.reset_index(drop=True)

    ],
    axis=1
)


# ==========================================
# SAVE
# ==========================================

output_file = (
    "preprocessing/data/"
    "qasm_structural_features.csv"
)

result.to_csv(
    output_file,
    index=False
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n======================================")
print("QASM FEATURE EXTRACTION COMPLETE")
print("======================================")

print("Rows:", len(result))
print("Columns:", len(result.columns))

print("\nExtracted features:")

for column in features_df.columns:
    print("-", column)

print("\nFirst 5 rows:")
print(result.head().to_string(index=False))

print("\nSaved to:")
print(output_file)