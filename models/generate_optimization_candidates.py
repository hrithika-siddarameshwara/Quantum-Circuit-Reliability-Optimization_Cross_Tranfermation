import pandas as pd
import numpy as np

from qiskit import QuantumCircuit, transpile


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = "dataset/paired_quantum_environments_5000.csv"
OUTPUT_PATH = "dataset/optimization_candidates.csv"

N_CIRCUITS = 5000
N_QUBITS = 6
SEED = 42

OPTIMIZATION_LEVELS = [0, 1, 2, 3]


# ============================================================
# LOAD ORIGINAL CIRCUIT DATA
# ============================================================

print("=" * 70)
print("QUANTUM CIRCUIT OPTIMIZATION CANDIDATE GENERATION")
print("=" * 70)

df = pd.read_csv(INPUT_PATH)

print("\nInput dataset:")
print(df.shape)


# ============================================================
# RECREATE CIRCUIT
# ============================================================

def create_circuit(circuit_type, seed):
    """
    Recreate the same logical circuit using its original seed.
    """

    local_rng = np.random.default_rng(int(seed))

    qc = QuantumCircuit(N_QUBITS)

    # --------------------------------------------------------
    # RANDOM CIRCUIT
    # --------------------------------------------------------

    if circuit_type == "random":

        gates = ["h", "rx", "ry", "rz", "cx"]

        for _ in range(15):

            gate = local_rng.choice(gates)

            if gate == "h":
                q = int(local_rng.integers(0, N_QUBITS))
                qc.h(q)

            elif gate == "rx":
                q = int(local_rng.integers(0, N_QUBITS))
                angle = float(local_rng.uniform(0, 2 * np.pi))
                qc.rx(angle, q)

            elif gate == "ry":
                q = int(local_rng.integers(0, N_QUBITS))
                angle = float(local_rng.uniform(0, 2 * np.pi))
                qc.ry(angle, q)

            elif gate == "rz":
                q = int(local_rng.integers(0, N_QUBITS))
                angle = float(local_rng.uniform(0, 2 * np.pi))
                qc.rz(angle, q)

            elif gate == "cx":
                q1, q2 = local_rng.choice(N_QUBITS, size=2, replace=False)
                qc.cx(int(q1), int(q2))

    # --------------------------------------------------------
    # GHZ CIRCUIT
    # --------------------------------------------------------

    elif circuit_type == "ghz":

        qc.h(0)

        for q in range(1, N_QUBITS):
            qc.cx(0, q)

    # --------------------------------------------------------
    # ROTATION CIRCUIT
    # --------------------------------------------------------

    elif circuit_type == "rotation":

        for q in range(N_QUBITS):

            angle_x = float(
                local_rng.uniform(0, 2 * np.pi)
            )

            angle_y = float(
                local_rng.uniform(0, 2 * np.pi)
            )

            qc.rx(angle_x, q)
            qc.ry(angle_y, q)

    # --------------------------------------------------------
    # ENTANGLEMENT CIRCUIT
    # --------------------------------------------------------

    elif circuit_type == "entanglement":

        for q in range(N_QUBITS):
            qc.h(q)

        for q in range(N_QUBITS - 1):
            qc.cx(q, q + 1)

    # --------------------------------------------------------
    # QFT-LIKE CIRCUIT
    # --------------------------------------------------------

    elif circuit_type == "qft_like":

        for q in range(N_QUBITS):

            angle = float(
                local_rng.uniform(
                    0.2,
                    np.pi - 0.2
                )
            )

            qc.ry(angle, q)

        for j in range(N_QUBITS):

            qc.h(j)

            for k in range(j + 1, N_QUBITS):

                qc.cp(
                    np.pi / (2 ** (k - j)),
                    k,
                    j
                )

    else:

        raise ValueError(
            f"Unknown circuit type: {circuit_type}"
        )

    return qc


# ============================================================
# GENERATE OPTIMIZATION CANDIDATES
# ============================================================

results = []

total = len(df)

print("\nGenerating optimized circuit candidates...\n")

for index, row in df.iterrows():

    circuit_id = row["circuit_id"]
    circuit_type = row["circuit_type"]
    seed = row["seed"]

    original_circuit = create_circuit(
        circuit_type,
        seed
    )

    original_gate_count = len(
        original_circuit.data
    )

    original_depth = original_circuit.depth()

    original_two_qubit = sum(
        1
        for instruction in original_circuit.data
        if len(instruction.qubits) == 2
    )

    # --------------------------------------------------------
    # Generate four optimization candidates
    # --------------------------------------------------------

    for level in OPTIMIZATION_LEVELS:

        optimized_circuit = transpile(
            original_circuit,
            optimization_level=level,
            seed_transpiler=SEED
        )

        optimized_gate_count = len(
            optimized_circuit.data
        )

        optimized_depth = optimized_circuit.depth()

        optimized_two_qubit = sum(
            1
            for instruction in optimized_circuit.data
            if len(instruction.qubits) == 2
        )

        results.append({

            "circuit_id": circuit_id,

            "circuit_type": circuit_type,

            "seed": seed,

            "optimization_level": level,

            "original_gate_count":
                original_gate_count,

            "optimized_gate_count":
                optimized_gate_count,

            "gate_reduction":
                original_gate_count -
                optimized_gate_count,

            "original_depth":
                original_depth,

            "optimized_depth":
                optimized_depth,

            "depth_reduction":
                original_depth -
                optimized_depth,

            "original_two_qubit_gates":
                original_two_qubit,

            "optimized_two_qubit_gates":
                optimized_two_qubit,

            "two_qubit_reduction":
                original_two_qubit -
                optimized_two_qubit
        })

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (index + 1) % 100 == 0:

        print(
            f"Processed "
            f"{index + 1}/{total} circuits"
        )


# ============================================================
# SAVE DATASET
# ============================================================

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("OPTIMIZATION DATASET CREATED")
print("=" * 70)

print("\nDataset shape:")
print(result_df.shape)

print("\nOptimization levels:")
print(
    result_df[
        "optimization_level"
    ].value_counts().sort_index()
)

print("\nAverage gate counts:")

print(
    result_df.groupby(
        "optimization_level"
    )["optimized_gate_count"]
    .mean()
)

print("\nAverage circuit depth:")

print(
    result_df.groupby(
        "optimization_level"
    )["optimized_depth"]
    .mean()
)

print("\nSaved to:")
print(OUTPUT_PATH)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)