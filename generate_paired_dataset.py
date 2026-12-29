import os
import json
import numpy as np
import pandas as pd

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error


# ============================================================
# CONFIGURATION
# ============================================================

N_CIRCUITS = 5000
N_QUBITS = 6
SHOTS = 1024
SEED = 42

OUTPUT_DIR = "dataset"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "paired_quantum_environments_5000.csv"
)

rng = np.random.default_rng(SEED)


# ============================================================
# ENVIRONMENT A
# ============================================================

clean_simulator = AerSimulator()


# ============================================================
# ENVIRONMENT B
# ============================================================

noise_model = NoiseModel()

one_qubit_error = depolarizing_error(
    0.01,
    1
)

two_qubit_error = depolarizing_error(
    0.03,
    2
)

noise_model.add_all_qubit_quantum_error(
    one_qubit_error,
    ["h", "rx", "ry", "rz"]
)

noise_model.add_all_qubit_quantum_error(
    two_qubit_error,
    ["cx", "cp"]
)

noisy_simulator = AerSimulator(
    noise_model=noise_model
)


# ============================================================
# CIRCUIT GENERATION
# ============================================================

def generate_random_circuit(seed):
    """
    Generate one logical quantum circuit.

    The same circuit object is later executed
    in both environments.
    """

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
                    local_rng.uniform(
                        0,
                        2 * np.pi
                    )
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

        # Prepare a non-trivial input state so that
        # phase changes caused by the controlled-phase
        # gates can affect the final measurement distribution.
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

    qc.measure_all()

    return qc, circuit_type


# ============================================================
# COUNT HELPERS
# ============================================================

def probability_distribution(counts, shots):
    return {
        state: count / shots
        for state, count in counts.items()
    }


def probability_error(clean_counts, noisy_counts, shots):
    """
    Total variation distance between the two
    measurement distributions.

    Range:
        0 = identical distributions
        larger = greater difference
    """

    states = set(clean_counts) | set(noisy_counts)

    error = 0.0

    for state in states:

        p_clean = clean_counts.get(state, 0) / shots
        p_noisy = noisy_counts.get(state, 0) / shots

        error += abs(
            p_clean - p_noisy
        )

    return 0.5 * error


# ============================================================
# CIRCUIT FEATURES
# ============================================================

def extract_features(qc):

    operations = qc.count_ops()

    total_gates = sum(
        operations.values()
    )

    h_count = operations.get("h", 0)
    rx_count = operations.get("rx", 0)
    ry_count = operations.get("ry", 0)
    rz_count = operations.get("rz", 0)
    cx_count = operations.get("cx", 0)
    cp_count = operations.get("cp", 0)

    two_qubit_gates = (
        cx_count +
        cp_count
    )

    single_qubit_gates = (
        h_count +
        rx_count +
        ry_count +
        rz_count
    )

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
        "circuit_size": qc.size(),
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    records = []

    print("=" * 60)
    print("PAIRED QUANTUM ENVIRONMENT DATASET")
    print("=" * 60)

    print(f"Circuits : {N_CIRCUITS}")
    print(f"Qubits   : {N_QUBITS}")
    print(f"Shots    : {SHOTS}")
    print(f"Seed     : {SEED}")

    print("\nEnvironment A:")
    print("  Noise: None")

    print("\nEnvironment B:")
    print("  Noise: Depolarizing")
    print("  1-qubit error probability: 0.01")
    print("  2-qubit error probability: 0.03")

    print("\nGenerating circuits...\n")

    for circuit_id in range(N_CIRCUITS):

        seed = SEED + circuit_id

        # ----------------------------------------------------
        # Generate ONE logical circuit
        # ----------------------------------------------------

        qc, circuit_type = generate_random_circuit(seed)

        # ----------------------------------------------------
        # Extract circuit features
        # ----------------------------------------------------

        features = extract_features(qc)

        # ----------------------------------------------------
        # Environment A
        # ----------------------------------------------------

        clean_result = clean_simulator.run(
            qc,
            shots=SHOTS,
            seed_simulator=seed
        ).result()

        clean_counts = clean_result.get_counts()

        # ----------------------------------------------------
        # Environment B
        # ----------------------------------------------------

        noisy_result = noisy_simulator.run(
            qc,
            shots=SHOTS,
            seed_simulator=seed
        ).result()

        noisy_counts = noisy_result.get_counts()

        # ----------------------------------------------------
        # Calculate difference
        # ----------------------------------------------------

        distribution_error = probability_error(
            clean_counts,
            noisy_counts,
            SHOTS
        )

        # ----------------------------------------------------
        # Store paired information
        # ----------------------------------------------------

        record = {
            "circuit_id": circuit_id,
            "seed": seed,
            "circuit_type": circuit_type,
            "n_qubits": N_QUBITS,

            **features,

            "shots": SHOTS,

            "environment_A": "clean",
            "environment_B": "depolarizing",

            "noise_A": 0.0,
            "noise_B_1q": 0.01,
            "noise_B_2q": 0.03,

            "clean_counts": json.dumps(
                clean_counts
            ),

            "noisy_counts": json.dumps(
                noisy_counts
            ),

            "distribution_error": distribution_error
        }

        records.append(record)

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            (circuit_id + 1) % 100 == 0
            or circuit_id == 0
        ):

            print(
                f"Generated "
                f"{circuit_id + 1}/"
                f"{N_CIRCUITS}"
            )

    # ========================================================
    # SAVE
    # ========================================================

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 60)
    print("DATASET GENERATION COMPLETE")
    print("=" * 60)

    print(f"Rows    : {len(df)}")
    print(f"Columns : {len(df.columns)}")

    print("\nCircuit types:")

    print(
        df["circuit_type"]
        .value_counts()
    )

    print("\nTarget statistics:")

    print(
        df["distribution_error"]
        .describe()
    )

    print("\nSaved to:")

    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()