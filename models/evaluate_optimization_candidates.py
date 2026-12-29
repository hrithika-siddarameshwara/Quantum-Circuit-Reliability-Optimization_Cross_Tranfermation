import pandas as pd
import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    pauli_error,
    ReadoutError
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = "dataset/paired_quantum_environments_5000.csv"
OUTPUT_PATH = "dataset/optimization_environment_results.csv"

N_QUBITS = 6
SHOTS = 1024
SEED = 42

OPTIMIZATION_LEVELS = [0, 1, 2, 3]


# ============================================================
# ENVIRONMENT B
# DEPOLARIZING NOISE
# ============================================================

def create_environment_b():

    noise_model = NoiseModel()

    error_1q = depolarizing_error(
        0.01,
        1
    )

    error_2q = depolarizing_error(
        0.03,
        2
    )

    for gate in ["h", "rx", "ry", "rz"]:
        noise_model.add_all_qubit_quantum_error(
            error_1q,
            gate
        )

    for gate in ["cx", "cp"]:
        noise_model.add_all_qubit_quantum_error(
            error_2q,
            gate
        )

    return AerSimulator(
        noise_model=noise_model
    )


# ============================================================
# ENVIRONMENT C
# BIT-FLIP NOISE
# ============================================================

def create_environment_c():

    noise_model = NoiseModel()

    error_1q = pauli_error([
        ("X", 0.01),
        ("I", 0.99)
    ])

    error_2q = pauli_error([
        ("XX", 0.03),
        ("II", 0.97)
    ])

    for gate in ["h", "rx", "ry", "rz"]:
        noise_model.add_all_qubit_quantum_error(
            error_1q,
            gate
        )

    for gate in ["cx", "cp"]:
        noise_model.add_all_qubit_quantum_error(
            error_2q,
            gate
        )

    return AerSimulator(
        noise_model=noise_model
    )


# ============================================================
# ENVIRONMENT D
# READOUT NOISE
# ============================================================

def create_environment_d():

    noise_model = NoiseModel()

    readout_error = ReadoutError([
        [0.98, 0.02],
        [0.03, 0.97]
    ])

    noise_model.add_all_qubit_readout_error(
        readout_error
    )

    return AerSimulator(
        noise_model=noise_model
    )


# ============================================================
# RECREATE ORIGINAL CIRCUIT
# ============================================================

def create_circuit(circuit_type, seed):

    local_rng = np.random.default_rng(
        int(seed)
    )

    qc = QuantumCircuit(N_QUBITS)

    # --------------------------------------------------------
    # RANDOM
    # --------------------------------------------------------

    if circuit_type == "random":

        gates = [
            "h",
            "rx",
            "ry",
            "rz",
            "cx"
        ]

        for _ in range(15):

            gate = local_rng.choice(gates)

            if gate == "h":

                q = int(
                    local_rng.integers(
                        0,
                        N_QUBITS
                    )
                )

                qc.h(q)

            elif gate == "rx":

                q = int(
                    local_rng.integers(
                        0,
                        N_QUBITS
                    )
                )

                angle = float(
                    local_rng.uniform(
                        0,
                        2 * np.pi
                    )
                )

                qc.rx(
                    angle,
                    q
                )

            elif gate == "ry":

                q = int(
                    local_rng.integers(
                        0,
                        N_QUBITS
                    )
                )

                angle = float(
                    local_rng.uniform(
                        0,
                        2 * np.pi
                    )
                )

                qc.ry(
                    angle,
                    q
                )

            elif gate == "rz":

                q = int(
                    local_rng.integers(
                        0,
                        N_QUBITS
                    )
                )

                angle = float(
                    local_rng.uniform(
                        0,
                        2 * np.pi
                    )
                )

                qc.rz(
                    angle,
                    q
                )

            elif gate == "cx":

                q1, q2 = local_rng.choice(
                    N_QUBITS,
                    size=2,
                    replace=False
                )

                qc.cx(
                    int(q1),
                    int(q2)
                )

    # --------------------------------------------------------
    # GHZ
    # --------------------------------------------------------

    elif circuit_type == "ghz":

        qc.h(0)

        for q in range(
            1,
            N_QUBITS
        ):
            qc.cx(
                0,
                q
            )

    # --------------------------------------------------------
    # ROTATION
    # --------------------------------------------------------

    elif circuit_type == "rotation":

        for q in range(
            N_QUBITS
        ):

            angle_x = float(
                local_rng.uniform(
                    0,
                    2 * np.pi
                )
            )

            angle_y = float(
                local_rng.uniform(
                    0,
                    2 * np.pi
                )
            )

            qc.rx(
                angle_x,
                q
            )

            qc.ry(
                angle_y,
                q
            )

    # --------------------------------------------------------
    # ENTANGLEMENT
    # --------------------------------------------------------

    elif circuit_type == "entanglement":

        for q in range(
            N_QUBITS
        ):
            qc.h(q)

        for q in range(
            N_QUBITS - 1
        ):
            qc.cx(
                q,
                q + 1
            )

    # --------------------------------------------------------
    # QFT-LIKE
    # --------------------------------------------------------

    elif circuit_type == "qft_like":

        for q in range(
            N_QUBITS
        ):

            angle = float(
                local_rng.uniform(
                    0.2,
                    np.pi - 0.2
                )
            )

            qc.ry(
                angle,
                q
            )

        for j in range(
            N_QUBITS
        ):

            qc.h(j)

            for k in range(
                j + 1,
                N_QUBITS
            ):

                qc.cp(
                    np.pi / (
                        2 ** (k - j)
                    ),
                    k,
                    j
                )

    else:

        raise ValueError(
            f"Unknown circuit type: {circuit_type}"
        )

    return qc


# ============================================================
# DISTRIBUTION ERROR
# ============================================================

def calculate_distribution_error(
    clean_counts,
    noisy_counts,
    shots
):

    all_states = set(
        clean_counts.keys()
    ) | set(
        noisy_counts.keys()
    )

    error = 0.0

    for state in all_states:

        p_clean = (
            clean_counts.get(
                state,
                0
            ) / shots
        )

        p_noisy = (
            noisy_counts.get(
                state,
                0
            ) / shots
        )

        error += abs(
            p_clean - p_noisy
        )

    return 0.5 * error


# ============================================================
# SIMULATORS
# ============================================================

print("=" * 70)
print("OPTIMIZATION CANDIDATE ENVIRONMENT EVALUATION")
print("=" * 70)

print("\nCreating simulators...")

clean_simulator = AerSimulator()

environment_b = create_environment_b()
environment_c = create_environment_c()
environment_d = create_environment_d()

print("Simulators ready.")


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_PATH
)

print("\nInput circuits:")
print(
    len(df)
)


# ============================================================
# RESULTS
# ============================================================

results = []


# ============================================================
# MAIN LOOP
# ============================================================

for index, row in df.iterrows():

    circuit_id = row["circuit_id"]
    circuit_type = row["circuit_type"]
    seed = row["seed"]

    original_circuit = create_circuit(
        circuit_type,
        seed
    )

    # --------------------------------------------------------
    # Generate optimized circuits
    # --------------------------------------------------------

    for optimization_level in OPTIMIZATION_LEVELS:

        optimized_circuit = transpile(
            original_circuit,
            optimization_level=optimization_level,
            seed_transpiler=SEED
        )

        # ----------------------------------------------------
        # Add measurements
        # ----------------------------------------------------

        measured_circuit = optimized_circuit.copy()

        measured_circuit.measure_all()

        # ----------------------------------------------------
        # Clean execution
        # ----------------------------------------------------

        clean_job = clean_simulator.run(
            measured_circuit,
            shots=SHOTS,
            seed_simulator=SEED
        )

        clean_counts = (
            clean_job
            .result()
            .get_counts()
        )

        # ----------------------------------------------------
        # Environment B
        # ----------------------------------------------------

        job_b = environment_b.run(
            measured_circuit,
            shots=SHOTS,
            seed_simulator=SEED
        )

        counts_b = (
            job_b
            .result()
            .get_counts()
        )

        error_b = calculate_distribution_error(
            clean_counts,
            counts_b,
            SHOTS
        )

        # ----------------------------------------------------
        # Environment C
        # ----------------------------------------------------

        job_c = environment_c.run(
            measured_circuit,
            shots=SHOTS,
            seed_simulator=SEED
        )

        counts_c = (
            job_c
            .result()
            .get_counts()
        )

        error_c = calculate_distribution_error(
            clean_counts,
            counts_c,
            SHOTS
        )

        # ----------------------------------------------------
        # Environment D
        # ----------------------------------------------------

        job_d = environment_d.run(
            measured_circuit,
            shots=SHOTS,
            seed_simulator=SEED
        )

        counts_d = (
            job_d
            .result()
            .get_counts()
        )

        error_d = calculate_distribution_error(
            clean_counts,
            counts_d,
            SHOTS
        )

        # ----------------------------------------------------
        # Circuit metrics
        # ----------------------------------------------------

        gate_count = len(
            optimized_circuit.data
        )

        depth = optimized_circuit.depth()

        two_qubit_gates = sum(
            1
            for instruction
            in optimized_circuit.data
            if len(instruction.qubits) == 2
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        results.append({

            "circuit_id":
                circuit_id,

            "circuit_type":
                circuit_type,

            "seed":
                seed,

            "optimization_level":
                optimization_level,

            "gate_count":
                gate_count,

            "circuit_depth":
                depth,

            "two_qubit_gates":
                two_qubit_gates,

            "error_environment_B":
                error_b,

            "error_environment_C":
                error_c,

            "error_environment_D":
                error_d
        })

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (index + 1) % 100 == 0:

        print(
            f"Processed "
            f"{index + 1}/"
            f"{len(df)} circuits"
        )


# ============================================================
# SAVE
# ============================================================

result_df = pd.DataFrame(
    results
)

result_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print("\nDataset shape:")
print(
    result_df.shape
)

print("\nAverage error by optimization level:")

print(
    result_df.groupby(
        "optimization_level"
    )[
        [
            "error_environment_B",
            "error_environment_C",
            "error_environment_D"
        ]
    ].mean()
)

print("\nAverage gate count:")

print(
    result_df.groupby(
        "optimization_level"
    )["gate_count"].mean()
)

print("\nAverage circuit depth:")

print(
    result_df.groupby(
        "optimization_level"
    )["circuit_depth"].mean()
)

print("\nSaved to:")
print(OUTPUT_PATH)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)