import os
import json
import numpy as np
import pandas as pd

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "dataset/paired_quantum_environments_5000.csv"

OUTPUT_FILE = "dataset/environment_d_readout_5000.csv"

SHOTS = 1024


# ============================================================
# LOAD ORIGINAL CIRCUITS
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("ENVIRONMENT D - READOUT NOISE")
print("=" * 60)

print(f"Input rows: {len(df)}")


# ============================================================
# READOUT NOISE MODEL
# ============================================================

noise_model = NoiseModel()


# Measurement error:
#
# Correct measurement:
#   0 -> 0 : 0.98
#   0 -> 1 : 0.02
#
#   1 -> 0 : 0.03
#   1 -> 1 : 0.97

readout_error = ReadoutError([
    [0.98, 0.02],
    [0.03, 0.97]
])


noise_model.add_all_qubit_readout_error(
    readout_error
)


# ============================================================
# SIMULATOR
# ============================================================

noisy_simulator = AerSimulator(
    noise_model=noise_model
)


# ============================================================
# PROBABILITY ERROR
# ============================================================

def probability_error(
    clean_counts,
    noisy_counts,
    shots
):

    states = set(
        clean_counts
    ) | set(
        noisy_counts
    )

    error = 0.0

    for state in states:

        p_clean = (
            clean_counts
            .get(state, 0)
            / shots
        )

        p_noisy = (
            noisy_counts
            .get(state, 0)
            / shots
        )

        error += abs(
            p_clean - p_noisy
        )

    return 0.5 * error


# ============================================================
# RECREATE SAME CIRCUIT
# ============================================================

def recreate_circuit(seed):

    local_rng = np.random.default_rng(
        seed
    )

    circuit_type = local_rng.choice([
        "random",
        "ghz",
        "rotation",
        "entanglement",
        "qft_like"
    ])

    N_QUBITS = 6

    qc = QuantumCircuit(
        N_QUBITS
    )


    # --------------------------------------------------------
    # RANDOM
    # --------------------------------------------------------

    if circuit_type == "random":

        depth = int(
            local_rng.integers(
                4,
                9
            )
        )

        for _ in range(depth):

            for q in range(
                N_QUBITS
            ):

                gate = local_rng.choice([
                    "h",
                    "rx",
                    "ry",
                    "rz"
                ])

                angle = float(
                    local_rng.uniform(
                        0,
                        2 * np.pi
                    )
                )

                if gate == "h":
                    qc.h(q)

                elif gate == "rx":
                    qc.rx(
                        angle,
                        q
                    )

                elif gate == "ry":
                    qc.ry(
                        angle,
                        q
                    )

                elif gate == "rz":
                    qc.rz(
                        angle,
                        q
                    )

            for _ in range(
                N_QUBITS // 2
            ):

                q1, q2 = local_rng.choice(
                    N_QUBITS,
                    size=2,
                    replace=False
                )

                qc.cx(
                    q1,
                    q2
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

        for q in range(
            N_QUBITS
        ):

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


    # --------------------------------------------------------
    # ROTATION
    # --------------------------------------------------------

    elif circuit_type == "rotation":

        depth = int(
            local_rng.integers(
                5,
                12
            )
        )

        for _ in range(depth):

            for q in range(
                N_QUBITS
            ):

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
    # ENTANGLEMENT
    # --------------------------------------------------------

    elif circuit_type == "entanglement":

        depth = int(
            local_rng.integers(
                3,
                8
            )
        )

        for _ in range(depth):

            for q in range(
                N_QUBITS
            ):

                qc.ry(
                    float(
                        local_rng.uniform(
                            0,
                            2 * np.pi
                        )
                    ),
                    q
                )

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


    qc.measure_all()

    return qc, circuit_type


# ============================================================
# MAIN
# ============================================================

records = []

print("\nGenerating Environment D...\n")


for index, row in df.iterrows():

    circuit_id = int(
        row["circuit_id"]
    )

    seed = int(
        row["seed"]
    )


    # --------------------------------------------------------
    # RECREATE SAME CIRCUIT
    # --------------------------------------------------------

    qc, circuit_type = recreate_circuit(
        seed
    )


    # --------------------------------------------------------
    # RUN NOISY ENVIRONMENT D
    # --------------------------------------------------------

    result = noisy_simulator.run(
        qc,
        shots=SHOTS,
        seed_simulator=seed
    ).result()

    noisy_counts = result.get_counts()


    # --------------------------------------------------------
    # CLEAN COUNTS
    # --------------------------------------------------------

    clean_counts = json.loads(
        row["clean_counts"]
    )


    # --------------------------------------------------------
    # ERROR
    # --------------------------------------------------------

    distribution_error = probability_error(
        clean_counts,
        noisy_counts,
        SHOTS
    )


    # --------------------------------------------------------
    # STORE
    # --------------------------------------------------------

    record = {
        "circuit_id": circuit_id,
        "seed": seed,
        "circuit_type": circuit_type,
        "n_qubits": 6,

        "total_gates": row[
            "total_gates"
        ],

        "single_qubit_gates": row[
            "single_qubit_gates"
        ],

        "two_qubit_gates": row[
            "two_qubit_gates"
        ],

        "h_count": row[
            "h_count"
        ],

        "rx_count": row[
            "rx_count"
        ],

        "ry_count": row[
            "ry_count"
        ],

        "rz_count": row[
            "rz_count"
        ],

        "cx_count": row[
            "cx_count"
        ],

        "cp_count": row[
            "cp_count"
        ],

        "circuit_depth": row[
            "circuit_depth"
        ],

        "circuit_size": row[
            "circuit_size"
        ],

        "shots": SHOTS,

        "environment": "readout",

        "readout_0_to_1": 0.02,
        "readout_1_to_0": 0.03,

        "clean_counts": json.dumps(
            clean_counts
        ),

        "noisy_counts": json.dumps(
            noisy_counts
        ),

        "distribution_error":
            distribution_error
    }

    records.append(
        record
    )


    # --------------------------------------------------------
    # PROGRESS
    # --------------------------------------------------------

    if (
        (index + 1) % 100 == 0
        or index == 0
    ):

        print(
            f"Generated "
            f"{index + 1}/"
            f"{len(df)}"
        )


# ============================================================
# SAVE
# ============================================================

output_df = pd.DataFrame(
    records
)

output_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("ENVIRONMENT D COMPLETE")
print("=" * 60)

print(
    f"Rows    : {len(output_df)}"
)

print(
    f"Columns : {len(output_df.columns)}"
)

print("\nTarget statistics:")

print(
    output_df[
        "distribution_error"
    ].describe()
)

print("\nCircuit types:")

print(
    output_df[
        "circuit_type"
    ].value_counts()
)

print("\nSaved to:")

print(
    OUTPUT_FILE
)