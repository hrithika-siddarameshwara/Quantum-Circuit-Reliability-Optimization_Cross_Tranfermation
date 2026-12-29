from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

import numpy as np


N_QUBITS = 6
SHOTS = 1024
SEED = 42


# ============================================================
# CREATE QFT-LIKE CIRCUIT
# ============================================================

qc = QuantumCircuit(N_QUBITS)

for j in range(N_QUBITS):

    qc.h(j)

    for k in range(j + 1, N_QUBITS):

        qc.cp(
            np.pi / (2 ** (k - j)),
            k,
            j
        )

qc.measure_all()


print("QFT-LIKE CIRCUIT")
print("=" * 50)

print(qc)

print("\nGate counts:")
print(qc.count_ops())


# ============================================================
# CLEAN ENVIRONMENT
# ============================================================

clean_simulator = AerSimulator()

clean_result = clean_simulator.run(
    qc,
    shots=SHOTS,
    seed_simulator=SEED
).result()

clean_counts = clean_result.get_counts()


# ============================================================
# NOISY ENVIRONMENT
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

print("\nNoise model:")
print(noise_model)


noisy_simulator = AerSimulator(
    noise_model=noise_model
)

noisy_result = noisy_simulator.run(
    qc,
    shots=SHOTS,
    seed_simulator=SEED
).result()

noisy_counts = noisy_result.get_counts()


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 50)
print("CLEAN RESULT")
print("=" * 50)

print(clean_counts)


print("\n" + "=" * 50)
print("NOISY RESULT")
print("=" * 50)

print(noisy_counts)


# ============================================================
# CALCULATE DISTRIBUTION ERROR
# ============================================================

states = set(clean_counts) | set(noisy_counts)

error = 0.0

for state in states:

    p_clean = clean_counts.get(
        state,
        0
    ) / SHOTS

    p_noisy = noisy_counts.get(
        state,
        0
    ) / SHOTS

    error += abs(
        p_clean - p_noisy
    )

error *= 0.5


print("\n" + "=" * 50)
print("DISTRIBUTION ERROR")
print("=" * 50)

print(error)