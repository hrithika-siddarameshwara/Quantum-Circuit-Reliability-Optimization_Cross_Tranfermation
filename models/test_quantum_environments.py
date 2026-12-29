from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error


# --------------------------------------------------
# 1. Create one logical quantum circuit
# --------------------------------------------------

circuit = QuantumCircuit(2)

circuit.h(0)
circuit.cx(0, 1)

circuit.measure_all()

print("Original circuit:")
print(circuit)


# --------------------------------------------------
# 2. Environment A: No noise
# --------------------------------------------------

simulator_clean = AerSimulator()

result_clean = simulator_clean.run(
    circuit,
    shots=1024,
    seed_simulator=42
).result()

counts_clean = result_clean.get_counts()

print("\n======================================")
print("ENVIRONMENT A - NO NOISE")
print("======================================")

print(counts_clean)


# --------------------------------------------------
# 3. Environment B: Depolarizing noise
# --------------------------------------------------

noise_model = NoiseModel()

one_qubit_error = depolarizing_error(
    0.02,
    1
)

two_qubit_error = depolarizing_error(
    0.05,
    2
)

noise_model.add_all_qubit_quantum_error(
    one_qubit_error,
    ["h"]
)

noise_model.add_all_qubit_quantum_error(
    two_qubit_error,
    ["cx"]
)

simulator_noisy = AerSimulator(
    noise_model=noise_model
)

result_noisy = simulator_noisy.run(
    circuit,
    shots=1024,
    seed_simulator=42
).result()

counts_noisy = result_noisy.get_counts()

print("\n======================================")
print("ENVIRONMENT B - NOISE")
print("======================================")

print(counts_noisy)


# --------------------------------------------------
# 4. Compare
# --------------------------------------------------

print("\n======================================")
print("COMPARISON")
print("======================================")

print("Clean environment :", counts_clean)
print("Noisy environment :", counts_noisy)