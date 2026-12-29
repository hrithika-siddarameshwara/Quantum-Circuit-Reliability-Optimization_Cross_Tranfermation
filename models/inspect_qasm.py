import pandas as pd

FILE = "dataset/QSBench_Transpilation_5000.csv"

data = pd.read_csv(FILE)

print("======================================")
print("QASM INSPECTION")
print("======================================")

for i in range(3):

    print("\n--------------------------------------")
    print("SAMPLE", i + 1)
    print("--------------------------------------")

    print("\nCircuit type:")
    print(data.loc[i, "circuit_type_resolved"])

    print("\nNumber of qubits:")
    print(data.loc[i, "n_qubits"])

    print("\nDepth:")
    print(data.loc[i, "depth"])

    print("\nRaw QASM:")
    print(data.loc[i, "qasm_raw"])

    print("\nTranspiled QASM:")
    print(data.loc[i, "qasm_transpiled"])