import pandas as pd

files = {
    "Transpilation": "dataset/QSBench_Transpilation_5000.csv",
    "Device": "dataset/QSBench_Device_2048.csv",
    "Amplitude": "dataset/QSBench_Amplitude_5000.csv"
}

features = [
    "n_qubits",
    "depth",
    "total_gates",
    "single_qubit_gates",
    "two_qubit_gates",
    "cx_count",
    "h_count",
    "rx_count",
    "ry_count",
    "rz_count",
    "gate_entropy",
    "meyer_wallach"
]

for name, file in files.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    df = pd.read_csv(file)

    print("\nFeature statistics:")

    print(
        df[features].describe().T[
            ["min", "max", "mean", "std"]
        ].round(4)
    )

    print("\nMissing values:")

    print(df[features].isnull().sum())