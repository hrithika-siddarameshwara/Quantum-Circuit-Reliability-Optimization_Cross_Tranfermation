import pandas as pd

file = "dataset/QSBench_Device_2048.csv"

df = pd.read_csv(file)

print("======================================")
print("QSBench DEVICE DATASET INSPECTION")
print("======================================")

print("\nDataset shape:")
print(df.shape)

print("\nBackend devices:")
print(df["backend_device"].value_counts(dropna=False))

print("\nNoise types:")
print(df["noise_type"].value_counts(dropna=False))

print("\nNoise probabilities:")
print(df["noise_prob"].value_counts(dropna=False))

print("\nGPU requested:")
print(df["gpu_requested"].value_counts(dropna=False))

print("\nGPU available:")
print(df["gpu_available"].value_counts(dropna=False))

print("\nPrecision modes:")
print(df["precision_mode"].value_counts(dropna=False))

print("\nCircuit types:")
print(df["circuit_type_resolved"].value_counts(dropna=False))

print("\nUnique circuits:")
print(df["circuit_hash"].nunique())