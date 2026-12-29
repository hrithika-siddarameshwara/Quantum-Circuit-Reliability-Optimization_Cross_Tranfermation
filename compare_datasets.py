import pandas as pd

transpilation = pd.read_csv(
    "dataset/QSBench_Transpilation_5000.csv"
)

device = pd.read_csv(
    "dataset/QSBench_Device_2048.csv"
)

print("======================================")
print("DATASET COMPARISON")
print("======================================")

print("\nTranspilation rows:", len(transpilation))
print("Device rows:", len(device))

print("\nTranspilation unique circuits:",
      transpilation["circuit_hash"].nunique())

print("Device unique circuits:",
      device["circuit_hash"].nunique())

common = set(transpilation["circuit_hash"]) & set(device["circuit_hash"])

print("\nCommon circuit hashes:", len(common))

print("\nPercentage of Device circuits found in Transpilation:")

percentage = (len(common) / len(device)) * 100

print(round(percentage, 2), "%")