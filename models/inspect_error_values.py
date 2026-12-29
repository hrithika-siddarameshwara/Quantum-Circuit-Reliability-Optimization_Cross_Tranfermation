import pandas as pd

FILE = "dataset/QSBench_Transpilation_5000.csv"

data = pd.read_csv(FILE)

print("======================================")
print("ERROR VALUE INSPECTION")
print("======================================")

columns = [
    "ideal_expval_Z_global",
    "noisy_expval_Z_global",
    "error_Z_global"
]

print(data[columns].head(10).to_string(index=False))


print("\n======================================")
print("SUMMARY STATISTICS")
print("======================================")

print(data[columns].describe())


print("\n======================================")
print("CORRELATIONS")
print("======================================")

print(data[columns].corr())


print("\n======================================")
print("ENVIRONMENT")
print("======================================")

print("Noise type:")
print(data["noise_type"].value_counts())

print("\nNoise probability:")
print(data["noise_prob"].value_counts())

print("\nShots:")
print(data["shots"].value_counts())