import pandas as pd

FILE = "dataset/QSBench_Transpilation_5000.csv"

data = pd.read_csv(FILE)

print("Dataset shape:", data.shape)

print("\n======================================")
print("COLUMNS RELATED TO ERROR")
print("======================================")

error_columns = [
    col for col in data.columns
    if "error" in col.lower()
]

for col in error_columns:
    print(col)


print("\n======================================")
print("COLUMNS RELATED TO EXPECTATION VALUES")
print("======================================")

expval_columns = [
    col for col in data.columns
    if "expval" in col.lower()
]

for col in expval_columns:
    print(col)


print("\n======================================")
print("ENVIRONMENT COLUMNS")
print("======================================")

environment_columns = [
    col for col in data.columns
    if any(
        word in col.lower()
        for word in [
            "backend",
            "noise",
            "device",
            "gpu",
            "precision",
            "shots"
        ]
    )
]

for col in environment_columns:
    print(col)