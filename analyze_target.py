import pandas as pd

files = {
    "Transpilation": "dataset/QSBench_Transpilation_5000.csv",
    "Device": "dataset/QSBench_Device_2048.csv",
    "Amplitude": "dataset/QSBench_Amplitude_5000.csv"
}

for name, file in files.items():

    df = pd.read_csv(file)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nerror_Z_global:")
    print(
        df["error_Z_global"]
        .describe()
        .round(6)
    )

    print("\nerror_X_global:")
    print(
        df["error_X_global"]
        .describe()
        .round(6)
    )

    print("\nerror_Y_global:")
    print(
        df["error_Y_global"]
        .describe()
        .round(6)
    )

    print("\nSample values of error_Z_global:")
    print(
        df["error_Z_global"]
        .head(10)
        .to_string(index=False)
    )