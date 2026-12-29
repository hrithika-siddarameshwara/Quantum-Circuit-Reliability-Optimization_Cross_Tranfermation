import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

B_PATH = "dataset/paired_quantum_environments_5000.csv"
C_PATH = "dataset/environment_c_bitflip_5000.csv"
D_PATH = "dataset/environment_d_readout_5000.csv"

OUTPUT_PATH = "models/environment_aware_predictions.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("ENVIRONMENT-AWARE ML EXPERIMENT")
print("=" * 70)

B = pd.read_csv(B_PATH)
C = pd.read_csv(C_PATH)
D = pd.read_csv(D_PATH)

print("\nDataset sizes:")
print("B:", B.shape)
print("C:", C.shape)
print("D:", D.shape)


# ============================================================
# ADD ENVIRONMENT INFORMATION
# ============================================================

# Environment B = Depolarizing noise
B["environment"] = "depolarizing"
B["gate_noise_1q"] = 0.01
B["gate_noise_2q"] = 0.03
B["readout_0_to_1"] = 0.0
B["readout_1_to_0"] = 0.0


# Environment C = Bit-flip noise
C["environment"] = "bitflip"
C["gate_noise_1q"] = 0.01
C["gate_noise_2q"] = 0.03
C["readout_0_to_1"] = 0.0
C["readout_1_to_0"] = 0.0


# Environment D = Readout noise
D["environment"] = "readout"
D["gate_noise_1q"] = 0.0
D["gate_noise_2q"] = 0.0
D["readout_0_to_1"] = 0.02
D["readout_1_to_0"] = 0.03


# ============================================================
# TRAINING DATA = B + C
# TEST DATA = D
# ============================================================

train_data = pd.concat([B, C], ignore_index=True)
test_data = D.copy()

print("\nTraining data:", train_data.shape)
print("Testing data :", test_data.shape)


# ============================================================
# FEATURES
# ============================================================

circuit_features = [
    "n_qubits",
    "total_gates",
    "single_qubit_gates",
    "two_qubit_gates",
    "h_count",
    "rx_count",
    "ry_count",
    "rz_count",
    "cx_count",
    "cp_count",
    "circuit_depth",
    "circuit_size",
    "circuit_type"
]

environment_features = [
    "environment",
    "gate_noise_1q",
    "gate_noise_2q",
    "readout_0_to_1",
    "readout_1_to_0"
]

target = "distribution_error"


# ============================================================
# MODEL 1
# CIRCUIT-ONLY MODEL
# ============================================================

print("\n" + "=" * 70)
print("MODEL 1: CIRCUIT-ONLY")
print("=" * 70)

X_train_circuit = train_data[circuit_features]
y_train = train_data[target]

X_test_circuit = test_data[circuit_features]
y_test = test_data[target]


categorical_circuit = ["circuit_type"]

numeric_circuit = [
    col for col in circuit_features
    if col not in categorical_circuit
]


preprocessor_circuit = ColumnTransformer(
    transformers=[
        (
            "numeric",
            "passthrough",
            numeric_circuit
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_circuit
        )
    ]
)


model_circuit = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)


pipeline_circuit = Pipeline(
    steps=[
        ("preprocessor", preprocessor_circuit),
        ("model", model_circuit)
    ]
)


pipeline_circuit.fit(
    X_train_circuit,
    y_train
)

pred_circuit = pipeline_circuit.predict(
    X_test_circuit
)


mae_circuit = mean_absolute_error(
    y_test,
    pred_circuit
)

rmse_circuit = np.sqrt(
    mean_squared_error(y_test, pred_circuit)
)

r2_circuit = r2_score(
    y_test,
    pred_circuit
)


print(f"MAE  : {mae_circuit:.6f}")
print(f"RMSE : {rmse_circuit:.6f}")
print(f"R²   : {r2_circuit:.6f}")


# ============================================================
# MODEL 2
# ENVIRONMENT-AWARE MODEL
# ============================================================

print("\n" + "=" * 70)
print("MODEL 2: ENVIRONMENT-AWARE")
print("=" * 70)

all_features = circuit_features + environment_features

X_train_env = train_data[all_features]
X_test_env = test_data[all_features]


categorical_env = [
    "circuit_type",
    "environment"
]

numeric_env = [
    col for col in all_features
    if col not in categorical_env
]


preprocessor_env = ColumnTransformer(
    transformers=[
        (
            "numeric",
            "passthrough",
            numeric_env
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_env
        )
    ]
)


model_env = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)


pipeline_env = Pipeline(
    steps=[
        ("preprocessor", preprocessor_env),
        ("model", model_env)
    ]
)


pipeline_env.fit(
    X_train_env,
    y_train
)

pred_env = pipeline_env.predict(
    X_test_env
)


mae_env = mean_absolute_error(
    y_test,
    pred_env
)

rmse_env = np.sqrt(
    mean_squared_error(y_test, pred_env)
)

r2_env = r2_score(
    y_test,
    pred_env
)


print(f"MAE  : {mae_env:.6f}")
print(f"RMSE : {rmse_env:.6f}")
print(f"R²   : {r2_env:.6f}")


# ============================================================
# MEAN BASELINE
# ============================================================

print("\n" + "=" * 70)
print("BASELINE: TRAINING TARGET MEAN")
print("=" * 70)

mean_prediction = y_train.mean()

pred_mean = np.full(
    len(y_test),
    mean_prediction
)

mae_mean = mean_absolute_error(
    y_test,
    pred_mean
)

rmse_mean = np.sqrt(
    mean_squared_error(y_test, pred_mean)
)

r2_mean = r2_score(
    y_test,
    pred_mean
)

print(f"MAE  : {mae_mean:.6f}")
print(f"RMSE : {rmse_mean:.6f}")
print(f"R²   : {r2_mean:.6f}")


# ============================================================
# COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("MODEL COMPARISON ON UNSEEN ENVIRONMENT D")
print("=" * 70)

results = pd.DataFrame({
    "Model": [
        "Mean Baseline",
        "Circuit-Only Random Forest",
        "Environment-Aware Random Forest"
    ],
    "MAE": [
        mae_mean,
        mae_circuit,
        mae_env
    ],
    "RMSE": [
        rmse_mean,
        rmse_circuit,
        rmse_env
    ],
    "R2": [
        r2_mean,
        r2_circuit,
        r2_env
    ]
})

print("\n")
print(results.to_string(index=False))


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions = test_data[
    [
        "circuit_id",
        "circuit_type",
        "distribution_error"
    ]
].copy()

predictions["prediction_circuit_only"] = pred_circuit
predictions["prediction_environment_aware"] = pred_env

predictions.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nPredictions saved to:")
print(OUTPUT_PATH)

print("\n" + "=" * 70)
print("EXPERIMENT COMPLETE")
print("=" * 70)