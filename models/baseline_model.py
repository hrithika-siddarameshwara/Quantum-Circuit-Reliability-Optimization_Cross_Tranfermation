import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD SOURCE DATA
# ==========================================

DATA_FILE = "preprocessing/data/source_transpilation.csv"

data = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# ==========================================
# 2. DEFINE FEATURES AND TARGET
# ==========================================

FEATURES = [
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

TARGET = "error_Z_global"


X = data[FEATURES]
y = data[TARGET]


print("\nNumber of features:", len(FEATURES))
print("Number of samples:", len(data))


# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. CREATE RANDOM FOREST MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 5. TRAIN MODEL
# ==========================================

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training completed!")


# ==========================================
# 6. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 7. EVALUATE MODEL
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(y_test, y_pred)


print("\n======================================")
print("BASELINE MODEL RESULTS")
print("======================================")

print("MAE :", mae)
print("RMSE:", rmse)
print("R²  :", r2)


# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n======================================")
print("FEATURE IMPORTANCE")
print("======================================")

print(importance.to_string(index=False))