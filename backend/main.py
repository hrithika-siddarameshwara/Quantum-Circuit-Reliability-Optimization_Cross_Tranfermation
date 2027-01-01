import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.auth import end_session, login_user, register_user, require_user, reset_password


# ============================================================
# APP CONFIGURATION
# ============================================================

app = FastAPI(
    title="Quantum Circuit Optimization API",
    description="ML-based quantum circuit optimization backend",
    version="1.0.0"
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "optimization_selector_model.joblib"
)

try:
    model = joblib.load(MODEL_PATH)
    print("ML model loaded successfully.")
except Exception as e:
    model = None
    print(f"Could not load ML model: {e}")


# ============================================================
# REQUEST MODELS
# ============================================================

class PredictionRequest(BaseModel):
    circuit_type: str
    gate_count: int
    circuit_depth: int
    two_qubit_gates: int
    environment: str


class LoginRequest(BaseModel):
    username: str
    password: str


class ResetRequest(LoginRequest):
    recovery_code: str


def client_ip(request: Request):
    # Only trust the forwarded header on Vercel, which sets it itself.
    if os.getenv("VERCEL"):
        return request.headers.get("x-forwarded-for", "").split(",")[0]
    return request.client.host if request.client else ""


# ============================================================
# ENVIRONMENT INFORMATION
# ============================================================

environment_map = {
    "B": {
        "gate_noise_1q": 0.01,
        "gate_noise_2q": 0.03,
        "readout_noise": 0.0
    },
    "C": {
        "gate_noise_1q": 0.01,
        "gate_noise_2q": 0.03,
        "readout_noise": 0.0
    },
    "D": {
        "gate_noise_1q": 0.0,
        "gate_noise_2q": 0.0,
        "readout_noise": 1.0
    }
}


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Quantum Circuit Optimization API is running!"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# ============================================================
# LOGIN ENDPOINT
# ============================================================

@app.post("/register")
def register(request: LoginRequest):
    return register_user(request.username, request.password)


@app.post("/login")
def login(request: LoginRequest, http: Request):
    return login_user(request.username, request.password, client_ip(http))


@app.post("/reset-password")
def reset(request: ResetRequest, http: Request):
    return reset_password(
        request.username, request.recovery_code, request.password, client_ip(http)
    )


@app.post("/logout")
def logout(authorization: str | None = Header(None)):
    end_session(authorization)
    return {"success": True}


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/predict", dependencies=[Depends(require_user)])
def predict(request: PredictionRequest):

    # Check whether the ML model was loaded
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="ML model could not be loaded."
        )

    # Convert environment to uppercase
    environment = request.environment.upper()

    # Validate environment
    if environment not in environment_map:
        raise HTTPException(
            status_code=400,
            detail="Environment must be B, C or D."
        )

    env_info = environment_map[environment]

    predictions = []

    # ========================================================
    # TEST ALL FOUR OPTIMIZATION LEVELS
    # ========================================================

    for optimization_level in range(4):

        input_data = {
            "circuit_type": [request.circuit_type],
            "optimization_level": [optimization_level],
            "gate_count": [request.gate_count],
            "circuit_depth": [request.circuit_depth],
            "two_qubit_gates": [request.two_qubit_gates],
            "environment": [environment],
            "gate_noise_1q": [env_info["gate_noise_1q"]],
            "gate_noise_2q": [env_info["gate_noise_2q"]],
            "readout_noise": [env_info["readout_noise"]]
        }

        # Convert input dictionary to DataFrame
        # so that it matches the format used during model training
        input_df = pd.DataFrame(input_data)

        # Predict optimization error
        predicted_error = float(
            model.predict(input_df)[0]
        )

        predictions.append({
            "optimization_level": optimization_level,
            "predicted_error": round(predicted_error, 6)
        })

    # ========================================================
    # SELECT BEST OPTIMIZATION LEVEL
    # ========================================================

    best_prediction = min(
        predictions,
        key=lambda x: x["predicted_error"]
    )

    # ========================================================
    # RETURN RESULT
    # ========================================================

    return {
        "circuit_type": request.circuit_type,
        "environment": environment,
        "predictions": predictions,
        "recommended_optimization_level":
            best_prediction["optimization_level"],
        "predicted_error":
            best_prediction["predicted_error"]
    }
