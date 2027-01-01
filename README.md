# Quantum Circuit Reliability Prediction & Cross-Environment Optimization

An AI/ML-based research project exploring quantum circuit reliability prediction and optimization across different quantum execution environments.

The project investigates how quantum circuit structural characteristics and environment-specific noise conditions influence circuit error. It uses machine learning models to analyze circuit performance, study cross-environment generalization, and recommend an optimization level based on predicted error.

The system combines a React frontend, a Python FastAPI backend, and machine learning experimentation pipelines built with scikit-learn.

> **Research prototype:** This project evaluates prepared datasets and simulated or benchmark environment representations. Predictions are experimental estimates and are not guarantees of performance on real quantum hardware.

---

## 1. Project Objectives

- Analyze structural characteristics of quantum circuits.
- Investigate the relationship between circuit features and execution error.
- Evaluate machine learning models across different quantum noise environments.
- Study model transferability between different environments.
- Develop a machine learning-based optimization-level recommendation system.
- Provide an interactive interface for submitting circuit characteristics and viewing predictions.

## 2. Key Features

- **Circuit feature analysis:** Examines circuit depth, gate counts, two-qubit gates and circuit types.
- **Environment-aware modelling:** Studies three experimental environments: depolarizing, bit-flip and readout noise.
- **Machine learning experiments:** Compares Linear Regression, Random Forest and baseline approaches.
- **Cross-environment evaluation:** Investigates how models trained in one environment perform in another.
- **Optimization-level prediction:** Estimates errors for optimization levels 0, 1, 2 and 3.
- **Interactive dashboard:** Provides a React interface connected to the FastAPI prediction service.
- **Experiment reporting:** Stores model predictions and evaluation results in CSV files.

## 3. System Architecture

The application has three primary software components:

1. **Frontend:** React dashboard for entering circuit characteristics and viewing recommendations.
2. **Backend:** FastAPI service for request validation, feature preparation, model inference and recommendation generation.
3. **Machine Learning Layer:** Scikit-learn models trained using prepared experimental datasets.

The offline research pipeline handles data preparation, feature analysis, model training and evaluation.

See [System Architecture](docs/ARCHITECTURE.md) for detailed diagrams and data flow.

## 4. Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, JavaScript, Vite |
| Backend | Python, FastAPI, Uvicorn |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, Random Forest |
| Model persistence | Joblib |
| Data format | CSV |
| Version control | Git, GitHub |

## 5. Quantum Environments

The experiments use three environment labels:

| Environment | Noise model |
|---|---|
| B | Depolarizing noise |
| C | Bit-flip noise |
| D | Readout noise |

These are experiment-specific environment representations. They should not be interpreted as calibrated measurements from a particular quantum processor.

## 6. Machine Learning Methodology

The research workflow includes:

1. Dataset inspection and preparation.
2. Quantum circuit structural feature extraction.
3. Feature analysis and relationship exploration.
4. Baseline regression experiments.
5. Environment-aware model experiments.
6. Cross-environment transfer evaluation.
7. Optimization-level prediction and selection.

The optimization selector evaluates four candidate optimization levels and recommends the level with the lowest predicted error.

The recommendation is based on model predictions; the API does not execute quantum circuits or perform live hardware transpilation.

## 7. Experimental Results

The repository contains repeated-evaluation summaries in `results/`.

### Corrected within-environment evaluation

Mean metrics from the committed evaluation summary:

| Environment | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| B — Depolarizing | Linear Regression | 0.02986 | 0.03734 | 0.2593 |
| B — Depolarizing | Random Forest | 0.03281 | 0.03993 | 0.2737 |
| C — Bit-flip | Linear Regression | 0.04196 | 0.05228 | -0.2023 |
| C — Bit-flip | Random Forest | 0.04924 | 0.05947 | -0.5527 |
| D — Readout | Linear Regression | 0.01795 | 0.02194 | -0.2765 |
| D — Readout | Random Forest | 0.01800 | 0.02199 | -0.4209 |

The results show that model performance varies across environments. Random Forest does not consistently outperform Linear Regression.

### Cross-environment evaluation

Random Forest mean MAE across the saved transfer experiments:

| Training → Testing environment | MAE |
|---|---:|
| B → C | 0.04403 |
| B → D | 0.11426 |
| C → B | 0.04637 |
| C → D | 0.13645 |
| D → B | 0.12112 |
| D → C | 0.15084 |

These results highlight the challenges of generalizing models across different noise environments.

For complete metrics, see:

- `results/corrected_model_evaluation_summary.csv`
- `results/corrected_cross_environment_summary.csv`

See [Research Methodology](docs/RESEARCH_METHODOLOGY.md) for further details.

## 8. Project Structure

```text
MCA_Quantum_Project/
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── public/
│   └── src/
│
├── dataset/
│   └── Prepared experimental datasets
│
├── preprocessing/
│   ├── data/
│   ├── extract_qasm_features.py
│   └── prepare_data.py
│
├── models/
│   ├── train_baseline.py
│   ├── train_optimization_selector.py
│   ├── environment_aware_experiment.py
│   ├── transfer_experiment.py
│   └── Other analysis and evaluation scripts
│
├── results/
│   ├── corrected_model_evaluation_summary.csv
│   └── corrected_cross_environment_summary.csv
│
├── docs/
│   ├── ARCHITECTURE.md
│   └── RESEARCH_METHODOLOGY.md
│
├── README.md
└── .gitignore
```

## 9. Installation and Execution

### Prerequisites

- Python 3.10 or later
- Node.js and npm
- Git

### Clone the repository

```bash
git clone https://github.com/Hrithika56/Quantum-Circuit-Reliability-Optimization_Cross_Tranfermation.git
cd Quantum-Circuit-Reliability-Optimization_Cross_Tranfermation
```

### Set up the Python environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the backend and ML dependencies:

```bash
python -m pip install fastapi uvicorn pandas numpy scikit-learn joblib
```

### Train the optimization selector

The trained model artifact is generated locally and is not included in GitHub.

```bash
python models/train_optimization_selector.py
```

The training script uses the prepared optimization-environment dataset and saves the model artifact for API inference.

### Start the FastAPI backend

From the repository root:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation:

`http://127.0.0.1:8000/docs`

### Start the React frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

The Vite development server normally runs at:

`http://localhost:5173`

## 10. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome endpoint |
| GET | `/health` | Service health and model status |
| POST | `/register` | Create an account and start a session |
| POST | `/login` | Sign in and start a session |
| POST | `/logout` | End the session |
| POST | `/reset-password` | Reset a password with a recovery code |
| POST | `/predict` | Predicts errors for optimization levels |

The prediction endpoint accepts circuit characteristics and an environment label, evaluates the four optimization levels, and returns the predicted errors and recommendation.

## 11. Limitations and Future Work

- Validate model performance using additional independent datasets.
- Improve generalization across different quantum environments.
- Explore additional circuit-level and hardware-level features.
- Evaluate predictions using real quantum hardware or validated hardware-calibration data.
- Improve model interpretability and optimization selection accuracy.
- Replace prototype login with secure authentication before deployment.
- Make frontend and backend configuration suitable for hosted deployment.

## 12. Research Scope

This project is an experimental investigation into the use of machine learning for quantum circuit reliability analysis and optimization selection. Its results are limited to the datasets, feature representations and evaluation procedures used in the experiments.

---

**Developed as an MCA research and software engineering project.**
