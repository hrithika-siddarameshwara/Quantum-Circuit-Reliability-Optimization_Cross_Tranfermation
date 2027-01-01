# System Architecture

## 1. Overview

The Quantum Circuit Reliability Prediction and Cross-Environment Optimization project follows a layered architecture that separates the user interface, application services, machine learning inference and research data processing.

The system consists of:

- Presentation Layer
- Application Layer
- Machine Learning Layer
- Data Processing Layer
- Data Layer

The React frontend communicates with the FastAPI backend through HTTP requests. The backend prepares prediction inputs, invokes the trained machine learning model and returns optimization recommendations to the frontend.

## 2. High-Level Architecture

```mermaid
flowchart TB
    U["User"]
    subgraph PL["Presentation Layer"]
        FE["React Dashboard<br/>Vite"]
    end

    subgraph AL["Application Layer"]
        API["FastAPI Backend"]
        VALID["Input Validation<br/>and Feature Preparation"]
        REC["Prediction and<br/>Recommendation Logic"]
    end

    subgraph ML["Machine Learning Layer"]
        MODEL["Trained Optimization<br/>Selector Model"]
        PRED["Predicted Error for<br/>Optimization Levels 0–3"]
    end

    subgraph DL["Data Layer"]
        DATA["Prepared Experimental<br/>Datasets"]
        ART["Saved Model Artifact<br/>Joblib"]
        RESULTS["Evaluation Results<br/>CSV"]
    end

    subgraph DP["Offline Data Processing Layer"]
        PRE["Data Preparation"]
        FEAT["Circuit Feature Analysis"]
        TRAIN["Model Training<br/>and Evaluation"]
    end

    U --> FE
    FE <-->|"HTTP / JSON"| API
    API --> VALID
    VALID --> REC
    REC --> MODEL
    MODEL --> PRED
    PRED --> REC
    REC --> API
    API --> FE

    DATA --> PRE
    PRE --> FEAT
    FEAT --> TRAIN
    TRAIN --> ART
    TRAIN --> RESULTS
    ART -. "Loaded during startup" .-> MODEL
    DATA -. "Training input" .-> TRAIN
```

## 3. Architectural Layers

### 3.1 Presentation Layer

**Technology:** React, JavaScript and Vite

The presentation layer provides the user-facing dashboard.

Responsibilities:

- Collect circuit characteristics from the user.
- Accept the selected experimental environment.
- Send prediction requests to the backend.
- Display predicted errors for the available optimization levels.
- Present the recommended optimization level.
- Maintain client-side prediction history.

**Main component:** `frontend/src/App.jsx`

### 3.2 Application Layer

**Technology:** Python and FastAPI

The application layer acts as the communication bridge between the frontend and machine learning components.

Responsibilities:

- Expose REST API endpoints.
- Accept and validate incoming prediction requests.
- Prepare input features for model inference.
- Load and access the trained model.
- Coordinate prediction and recommendation logic.
- Return structured prediction results.

**Main component:** `backend/main.py`

### 3.3 Machine Learning Layer

**Technology:** Scikit-learn, Pandas, NumPy and Joblib

The machine learning layer performs model-based error estimation.

Responsibilities:

- Use the trained optimization selector.
- Evaluate candidate optimization levels.
- Estimate the expected error for each candidate.
- Identify the candidate with the lowest predicted error.
- Return the recommendation to the application layer.

The system evaluates optimization levels 0, 1, 2 and 3.

The recommendation is based on predicted values, not on live quantum circuit execution.

### 3.4 Data Processing Layer

The data processing layer supports the offline research workflow.

Responsibilities:

- Inspect and prepare experimental datasets.
- Analyze quantum circuit structural features.
- Study relationships between circuit characteristics and error.
- Prepare data for model training.
- Conduct within-environment and cross-environment experiments.
- Generate evaluation summaries.

This layer contains the preprocessing and research scripts.

### 3.5 Data Layer

The data layer stores the datasets, trained model artifacts and experiment results.

| Data resource | Purpose |
|---|---|
| `dataset/` | Prepared experimental datasets |
| `preprocessing/data/` | Structural and transpilation feature data |
| `models/` | Training scripts and model-related artifacts |
| `results/` | Evaluation summaries and experiment outputs |

The optimization selector model is generated locally through the training script. It must exist before the prediction service can perform model inference.

## 4. Data Flow

### 4.1 Model Training Flow

1. Experimental datasets are loaded.
2. Data is inspected and prepared.
3. Circuit structural features are analyzed.
4. Training features and target values are prepared.
5. Machine learning models are trained and evaluated.
6. The optimization selector is saved as a Joblib artifact.
7. Evaluation results are stored in CSV files.

### 4.2 Prediction Flow

1. The user enters circuit characteristics in the React dashboard.
2. The frontend sends an HTTP POST request to `/predict`.
3. FastAPI receives and validates the request.
4. The backend prepares the model input.
5. The trained model estimates errors for optimization levels 0–3.
6. The recommendation logic selects the level with the lowest predicted error.
7. The backend returns the prediction results.
8. The frontend displays the results to the user.

```mermaid
sequenceDiagram
    actor User
    participant UI as React Dashboard
    participant API as FastAPI Backend
    participant ML as ML Model

    User->>UI: Enter circuit characteristics
    UI->>API: POST /predict
    API->>API: Validate and prepare input
    API->>ML: Request error predictions
    ML-->>API: Predicted errors for levels 0–3
    API->>API: Select lowest predicted error
    API-->>UI: Return prediction and recommendation
    UI-->>User: Display results
```

## 5. API Design

| HTTP Method | Endpoint | Responsibility |
|---|---|---|
| GET | `/` | API welcome response |
| GET | `/health` | Check service and model status |
| POST | `/register` | Create an account and start a session |
| POST | `/login` | Sign in and start a session |
| POST | `/logout` | End the session |
| POST | `/reset-password` | Reset a password with a recovery code |
| POST | `/predict` | Predict optimization-level errors |

The frontend communicates with the backend using JSON over HTTP.

## 6. Environment Configuration

The application supports three experimental environment labels:

- **Environment B:** Depolarizing noise representation.
- **Environment C:** Bit-flip noise representation.
- **Environment D:** Readout noise representation.

The selected environment is included in the prediction request and contributes to the model input.

These labels represent the experimental dataset configuration, not live quantum hardware connections.

## 7. Design Considerations

### Modularity

Each architectural layer has a separate responsibility, making the system easier to maintain and extend.

### Separation of Concerns

The frontend handles user interaction, the backend manages API operations, and the machine learning layer handles prediction.

### Extensibility

Additional features, datasets, models and experimental environments can be incorporated in future versions.

### Reproducibility

Training scripts, prepared datasets and evaluation results are maintained separately to support research experimentation.

## 8. Current Scope and Limitations

- The application uses prepared experimental data.
- Model predictions depend on the training dataset and feature representations.
- The recommendation does not execute actual quantum circuits.
- No live quantum hardware integration is currently implemented.
- Prediction history is maintained on the client side rather than in a persistent server database.
- The prototype login endpoint requires secure authentication before production deployment.

## 9. Future Architectural Enhancements

- Integrate validated quantum circuit simulation workflows.
- Evaluate predictions against real quantum hardware data.
- Add persistent storage for experiment history.
- Introduce secure authentication and authorization.
- Add model versioning and experiment tracking.
- Improve monitoring and deployment configuration.

---

**Document:** System Architecture  
**Project:** Quantum Circuit Reliability Prediction and Cross-Environment Optimization
