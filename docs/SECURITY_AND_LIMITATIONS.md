# Security, Limitations and Responsible Use

## 1. Overview

This project is an academic research prototype for quantum circuit reliability prediction and optimization-level recommendation using machine learning.

This document describes the current implementation boundaries, security considerations and limitations that should be addressed before production deployment.

## 2. Security Considerations

### 2.1 Authentication

The current application contains a prototype login endpoint.

It is not intended to provide production-grade authentication.

Before deployment, the authentication mechanism should be replaced with a secure implementation that includes:

- Secure password hashing.
- Token-based authentication.
- Input validation.
- Appropriate authorization controls.
- Protection against brute-force login attempts.

### 2.2 API Security

The FastAPI backend exposes endpoints for health checks and prediction requests.

Before public deployment, consider implementing:

- Request validation and input constraints.
- Rate limiting.
- Secure CORS configuration.
- Appropriate error handling.
- HTTPS communication.
- API access controls where required.

### 2.3 Sensitive Information

Credentials, API keys, access tokens and other sensitive information should never be committed to the public repository.

Environment variables or a suitable secret-management solution should be used for sensitive configuration.

## 3. Model and Prediction Limitations

### 3.1 Dataset Dependency

Model predictions depend on the quality, coverage and characteristics of the datasets used during training.

Predictions may be unreliable for circuit configurations that differ significantly from the training data.

### 3.2 Environment Dependency

The project evaluates three prepared experimental environment representations:

- Depolarizing noise.
- Bit-flip noise.
- Readout noise.

These representations do not establish compatibility with every real quantum processor or hardware configuration.

### 3.3 Prediction Uncertainty

The system provides predicted error values. These values are estimates produced by a trained machine learning model.

They should not be treated as exact measurements or guarantees of circuit reliability.

### 3.4 Optimization Recommendation

The recommended optimization level is selected by comparing predicted errors for the available candidate levels.

The system does not currently establish that the recommendation improves performance on real quantum hardware.

## 4. Data and Reproducibility Considerations

For reproducible experiments:

- Preserve the original dataset source and licensing information.
- Document preprocessing operations.
- Record model configurations and evaluation procedures.
- Maintain experiment outputs.
- Record software dependencies and versions.
- Keep large datasets and generated artifacts appropriately managed.

The trained optimization selector model is generated locally and is not included in the repository.

## 5. Current Implementation Boundaries

| Area | Current implementation |
|---|---|
| User interface | React dashboard |
| Backend | FastAPI application |
| Prediction | Trained machine learning model |
| Optimization selection | Lowest predicted error among four levels |
| Experiment data | Prepared datasets |
| Prediction history | Client-side storage |
| Authentication | Prototype login endpoint |
| Quantum hardware execution | Not implemented |
| Live hardware calibration | Not implemented |
| Persistent server-side history | Not implemented |

## 6. Responsible Use

This application is intended for academic research, experimentation and demonstration.

Its predictions should not be used as a substitute for actual quantum hardware benchmarking, validated circuit simulation or hardware calibration.

Research conclusions should be limited to the datasets and experimental procedures used.

## 7. Future Improvements

Potential improvements include:

1. Implement secure authentication.
2. Add API request rate limiting.
3. Improve model validation and generalization.
4. Integrate independently validated quantum simulation workflows.
5. Evaluate predictions against real quantum hardware.
6. Introduce persistent experiment storage.
7. Add automated testing and deployment pipelines.
8. Improve dependency and model version management.

## 8. Conclusion

The current implementation demonstrates an integrated software prototype for machine learning-based quantum circuit reliability analysis.

Its architecture provides a foundation for further research, while its experimental and deployment limitations define the work required before production or real-hardware use.

---

**Document:** Security, Limitations and Responsible Use