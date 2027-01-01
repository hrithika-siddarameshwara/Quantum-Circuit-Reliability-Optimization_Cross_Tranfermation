import { useState } from "react";
import Login from "./Login";
import "./App.css";

const API_URL = import.meta.env.DEV ? "http://127.0.0.1:8000" : "/api";

function App() {
  // ============================================================
  // LOGIN STATE
  // ============================================================

  const [loggedIn, setLoggedIn] = useState(
    Boolean(sessionStorage.getItem("quantum_token"))
  );

  const [username, setUsername] = useState(
    sessionStorage.getItem("quantum_username") || ""
  );

  // ============================================================
  // CIRCUIT FORM STATE
  // ============================================================

  const [formData, setFormData] = useState({
    circuit_type: "random",
    gate_count: 65,
    circuit_depth: 17,
    two_qubit_gates: 13,
    environment: "B",
  });

  // ============================================================
  // PREDICTION STATE
  // ============================================================

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // ============================================================
  // PREDICTION HISTORY
  // ============================================================

  const historyKey = (user) => `quantum_prediction_history:${user}`;

  const loadHistory = (user) => {
    try {
      return JSON.parse(localStorage.getItem(historyKey(user))) || [];
    } catch {
      return [];
    }
  };

  const [predictionHistory, setPredictionHistory] = useState(() =>
    loadHistory(username)
  );

  // ============================================================
  // LOGIN
  // ============================================================

  const handleLogin = (user, token) => {
    setUsername(user);
    setPredictionHistory(loadHistory(user));
    setLoggedIn(true);

    sessionStorage.setItem("quantum_token", token);
    sessionStorage.setItem("quantum_username", user);
  };

  // ============================================================
  // LOGOUT
  // ============================================================

  const handleLogout = () => {
    fetch(`${API_URL}/logout`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${sessionStorage.getItem("quantum_token")}`,
      },
    }).catch(() => {});

    sessionStorage.removeItem("quantum_token");
    sessionStorage.removeItem("quantum_username");

    setLoggedIn(false);
    setUsername("");
    setResult(null);
    setError("");
  };

  // ============================================================
  // FORM CHANGE
  // ============================================================

  const handleChange = (event) => {
    const { name, value } = event.target;

    setFormData((previous) => ({
      ...previous,
      [name]:
        name === "gate_count" ||
        name === "circuit_depth" ||
        name === "two_qubit_gates"
          ? Number(value)
          : value,
    }));

    setResult(null);
    setError("");
  };

  // ============================================================
  // PREDICT
  // ============================================================

  const handlePredict = async () => {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(
        `${API_URL}/predict`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          Authorization: `Bearer ${sessionStorage.getItem("quantum_token")}`,
        },
          body: JSON.stringify(formData),
        }
      );

      const data = await response.json();


      if (response.status === 401) {

        handleLogout();

        return;

      }


      if (!response.ok) {
        throw new Error(
          data.detail || "Prediction failed."
        );
      }

      setResult(data);

      // Save prediction to browser history
      const historyEntry = {
        id: Date.now(),
        timestamp: new Date().toLocaleString(),
        circuit_type: formData.circuit_type,
        environment: formData.environment,
        gate_count: formData.gate_count,
        circuit_depth: formData.circuit_depth,
        two_qubit_gates: formData.two_qubit_gates,
        predictions: data.predictions,
        recommended_optimization_level:
          data.recommended_optimization_level,
        predicted_error: data.predicted_error,
      };

      setPredictionHistory((previous) => {
        const updated = [
          historyEntry,
          ...previous,
        ].slice(0, 20);

        localStorage.setItem(
          historyKey(username),
          JSON.stringify(updated)
        );

        return updated;
      });
    } catch (err) {
      setError(
        err.message ||
          "Unable to connect to the FastAPI backend."
      );
    } finally {
      setLoading(false);
    }
  };

  // ============================================================
  // RESET CONFIGURATION
  // ============================================================

  const handleReset = () => {
    setFormData({
      circuit_type: "random",
      gate_count: 65,
      circuit_depth: 17,
      two_qubit_gates: 13,
      environment: "B",
    });

    setResult(null);
    setError("");
  };

  // ============================================================
  // CLEAR HISTORY
  // ============================================================

  const clearHistory = () => {
    localStorage.removeItem(
      historyKey(username)
    );

    setPredictionHistory([]);
  };

  // ============================================================
  // LOGIN SCREEN
  // ============================================================

  if (!loggedIn) {
    return <Login onLogin={handleLogin} />;
  }

  // ============================================================
  // DASHBOARD
  // ============================================================

  return (
    <div className="app">

      {/* ======================================================
          HEADER
      ====================================================== */}

      <header className="header">

        <div className="brand-section">

          <div className="brand-icon">
            ⚛
          </div>

          <div>
            <h1>
              Quantum Circuit Optimizer
            </h1>

            <p>
              ML-Based Optimization Across Quantum
              Execution Environments
            </p>
          </div>

        </div>

        <div className="user-section">

          <div className="user-info">

            <span className="user-status"></span>

            <div>
              <span className="user-label">
                Researcher
              </span>

              <strong>
                {username}
              </strong>
            </div>

          </div>

          <button
            className="logout-button"
            onClick={handleLogout}
          >
            Logout
          </button>

        </div>

      </header>

      {/* ======================================================
          MAIN
      ====================================================== */}

      <main className="container">

        {/* ====================================================
            HERO
        ==================================================== */}

        <section className="welcome-section">

          <div>

            <span className="eyebrow">
              QUANTUM ML LAB
            </span>

            <h2>
              Optimize your quantum circuit
            </h2>

            <p>
              Configure a quantum circuit and execution
              environment. The trained machine learning model
              evaluates optimization levels 0–3 and recommends
              the configuration with the lowest predicted error.
            </p>

          </div>

          <div className="flow-indicator">

            <span>INPUT</span>
            <span>→</span>
            <span>ML MODEL</span>
            <span>→</span>
            <span>RECOMMENDATION</span>

          </div>

        </section>

        {/* ====================================================
            PROJECT STATS
        ==================================================== */}

        <section className="stats-grid">

          <div className="stat-card">
            <span className="stat-icon">🧠</span>
            <strong>ML Model</strong>
            <span>Random Forest</span>
          </div>

          <div className="stat-card">
            <span className="stat-icon">⚛</span>
            <strong>5,000</strong>
            <span>Quantum Circuits</span>
          </div>

          <div className="stat-card">
            <span className="stat-icon">🌐</span>
            <strong>3</strong>
            <span>Execution Environments</span>
          </div>

          <div className="stat-card">
            <span className="stat-icon">🎯</span>
            <strong>4</strong>
            <span>Optimization Levels</span>
          </div>

        </section>

        {/* ====================================================
            SECTION 01 — CIRCUIT CONFIGURATION
        ==================================================== */}

        <section className="card input-card">

          <div className="card-heading">

            <div className="heading-left">

              <span className="step-number">
                01
              </span>

              <div>
                <h2>
                  Circuit Configuration
                </h2>

                <p className="section-description">
                  Define the characteristics of the quantum circuit.
                </p>
              </div>

            </div>

          </div>

          <div className="form-grid">

            <div className="form-group">

              <label>
                Circuit Type
              </label>

              <select
                name="circuit_type"
                value={formData.circuit_type}
                onChange={handleChange}
              >
                <option value="random">
                  Random
                </option>

                <option value="ghz">
                  GHZ
                </option>

                <option value="rotation">
                  Rotation
                </option>

                <option value="entanglement">
                  Entanglement
                </option>

                <option value="qft_like">
                  QFT-like
                </option>
              </select>

              <small>
                Type of quantum circuit being analyzed.
              </small>

            </div>

            <div className="form-group">

              <label>
                Execution Environment
              </label>

              <select
                name="environment"
                value={formData.environment}
                onChange={handleChange}
              >
                <option value="B">
                  Environment B
                </option>

                <option value="C">
                  Environment C
                </option>

                <option value="D">
                  Environment D
                </option>
              </select>

              <small>
                Noise characteristics used by the model.
              </small>

            </div>

            <div className="form-group range-form-group">

              <label className="range-label" htmlFor="gate_count">
                <span>Gate Count</span>
                <strong className="range-current-value">{formData.gate_count}</strong>
              </label>

              <input
                id="gate_count"
                className="feature-range"
                type="range"
                name="gate_count"
                min="12"
                max="198"
                step="1"
                value={formData.gate_count}
                onChange={handleChange}
              />

              <div className="range-endpoints"><span>Min: 12</span><span>Max: 198</span></div>
              <small>Total number of gates in the circuit. Range based on the 5,000-circuit dataset.</small>

            </div>

            <div className="form-group range-form-group">

              <label className="range-label" htmlFor="circuit_depth">
                <span>Circuit Depth</span>
                <strong className="range-current-value">{formData.circuit_depth}</strong>
              </label>

              <input
                id="circuit_depth"
                className="feature-range"
                type="range"
                name="circuit_depth"
                min="7"
                max="33"
                step="1"
                value={formData.circuit_depth}
                onChange={handleChange}
              />

              <div className="range-endpoints"><span>Min: 7</span><span>Max: 33</span></div>
              <small>Maximum number of sequential operation layers. Range based on the 5,000-circuit dataset.</small>

            </div>

            <div className="form-group range-form-group">

              <label className="range-label" htmlFor="two_qubit_gates">
                <span>Two-Qubit Gates</span>
                <strong className="range-current-value">{formData.two_qubit_gates}</strong>
              </label>

              <input
                id="two_qubit_gates"
                className="feature-range"
                type="range"
                name="two_qubit_gates"
                min="0"
                max="35"
                step="1"
                value={formData.two_qubit_gates}
                onChange={handleChange}
              />

              <div className="range-endpoints"><span>Min: 0</span><span>Max: 35</span></div>
              <small>Number of operations involving two qubits. Range based on the 5,000-circuit dataset.</small>

            </div>

          </div>

          <div className="action-buttons">

            <button
              className="predict-button"
              onClick={handlePredict}
              disabled={loading}
            >
              {loading
                ? "⟳ Analyzing Circuit..."
                : "✦ Analyze & Predict Optimization"}
            </button>

            <button
              className="reset-button"
              onClick={handleReset}
              disabled={loading}
            >
              ↺ Reset Configuration
            </button>

          </div>

          {error && (
            <div className="error-box">

              <strong>
                Prediction Error
              </strong>

              <span>
                {error}
              </span>

            </div>
          )}

        </section>

        {/* ====================================================
            SECTION 02 — OPTIMIZATION ANALYSIS
        ==================================================== */}

        {result && (
          <section className="card results-card">

            <div className="results-header">

              <div className="heading-left">

                <span className="step-number">
                  02
                </span>

                <div>
                  <h2>
                    Optimization Analysis
                  </h2>

                  <p className="section-description">
                    ML predictions for optimization levels 0–3.
                  </p>
                </div>

              </div>

              <div className="recommendation-badge">

                <span>
                  RECOMMENDED
                </span>

                <strong>
                  Level{" "}
                  {result.recommended_optimization_level}
                </strong>

              </div>

            </div>

            <div className="prediction-grid">

              {result.predictions.map((prediction) => (

                <div
                  className={`prediction-card ${
                    prediction.optimization_level ===
                    result.recommended_optimization_level
                      ? "recommended"
                      : ""
                  }`}
                  key={prediction.optimization_level}
                >

                  <div className="prediction-level">
                    <span>
                      LEVEL
                    </span>

                    <strong>
                      {prediction.optimization_level}
                    </strong>
                  </div>

                  <div className="prediction-value">
                    <span>
                      Predicted Error
                    </span>

                    <strong>
                      {Number(
                        prediction.predicted_error
                      ).toFixed(6)}
                    </strong>
                  </div>

                  {prediction.optimization_level ===
                    result.recommended_optimization_level && (
                    <span className="best-label">
                      ★ Best predicted option
                    </span>
                  )}

                </div>

              ))}

            </div>

            <div className="recommendation-box">

              <div className="recommendation-icon">
                ✓
              </div>

              <div>

                <span>
                  ML RECOMMENDATION
                </span>

                <h3>
                  Use Optimization Level{" "}
                  {result.recommended_optimization_level}
                </h3>

                <p>
                  This level has the lowest predicted
                  error among the evaluated optimization
                  configurations.
                </p>

              </div>

            </div>

            <div className="optimizer-demo-note">
              <small>Live optimization recommendations are model-based demonstrations. The preliminary optimization-selector experiment is separate from the corrected research evaluation presented below.</small>
            </div>

            <div className="how-it-works">

              <h3>
                How it works
              </h3>

              <div className="mini-flow">

                <div>
                  <span>01</span>
                  <strong>Input Features</strong>
                  <small>
                    Circuit characteristics
                  </small>
                </div>

                <div className="flow-arrow">
                  →
                </div>

                <div>
                  <span>02</span>
                  <strong>Random Forest</strong>
                  <small>
                    Predict error
                  </small>
                </div>

                <div className="flow-arrow">
                  →
                </div>

                <div>
                  <span>03</span>
                  <strong>Optimization</strong>
                  <small>
                    Select lowest error
                  </small>
                </div>

              </div>

            </div>

          </section>
        )}

        {/* ====================================================
            SECTION 03 — PREDICTION HISTORY
        ==================================================== */}

        <section className="card history-card">

          <div className="history-header">

            <div className="heading-left">

              <span className="step-number">
                03
              </span>

              <div>
                <h2>
                  Prediction History
                </h2>

                <p className="section-description">
                  Recent optimization predictions from this browser.
                </p>
              </div>

            </div>

            {predictionHistory.length > 0 && (
              <button
                className="clear-history-button"
                onClick={clearHistory}
              >
                Clear History
              </button>
            )}

          </div>

          {predictionHistory.length === 0 ? (

            <div className="history-empty">

              <div className="history-empty-icon">
                ◌
              </div>

              <h3>
                No predictions yet
              </h3>

              <p>
                Run a prediction and it will appear here automatically.
              </p>

            </div>

          ) : (

            <div className="history-list">

              {predictionHistory.map((item) => (

                <div
                  className="history-item"
                  key={item.id}
                >

                  <div className="history-main">

                    <div className="history-title-row">

                      <strong>
                        {item.circuit_type}
                      </strong>

                      <span className="history-environment">
                        Environment {item.environment}
                      </span>

                      <span className="history-time">
                        {item.timestamp}
                      </span>

                    </div>

                    <div className="history-details">

                      <span>
                        Gates: {item.gate_count}
                      </span>

                      <span>
                        Depth: {item.circuit_depth}
                      </span>

                      <span>
                        2-Q Gates: {item.two_qubit_gates}
                      </span>

                    </div>

                  </div>

                  <div className="history-result">

                    <span>
                      Recommended
                    </span>

                    <strong>
                      Level{" "}
                      {item.recommended_optimization_level}
                    </strong>

                    <small>
                      Error:{" "}
                      {Number(
                        item.predicted_error
                      ).toFixed(6)}
                    </small>

                  </div>

                </div>

              ))}

            </div>

          )}

        </section>

        {/* ====================================================
            SECTION 04 — RESEARCH RESULTS
        ==================================================== */}

        <section className="card research-results-card">

          <div className="card-heading">

            <div className="heading-left">

              <span className="step-number">
                04
              </span>

              <div>
                <h2>
                  Research Results
                </h2>

                <p className="section-description">
                  Corrected within-environment evaluation using 10 grouped train/test splits.
                </p>
              </div>

            </div>

          </div>

          <div className="metrics-grid">

            <div className="metric-card">
              <span>ENVIRONMENT B</span>
              <strong>0.02986</strong>
              <small>Linear Regression mean MAE</small>
            </div>

            <div className="metric-card">
              <span>ENVIRONMENT C</span>
              <strong>0.04196</strong>
              <small>Linear Regression mean MAE</small>
            </div>

            <div className="metric-card">
              <span>ENVIRONMENT D</span>
              <strong>0.01795</strong>
              <small>Linear Regression mean MAE</small>
            </div>

            <div className="metric-card">
              <span>EVALUATION</span>
              <strong>10</strong>
              <small>Grouped train/test splits per environment</small>
            </div>

          </div>

          <div className="research-highlight">

            <span>KEY RESULT</span>

            <h3>Prediction performance varies by noise environment</h3>

            <p>
              In the corrected grouped evaluation, Linear Regression had the lowest average MAE and RMSE in each environment among the compared models. However, average R² was modest in Environment B and negative in C and D, and results varied substantially across splits. These results do not support a claim of universally strong prediction.
            </p>

          </div>

          <div className="environment-note">
            <strong>Evaluation note:</strong> The reported metrics are averages across 10 grouped splits. Identical structural feature patterns were kept within the same split group to reduce leakage. Experiments use simulated noise and finite-shot measurements; no quantum hardware validation was performed.
          </div>

        </section>

        {/* ====================================================
            SECTION 05 — EXECUTION ENVIRONMENTS
        ==================================================== */}

        <section className="card environment-card">

          <div className="card-heading">

            <div className="heading-left">

              <span className="step-number">
                05
              </span>

              <div>
                <h2>
                  Execution Environments
                </h2>

                <p className="section-description">
                  Controlled environments used during experimentation.
                </p>
              </div>

            </div>

          </div>

          <div className="environment-grid">

            <div className="environment-item">

              <div className="environment-top">
                <span className="environment-code">
                  B
                </span>

                <div>
                  <strong>
                    Depolarizing Noise
                  </strong>

                  <small>
                    Gate-level noise environment
                  </small>
                </div>
              </div>

              <div className="environment-values">

                <span>
                  1-Q Error
                  <strong>
                    0.01
                  </strong>
                </span>

                <span>
                  2-Q Error
                  <strong>
                    0.03
                  </strong>
                </span>

              </div>

            </div>

            <div className="environment-item">

              <div className="environment-top">
                <span className="environment-code">
                  C
                </span>

                <div>
                  <strong>
                    Bit-Flip Noise
                  </strong>

                  <small>
                    Alternative gate-noise mechanism
                  </small>
                </div>
              </div>

              <div className="environment-values">

                <span>
                  1-Q Error
                  <strong>
                    0.01
                  </strong>
                </span>

                <span>
                  2-Q Error
                  <strong>
                    0.03
                  </strong>
                </span>

              </div>

            </div>

            <div className="environment-item">

              <div className="environment-top">
                <span className="environment-code">
                  D
                </span>

                <div>
                  <strong>
                    Readout Noise
                  </strong>

                  <small>
                    Different noise mechanism
                  </small>
                </div>
              </div>

              <div className="environment-values">

                <span>
                  Gate Noise
                  <strong>
                    0.00
                  </strong>
                </span>

                <span>
                  Readout
                  <strong>
                    Active
                  </strong>
                </span>

              </div>

            </div>

          </div>

          <div className="environment-note">

            <strong>
              Research note:
            </strong>

            <span>
              Environment D represents a different noise mechanism.
              The readout indicator shown in the system is an environment
              encoding used by the model, not a claim of 100% physical noise.
            </span>

          </div>

        </section>

        {/* ====================================================
            SECTION 06 — CROSS ENVIRONMENT TRANSFER
        ==================================================== */}

        <section className="card transfer-card">

          <div className="card-heading">

            <div className="heading-left">

              <span className="step-number">
                06
              </span>

              <div>
                <h2>
                  Cross-Environment Transfer
                </h2>

                <p className="section-description">
                  Results for all six source-to-target environment transfer directions. Metrics are averaged across 10 grouped splits.
                </p>
              </div>

            </div>

          </div>

          <div className="transfer-flow">

            <div className="transfer-node">

              <span>
                B
              </span>

              <strong>
                Depolarizing
              </strong>

              <small>
                Example source
              </small>

            </div>

            <div className="transfer-arrow">
              →
            </div>

            <div className="transfer-node">

              <span>
                C
              </span>

              <strong>
                Bit-Flip
              </strong>

              <small>
                Example target
              </small>

            </div>

          </div>

          <div className="transfer-results">

            {([
              { direction: "B → C", model: "Random Forest", mae: "0.044026", rmse: "0.056279", r2: "−0.268269" },
              { direction: "B → D", model: "Random Forest", mae: "0.114260", rmse: "0.121121", r2: "−66.058658" },
              { direction: "C → B", model: "Linear Regression", mae: "0.032289", rmse: "0.041341", r2: "0.147947" },
              { direction: "C → D", model: "Random Forest", mae: "0.136452", rmse: "0.142497", r2: "−87.060444" },
              { direction: "D → B", model: "Mean Baseline", mae: "0.112191", rmse: "0.122838", r2: "−5.835241" },
              { direction: "D → C", model: "Mean Baseline", mae: "0.141908", rmse: "0.151610", r2: "−7.684495" },
            ]).map((item) => (
              <div className="transfer-result" key={item.direction}>
                <div className="transfer-result-title">
                  <strong>{item.direction}</strong>
                  <span>Best average MAE: {item.model}</span>
                </div>
                <div className="transfer-metrics">
                  <span>MAE<strong>{item.mae}</strong></span>
                  <span>RMSE<strong>{item.rmse}</strong></span>
                  <span>R²<strong>{item.r2}</strong></span>
                </div>
              </div>
            ))}

          </div>

          <div className="finding-box">

            <span>
              KEY FINDING
            </span>

            <h3>
              Cross-environment generalization is inconsistent and asymmetric.
            </h3>

            <p>
              Performance depends on the source and target noise environments. Some transfers outperform the source-mean baseline, while other directions—especially transfers involving Environment D—are poor. The results do not show a universal transfer benefit.
            </p>

          </div>

          <div className="unseen-environment-box">

            <div>

              <span>
                UNSEEN ENVIRONMENT
              </span>

              <h3>
                Cross-environment transfer to D
              </h3>

              <p>
                Transfers involving the readout-noise Environment D show substantial distribution shift and inconsistent performance. In some D-to-B and D-to-C cases, the source-mean baseline performs better than the ML models on average MAE.
              </p>

            </div>

            <strong>
              Distribution Shift
            </strong>

          </div>

        </section>

        {/* ====================================================
            SECTION 07 — RESEARCH FINDINGS
        ==================================================== */}

        <section className="card findings-card">

          <div className="card-heading">

            <div className="heading-left">

              <span className="step-number">
                07
              </span>

              <div>
                <h2>
                  Research Findings
                </h2>

                <p className="section-description">
                  Summary of the main experimental observations.
                </p>
              </div>

            </div>

          </div>

          <div className="findings-grid">

            <div className="finding-card">
              <span className="finding-number">01</span>
              <h3>Environment-Dependent Prediction</h3>
              <strong>Variable performance</strong>
              <p>Within-environment prediction metrics differ across B, C, and D. R² is modest in B and negative on average in C and D, so prediction quality is not uniformly strong.</p>
            </div>

            <div className="finding-card">
              <span className="finding-number">02</span>
              <h3>Asymmetric Transfer</h3>
              <strong>B ↔ C is not identical</strong>
              <p>Transfer performance depends on the direction. For example, C → B Linear Regression achieved mean MAE 0.032289, while B → C Random Forest achieved mean MAE 0.044026.</p>
            </div>

            <div className="finding-card">
              <span className="finding-number">03</span>
              <h3>Distribution Shift Challenge</h3>
              <strong>Environment D</strong>
              <p>Transfer to or from the readout-noise environment is difficult. In some directions, simple source-mean baselines outperform ML models, highlighting the need for noise-aware evaluation.</p>
            </div>

          </div>

          <div className="final-conclusion">

            <span>CONCLUSION</span>

            <h3>Machine learning can learn useful relationships, but generalization depends on the noise environment.</h3>

            <p>
              The experiments show that prediction performance varies across simulated noise environments and that cross-environment generalization is inconsistent and asymmetric. Distribution shift is an important challenge for ML-based quantum circuit error prediction. The results are simulation-based and should not be interpreted as validated quantum-hardware performance.
            </p>

          </div>

          <div className="environment-note">
            <strong>Limitations:</strong> Simulated environments only; finite-shot distribution error; grouped split evaluation over repeated structural feature patterns; no physical quantum-hardware experiments; optimization-selector results remain preliminary and are not the corrected research evaluation shown here.
          </div>

        </section>

        {/* ====================================================
            SYSTEM METHODOLOGY
        ==================================================== */}

        <section className="card methodology-card">

          <div className="card-heading">

            <div className="heading-left">

              <span className="step-number">
                ML
              </span>

              <div>
                <h2>
                  System Methodology
                </h2>

                <p className="section-description">
                  End-to-end workflow of the proposed system.
                </p>
              </div>

            </div>

          </div>

          <div className="methodology-flow">

            <div className="methodology-step">
              <span>01</span>
              <strong>
                Circuit Input
              </strong>
              <small>
                Circuit characteristics
              </small>
            </div>

            <div className="methodology-arrow">
              →
            </div>

            <div className="methodology-step">
              <span>02</span>
              <strong>
                Environment
              </strong>
              <small>
                Noise characteristics
              </small>
            </div>

            <div className="methodology-arrow">
              →
            </div>

            <div className="methodology-step">
              <span>03</span>
              <strong>
                ML Prediction
              </strong>
              <small>
                Random Forest
              </small>
            </div>

            <div className="methodology-arrow">
              →
            </div>

            <div className="methodology-step">
              <span>04</span>
              <strong>
                Recommendation
              </strong>
              <small>
                Lowest predicted error
              </small>
            </div>

          </div>

        </section>

        {/* ====================================================
            FOOTER
        ==================================================== */}

        <footer className="footer">

          <div>

            <strong>
              Quantum Circuit Optimizer
            </strong>

            <span>
              Machine Learning-Based Quantum Optimization
            </span>

          </div>

          <div>

            <span>
              Hrithika S
            </span>

            {/* <span>
              PES1PG25CA085
            </span> */}

            <span>
              MCA
            </span>

          </div>

        </footer>

      </main>

    </div>
  );
}

export default App;
