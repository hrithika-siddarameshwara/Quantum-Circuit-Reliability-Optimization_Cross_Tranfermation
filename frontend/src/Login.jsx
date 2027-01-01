
import { useState } from "react";
import "./Login.css";

const API_URL = import.meta.env.DEV ? "http://127.0.0.1:8000" : "/api";

export default function Login({ onLogin }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/login`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ username, password }),
      });

      const data = await response.json();

      if (!response.ok || data.success === false) {
        throw new Error(data.detail || data.message || "Invalid login credentials.");
      }

      onLogin(data.username || username);
    } catch (err) {
      setError(
        err.message || "Unable to connect. Please check that the backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="login-screen">
      <div className="login-glow login-glow-one" />
      <div className="login-glow login-glow-two" />

      <section className="login-card">
        <div className="login-brand">
          <div className="login-logo" aria-hidden="true">
            <svg viewBox="0 0 48 48" fill="none">
              <ellipse
                cx="24"
                cy="24"
                rx="19"
                ry="8"
                stroke="currentColor"
                strokeWidth="1.7"
                transform="rotate(-35 24 24)"
              />
              <ellipse
                cx="24"
                cy="24"
                rx="19"
                ry="8"
                stroke="currentColor"
                strokeWidth="1.7"
                transform="rotate(35 24 24)"
              />
              <circle cx="24" cy="24" r="3.5" fill="currentColor" />
            </svg>
          </div>

          <span className="login-brand-name">QUANTUM ML</span>
        </div>

        <div className="login-heading">
          <h1>Welcome back</h1>
          <p>Sign in to access your Quantum Circuit Optimizer.</p>
        </div>

        <form className="login-form" onSubmit={handleSubmit}>
          <div className="login-field">
            <label htmlFor="username">Username</label>
            <input
              id="username"
              type="text"
              autoComplete="username"
              placeholder="Enter your username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              required
            />
          </div>

          <div className="login-field">
            <label htmlFor="password">Password</label>
            <div className="password-wrapper">
              <input
                id="password"
                type={showPassword ? "text" : "password"}
                autoComplete="current-password"
                placeholder="Enter your password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                required
              />

              <button
                type="button"
                className="password-toggle"
                onClick={() => setShowPassword((previous) => !previous)}
                aria-label={showPassword ? "Hide password" : "Show password"}
              >
                {showPassword ? "Hide" : "Show"}
              </button>
            </div>
          </div>

          {error && (
            <div className="login-error" role="alert">
              {error}
            </div>
          )}

          <button className="login-submit" type="submit" disabled={loading}>
            {loading ? "Signing in..." : "Sign In"}
            {!loading && <span aria-hidden="true">→</span>}
          </button>
        </form>

        <div className="login-divider">
          <span />
          <span className="login-divider-text">QUANTUM CIRCUIT OPTIMIZATION</span>
          <span />
        </div>

        <p className="login-footer">
          Machine learning for smarter circuit optimization
        </p>
      </section>
    </main>
  );
}
