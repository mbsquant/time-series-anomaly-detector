"""
Generate a synthetic time series for demo/testing purposes.

Usage:
    python examples/generate_sample_data.py

Output:
    examples/sample_data.csv
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

N_SAMPLES = 2000
timestamps = pd.date_range("2024-01-01", periods=N_SAMPLES, freq="min")

# Base signal: noisy sine wave
signal = 10 + 2 * np.sin(np.linspace(0, 40 * np.pi, N_SAMPLES)) + rng.normal(0, 0.3, N_SAMPLES)

# Inject random anomaly spikes
anomaly_idx = rng.choice(N_SAMPLES, size=20, replace=False)
signal[anomaly_idx] += rng.choice([-1, 1], size=20) * rng.uniform(5, 10, size=20)

df = pd.DataFrame({"timestamp": timestamps, "value": signal})
df.to_csv("examples/sample_data.csv", index=False)
print(f"Generated: examples/sample_data.csv ({N_SAMPLES} rows, 20 synthetic anomalies)")
