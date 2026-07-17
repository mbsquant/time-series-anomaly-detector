#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 TIME-SERIES ANOMALY DETECTION ENGINE
================================================================================

Overview
--------
This module implements an unsupervised anomaly detection pipeline for
univariate time-series data. It combines robust rolling-window statistics
with an Isolation Forest model to flag observations that deviate
significantly from their local temporal context.

Given a CSV file with a timestamp column and a numeric value column, the
engine will:

    1.  Parse and validate the input data
    2.  Engineer robust, scale-invariant temporal features
    3.  Train an Isolation Forest on the engineered feature space
    4.  Score every observation by its degree of "outlier-ness"
    5.  Flag the top-N% most anomalous points
    6.  Persist results as a CSV report and an annotated plot

Pipeline Detail
----------------
1) INGESTION (`safe_read_csv`)
       Reads the CSV from disk. Raises a descriptive error if the file is
       missing or empty, rather than failing downstream with an opaque
       pandas exception.

2) VALIDATION & CLEANING
   (`parse_timestamp`, `parse_value`, `basic_clean`)
       - Timestamps are coerced to UTC-aware datetimes; unparsable rows are
         dropped and reported.
       - Values are coerced to numeric; non-numeric rows are dropped and
         reported.
       - Rows are sorted chronologically and de-duplicated on timestamp,
         keeping the last observation for any given instant.

3) FEATURE ENGINEERING (`add_rolling_features`)
       For each configured window size (default: 5, 15, 60 samples), the
       engine computes:
         - Rolling median            : local central tendency
         - Rolling MAD (median-based): outlier-resistant dispersion measure
         - Rolling standard deviation: classical dispersion measure
         - Deviation from median     : raw local deviation
         - Robust z-score analogue   : deviation / MAD

       These features encode "how unusual is this point relative to its
       recent history" at multiple time scales, which is considerably more
       informative than the raw value alone.

4) SCALING & MODEL TRAINING
       Features are scaled with `RobustScaler` (median/IQR-based), which is
       resistant to the very outliers we are trying to detect. An
       `IsolationForest` is then trained on the scaled feature matrix. The
       algorithm isolates points via random recursive partitioning; points
       that separate from the rest of the data with fewer partitions are
       scored as more anomalous.

5) SCORING & THRESHOLDING
   (`score_anomalies`, `mark_top_percent`)
       Raw decision function output (higher = more normal) is inverted so
       that higher scores consistently mean "more anomalous". A single
       `percent` parameter drives both the model's `contamination` prior
       and the final top-N% threshold, eliminating any risk of the two
       settings disagreeing with one another.

6) OUTPUT
       - outputs/anomaly_results.csv : timestamp, value, anomaly_score, is_anomaly
       - outputs/anomaly_plot.png    : time series with anomalies overlaid
       - A run summary is logged to stdout.

7) EXECUTION MODES
       - CLI: `python anomaly_detector.py --in_csv data.csv --ts_col ts ...`
       - IDE / no-argument execution (e.g. Spyder "Run"): falls back to the
         DEFAULT_* constants defined under `__main__`.

Design Notes
------------
- All tunable parameters are grouped into a single `PipelineConfig`
  dataclass, giving one clear source of truth instead of a long, error-prone
  positional argument list.
- Logging is used instead of `print`, so the module behaves correctly when
  imported elsewhere (no unsolicited stdout output, filterable log levels).
- Intermediate feature computations use `float32` to reduce memory footprint
  and runtime on large datasets.
- Ensemble size scales with dataset size, avoiding unnecessary compute on
  small inputs and under-fitting on large ones.

Requirements
------------
    pandas, numpy, matplotlib, scikit-learn  (see requirements.txt)

Author
------
mbs

License
-------
MIT (see LICENSE)
================================================================================
"""

from __future__ import annotations

import os
import sys
import logging
import argparse
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

__all__ = [
    "PipelineConfig",
    "run_pipeline",
    "add_rolling_features",
    "fit_isolation_forest",
    "score_anomalies",
    "mark_top_percent",
]

logger = logging.getLogger("anomaly_engine")


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a simple, single-handler logger for CLI/script usage."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)


# ==============================================================================
# 1) Configuration
# ==============================================================================

@dataclass
class PipelineConfig:
    """
    Centralized configuration for a single pipeline run.

    Attributes:
        in_csv: Path to the input CSV file.
        out_dir: Directory where results (CSV + plot) are written.
        ts_col: Name of the timestamp column.
        val_col: Name of the numeric value column.
        windows: Rolling window sizes, expressed in number of samples
            (not time units).
        percent: Expected/flagged anomaly percentage. Drives both the
            Isolation Forest `contamination` prior and the final
            top-N% threshold. Must be in [0.1, 50].
        seed: Random seed for reproducibility.
    """
    in_csv: str
    out_dir: str = "outputs"
    ts_col: str = "timestamp"
    val_col: str = "value"
    windows: Sequence[int] = field(default_factory=lambda: (5, 15, 60))
    percent: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.1 <= self.percent <= 50):
            raise ValueError("percent must be between 0.1 and 50.")


# ==============================================================================
# 2) I/O & Cleaning
# ==============================================================================

def ensure_outdir(out_dir: str) -> str:
    """Create the output directory if it does not already exist."""
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def safe_read_csv(path: str) -> pd.DataFrame:
    """Read a CSV file, raising descriptive errors for missing/empty input."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Input CSV is empty.")
    return df


def parse_timestamp(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    """Coerce a column to UTC datetimes, dropping and reporting unparsable rows."""
    if ts_col not in df.columns:
        raise KeyError(f"Timestamp column not found: {ts_col}. Available columns: {list(df.columns)}")

    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    n_before = len(df)
    df = df.dropna(subset=[ts_col]).copy()
    if len(df) < n_before:
        logger.warning(f"Dropped {n_before - len(df)} row(s) with invalid timestamps.")
    return df


def parse_value(df: pd.DataFrame, val_col: str) -> pd.DataFrame:
    """Coerce a column to numeric, dropping and reporting non-numeric rows."""
    if val_col not in df.columns:
        raise KeyError(f"Value column not found: {val_col}. Available columns: {list(df.columns)}")

    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    n_before = len(df)
    df = df.dropna(subset=[val_col]).copy()
    if len(df) < n_before:
        logger.warning(f"Dropped {n_before - len(df)} row(s) with non-numeric values.")
    return df


def basic_clean(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    """Sort chronologically and de-duplicate on timestamp (keep last)."""
    df = df.sort_values(ts_col).copy()
    df = df.drop_duplicates(subset=[ts_col], keep="last").copy()
    return df.reset_index(drop=True)


# ==============================================================================
# 3) Feature Engineering
# ==============================================================================

def add_rolling_features(
    df: pd.DataFrame,
    val_col: str,
    windows: Sequence[int] = (5, 15, 60),
) -> pd.DataFrame:
    """
    Add robust rolling-window features to the dataframe.

    For each window size `w`, adds:
        roll_med_{w}             : rolling median
        roll_mad_{w}             : rolling median absolute deviation
        roll_std_{w}             : rolling standard deviation
        dev_med_{w}              : value - rolling median
        dev_med_over_mad_{w}     : (value - rolling median) / rolling MAD

    Args:
        df: Input dataframe (will be copied, not mutated in place).
        val_col: Name of the numeric column to derive features from.
        windows: Window sizes in number of samples.

    Returns:
        A new dataframe with the additional feature columns. Leading NaNs
        produced by the rolling windows are back/forward-filled.

    Notes:
        Intermediate computations use float32 to reduce memory footprint on
        large datasets.
    """
    x = df[val_col].astype(np.float32)

    for w in windows:
        min_periods = max(2, w // 3)
        roller = x.rolling(w, min_periods=min_periods)

        median = roller.median()
        deviation = x - median
        mad = deviation.abs().rolling(w, min_periods=min_periods).median()
        std = roller.std()

        df[f"roll_med_{w}"] = median.astype(np.float32)
        df[f"roll_mad_{w}"] = mad.astype(np.float32)
        df[f"roll_std_{w}"] = std.astype(np.float32)
        df[f"dev_med_{w}"] = deviation.astype(np.float32)
        df[f"dev_med_over_mad_{w}"] = (deviation / mad.replace(0, np.nan)).astype(np.float32)

    return df.bfill().ffill()


# ==============================================================================
# 4) Model
# ==============================================================================

def choose_n_estimators(n_rows: int) -> int:
    """Scale ensemble size with dataset size to balance accuracy and cost."""
    if n_rows < 500:
        return 100
    if n_rows < 5000:
        return 200
    return 300


def fit_isolation_forest(X: np.ndarray, contamination: float, seed: int = 42) -> IsolationForest:
    """
    Fit an Isolation Forest on the given feature matrix.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        contamination: Expected fraction of anomalies (typically 0.001-0.2).
        seed: Random seed for reproducibility.

    Returns:
        The fitted IsolationForest model.
    """
    model = IsolationForest(
        n_estimators=choose_n_estimators(len(X)),
        contamination=contamination,
        max_samples="auto",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X)
    return model


def score_anomalies(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Score samples by anomaly degree.

    `IsolationForest.decision_function` returns higher values for more
    normal points; we invert the sign so higher consistently means more
    anomalous.
    """
    normality = model.decision_function(X)
    return -normality


def mark_top_percent(scores: np.ndarray, percent: float) -> np.ndarray:
    """Flag the top `percent`% highest-scoring samples as anomalies."""
    if not (0.1 <= percent <= 50):
        raise ValueError("percent must be between 0.1 and 50.")
    threshold = np.quantile(scores, 1.0 - percent / 100.0)
    return scores >= threshold


# ==============================================================================
# 5) Visualization
# ==============================================================================

def plot_anomalies(df: pd.DataFrame, ts_col: str, val_col: str, out_png: str) -> None:
    """Plot the time series with anomalies overlaid and save to disk."""
    n = len(df)
    line_alpha = 0.9 if n < 20_000 else 0.5
    marker_size = 25 if n < 20_000 else 10

    fig = plt.figure(figsize=(14, 5))
    ax = plt.gca()

    ax.plot(df[ts_col], df[val_col], linewidth=1.0, alpha=line_alpha, label="value")

    anomaly_mask = df["is_anomaly"].astype(bool).values
    if anomaly_mask.any():
        ax.scatter(
            df.loc[anomaly_mask, ts_col],
            df.loc[anomaly_mask, val_col],
            s=marker_size,
            marker="o",
            color="red",
            label="anomaly",
            zorder=3,
        )

    ax.set_title("Time-Series Anomaly Detection (Isolation Forest)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel(val_col)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ==============================================================================
# 6) Pipeline Orchestration
# ==============================================================================

def run_pipeline(config: PipelineConfig) -> pd.DataFrame:
    """
    Execute the full anomaly detection pipeline end to end.

    Args:
        config: A populated `PipelineConfig` instance.

    Returns:
        The feature-enriched dataframe, including `anomaly_score` and
        `is_anomaly` columns.
    """
    out_dir = ensure_outdir(config.out_dir)

    df = safe_read_csv(config.in_csv)
    df = parse_timestamp(df, config.ts_col)
    df = parse_value(df, config.val_col)
    df = basic_clean(df, config.ts_col)

    if len(df) < 200:
        logger.warning(f"Dataset is small (n={len(df)}); results may be unstable.")

    df_feat = add_rolling_features(df.copy(), config.val_col, windows=config.windows)

    feature_cols = [config.val_col] + [
        c for c in df_feat.columns if c.startswith(("roll_", "dev_"))
    ]
    X = df_feat[feature_cols].astype(np.float32).values

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    contamination = min(max(config.percent / 100.0, 0.001), 0.2)
    model = fit_isolation_forest(X_scaled, contamination=contamination, seed=config.seed)
    scores = score_anomalies(model, X_scaled)

    df_feat["anomaly_score"] = scores
    df_feat["is_anomaly"] = mark_top_percent(scores, percent=config.percent)

    out_csv = os.path.join(out_dir, "anomaly_results.csv")
    out_png = os.path.join(out_dir, "anomaly_plot.png")

    result_cols = [config.ts_col, config.val_col, "anomaly_score", "is_anomaly"]
    df_feat[result_cols].to_csv(out_csv, index=False)
    plot_anomalies(df_feat, config.ts_col, config.val_col, out_png)

    n_anomalies = int(df_feat["is_anomaly"].sum())
    logger.info("Run complete.")
    logger.info(f"Input      : {config.in_csv}")
    logger.info(f"Rows       : {len(df_feat)}")
    logger.info(f"Anomalies  : {n_anomalies} ({(n_anomalies / len(df_feat)) * 100:.2f}%)")
    logger.info(f"Report CSV : {out_csv}")
    logger.info(f"Plot PNG   : {out_png}")

    return df_feat


# ==============================================================================
# 7) CLI Entry Point
# ==============================================================================

def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Time-series anomaly detection using Isolation Forest."
    )
    parser.add_argument("--in_csv", required=True, help="Path to the input CSV file.")
    parser.add_argument("--out_dir", default="outputs", help="Output directory.")
    parser.add_argument("--ts_col", default="timestamp", help="Timestamp column name.")
    parser.add_argument("--val_col", default="value", help="Value column name.")
    parser.add_argument(
        "--percent", type=float, default=1.0,
        help="Expected/flagged anomaly percentage (0.1-50).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def main() -> None:
    configure_logging()
    args = build_parser().parse_args()
    config = PipelineConfig(
        in_csv=args.in_csv,
        out_dir=args.out_dir,
        ts_col=args.ts_col,
        val_col=args.val_col,
        percent=args.percent,
        seed=args.seed,
    )
    run_pipeline(config)


if __name__ == "__main__":
    configure_logging()

    if len(sys.argv) == 1:
        # No CLI arguments supplied (e.g. running inside an IDE such as
        # Spyder). Fall back to sensible defaults for a quick smoke test.
        default_config = PipelineConfig(
            in_csv="data.csv",
            out_dir="outputs",
            ts_col="Date",
            val_col="Magnitude",
            percent=1.0,
            seed=42,
        )
        run_pipeline(default_config)
    else:
        main()
