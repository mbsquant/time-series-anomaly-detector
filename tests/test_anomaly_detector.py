"""
Unit tests for the anomaly detection engine.

Run with:
    pip install pytest
    pytest tests/
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from anomaly_detector import (
    PipelineConfig,
    parse_timestamp,
    parse_value,
    basic_clean,
    mark_top_percent,
)


def test_parse_timestamp_drops_invalid_rows():
    df = pd.DataFrame({"timestamp": ["2024-01-01", "not-a-date", "2024-01-02"]})
    out = parse_timestamp(df, "timestamp")
    assert len(out) == 2


def test_parse_value_drops_non_numeric():
    df = pd.DataFrame({"value": ["1.5", "abc", "3.2"]})
    out = parse_value(df, "value")
    assert len(out) == 2


def test_basic_clean_removes_duplicates_keeping_last():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
        "value": [1, 2, 3],
    })
    out = basic_clean(df, "timestamp")
    assert len(out) == 2
    kept = out.loc[out["timestamp"] == pd.Timestamp("2024-01-01"), "value"].iloc[0]
    assert kept == 2


def test_mark_top_percent_flags_expected_fraction():
    scores = np.arange(100, dtype=float)
    flags = mark_top_percent(scores, percent=10.0)
    assert flags.sum() == 10


def test_mark_top_percent_rejects_invalid_percent():
    scores = np.arange(10, dtype=float)
    with pytest.raises(ValueError):
        mark_top_percent(scores, percent=0.0)


def test_pipeline_config_rejects_invalid_percent():
    with pytest.raises(ValueError):
        PipelineConfig(in_csv="dummy.csv", percent=0.0)


def test_pipeline_config_accepts_valid_percent():
    config = PipelineConfig(in_csv="dummy.csv", percent=5.0)
    assert config.percent == 5.0
