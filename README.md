# Time-Series Anomaly Detector

A lightweight yet effective anomaly detection engine for univariate time
series. It combines robust rolling-window statistics with an Isolation
Forest model to automatically flag unusual points in a CSV dataset, and
exports the results as a CSV report and an annotated plot.

## Features

- Automatic validation and cleaning of timestamp/value columns (invalid rows are dropped and reported)
- Robust, outlier-resistant feature engineering (rolling median, MAD, std)
- Isolation Forest-based anomaly scoring
- Single, consistent `percent` parameter for anomaly rate
- CSV + PNG plot output
- CLI and no-argument (IDE) execution support

## Installation

```bash
git clone https://github.com/<your-username>/anomaly-detector.git
cd anomaly-detector
pip install -r requirements.txt
```

## Usage

### With your own data

```bash
python src/anomaly_detector.py --in_csv path/to/data.csv --ts_col timestamp --val_col value --percent 1.0
```

### Quick demo with sample data

```bash
python examples/generate_sample_data.py
python src/anomaly_detector.py --in_csv examples/sample_data.csv --ts_col timestamp --val_col value
```

Outputs are written to `outputs/`:
- `anomaly_results.csv` — timestamp, value, anomaly score, anomaly flag
- `anomaly_plot.png` — time series plot with anomalies highlighted

## Architecture / Flow Diagram

The diagram below shows the full pipeline from raw CSV to final report,
exactly as implemented in `run_pipeline()`.

```mermaid
flowchart TD
    A["Input CSV file<br/>(timestamp + value columns)"] --> B["safe_read_csv<br/>Load file, fail loudly if missing/empty"]
    B --> C["parse_timestamp<br/>Convert to UTC datetime<br/>drop unparsable rows"]
    C --> D["parse_value<br/>Convert to numeric<br/>drop non-numeric rows"]
    D --> E["basic_clean<br/>Sort by time<br/>remove duplicate timestamps"]
    E --> F["add_rolling_features<br/>Compute rolling median, MAD,<br/>std & deviation for windows<br/>of 5 / 15 / 60 samples"]
    F --> G["RobustScaler<br/>Scale all features using<br/>median & IQR (outlier-resistant)"]
    G --> H["IsolationForest.fit<br/>Train the anomaly-detection<br/>model on the scaled features"]
    H --> I["score_anomalies<br/>Compute an anomaly score<br/>for every single point"]
    I --> J["mark_top_percent<br/>Flag the top N% highest<br/>scoring points as anomalies"]
    J --> K["anomaly_results.csv<br/>timestamp, value, score, flag"]
    J --> L["anomaly_plot.png<br/>time series with anomalies<br/>highlighted in red"]

    style A fill:#e8f0fe,stroke:#4285f4
    style K fill:#e6f4ea,stroke:#34a853
    style L fill:#e6f4ea,stroke:#34a853
```

## How It Works — Detailed, Step-by-Step Walkthrough

This section explains **every single step** in plain language, assuming
no prior knowledge of data science or machine learning. Each step below
corresponds directly to a function in `src/anomaly_detector.py`.

### Step 0 — What problem are we solving?

Imagine you have a sensor that records a number every minute (temperature,
stock price, server CPU usage, earthquake magnitude — anything). Most of
the time the number follows a normal, expected pattern. Occasionally,
something unusual happens: a spike, a drop, a glitch. This tool looks at
that stream of numbers and automatically points out **which moments look
abnormal**, without you having to define in advance what "abnormal" means.

### Step 1 — Read the file (`safe_read_csv`)

The tool opens your CSV file. If the file doesn't exist, or it's empty,
it stops immediately with a clear error message instead of crashing
confusingly later on.

### Step 2 — Make sure the timestamps make sense (`parse_timestamp`)

Every row needs a valid date/time. This step:
- Converts whatever is in the timestamp column (text, mixed formats,
  etc.) into a real, standardized date/time value (in UTC).
- Any row where this conversion fails (e.g. the cell says `"n/a"` or is
  garbled) is **removed**, and the tool tells you how many rows were
  dropped and why.

### Step 3 — Make sure the values make sense (`parse_value`)

Same idea as Step 2, but for the numeric column you want to analyze
(e.g. temperature). Anything that isn't a real number is dropped, and
you're told how many rows were removed.

### Step 4 — Sort and de-duplicate (`basic_clean`)

- The data is sorted in chronological order (oldest → newest).
- If two rows accidentally share the exact same timestamp, only the
  **last** one is kept — this avoids double-counting or ambiguity later.

### Step 5 — Describe "what is normal right now" (`add_rolling_features`)

This is the heart of the feature engineering. A single raw number (e.g.
"the temperature is 42") tells you nothing about whether 42 is unusual —
you need context: *compared to what?*

So for every point, the tool looks at a **rolling window** of its
recent neighbors — first the last 5 samples, then the last 15, then the
last 60 — and computes, for each window size:

- **Rolling median** — the "typical" value over that recent window.
  The median is used instead of the average because it isn't thrown off
  by a single extreme spike.
- **Rolling MAD (Median Absolute Deviation)** — roughly "how spread out"
  the recent values normally are, again computed in a way that resists
  being distorted by outliers.
- **Rolling standard deviation** — the classic measure of spread, kept
  alongside MAD for extra signal.
- **Deviation from the median** — simply: *current value − typical
  recent value*. A big number here means "this point stands out from
  its recent neighbors."
- **Robust z-score-like ratio** — the deviation divided by the MAD. This
  turns "how far from normal" into a comparable, unit-free number (e.g.
  "3 times more spread-out than usual"), similar in spirit to a
  statistical z-score but resistant to outliers.

Doing this at three different window sizes (5 / 15 / 60 samples) lets
the model see abnormality at multiple time scales — a short, sudden
spike looks different from a slow drift over an hour.

### Step 6 — Put every feature on the same scale (`RobustScaler`)

The features computed above are all on different scales (a rolling std
of 0.5 and a deviation of 50 aren't directly comparable). Before feeding
them to the model, `RobustScaler` rescales every feature using its
median and interquartile range. This is the "outlier-resistant" cousin
of standard normalization — it won't let a handful of extreme values
distort the scaling of the whole feature.

### Step 7 — Train the anomaly detector (`fit_isolation_forest`)

The scaled features are fed into an **Isolation Forest**, an algorithm
built specifically for anomaly detection. Its intuition is simple:

> Take a "forest" of decision trees that each split the data randomly.
> A *normal* point sits in a dense region, so it takes many random
> splits to separate it from its neighbors. An *anomalous* point sits
> off on its own, so it can be isolated with very few splits.

The model doesn't need labeled examples of "this was an anomaly" — it
learns purely from the shape of the data itself (this is what
"unsupervised" means).

### Step 8 — Score every point (`score_anomalies`)

Once trained, the model assigns every single point a score reflecting
how easy it was to isolate. The tool flips the sign of this score so
that, throughout the codebase, **a higher score always means "more
anomalous."**

### Step 9 — Decide the cutoff (`mark_top_percent`)

The tool sorts all the scores and draws a line at the top `percent`%
(1% by default). Anything above that line gets `is_anomaly = True`.
Using a percentage rather than a fixed score threshold makes the
behavior predictable and easy to reason about: "flag roughly the top
1% weirdest points," regardless of the absolute scale of your data.

### Step 10 — Save the results

- **`anomaly_results.csv`** — one row per original data point, with
  columns: `timestamp`, `value`, `anomaly_score`, `is_anomaly`. You can
  open this in Excel, load it into pandas, or plug it into another tool.
- **`anomaly_plot.png`** — the original time series plotted as a line,
  with every flagged anomaly drawn as a red dot directly on top of the
  point it corresponds to, so you can visually confirm the results at a
  glance.

### Putting it all together

```
CSV file
   │
   ▼
Clean & validate (timestamps, values, duplicates)
   │
   ▼
Compute rolling context features (median, MAD, std, deviation) × 3 window sizes
   │
   ▼
Scale features robustly
   │
   ▼
Train Isolation Forest  →  Score every point  →  Flag top N% as anomalies
   │
   ▼
Save CSV report + annotated plot
```

## Demo Output

The repository ships with a pre-generated demo run so you can see the
pipeline working without running anything yourself:

- `examples/sample_data.csv` — 2000-row synthetic time series with 20
  injected anomaly spikes
- `sample_output/anomaly_results.csv` — the resulting scores/flags
- `sample_output/anomaly_plot.png` — the resulting plot (shown below)

![Anomaly detection demo output](sample_output/anomaly_plot.png)

Out of 2000 points, the engine correctly flagged **20 anomalies (1.00%)**,
matching the 20 spikes injected by `generate_sample_data.py`. To reproduce
this run yourself:

```bash
python examples/generate_sample_data.py
python src/anomaly_detector.py --in_csv examples/sample_data.csv --ts_col timestamp --val_col value --percent 1.0 --out_dir sample_output
```

## CLI Parameters

| Parameter    | Default      | Description                                          |
|--------------|--------------|-------------------------------------------------------|
| `--in_csv`   | (required)   | Path to the input CSV file                            |
| `--out_dir`  | `outputs`    | Output directory                                       |
| `--ts_col`   | `timestamp`  | Timestamp column name                                  |
| `--val_col`  | `value`      | Value column name                                      |
| `--percent`  | `1.0`        | Expected/flagged anomaly percentage (0.1–50)           |
| `--seed`     | `42`         | Random seed (for reproducibility)                      |

## Running Tests

```bash
pip install pytest
pytest tests/
```

## License

MIT — see [LICENSE](LICENSE) for details.
