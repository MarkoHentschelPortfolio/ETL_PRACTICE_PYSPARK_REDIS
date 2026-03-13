# YouTube Trending ETL Pipeline — PySpark

A PySpark ETL pipeline that extracts, transforms, and analyzes YouTube Trending video data from Kaggle.

## What It Does

1. **Extract** — Downloads the [YouTube Trending Videos (113 countries)](https://www.kaggle.com/datasets/asaniczka/trending-youtube-videos-113-countries) dataset from Kaggle using `kagglehub`, saves a raw CSV backup locally (~6GB, ~4.87M rows).

2. **Transform** — Loads the CSV into PySpark, cleans the data (deduplication, NULL/empty string handling, type casting for numeric columns), and caches the DataFrame for efficient downstream processing.

3. **Load (Staging)** — Writes the cleaned data to Parquet format with Snappy compression under `data/staging/`.

4. **Process (Analytics)** — Reads the staged Parquet and builds 3 analytics-ready tables under `data/processed/`:

| Output Table | Rows | Description |
|---|---|---|
| `f_youtube_trending` | 4,874,823 | Enriched fact table with engagement scores, velocity scores, and 5 ratio columns |
| `agg_tag_country_engagement` | 595,922 | Tag × country aggregation (explodes pipe-separated tags) |
| `agg_country_day_summary` | 97,965 | Country × date summary with video counts and engagement totals |

**Computed columns in the fact table:**
- `engagement_score` — weighted log1p sum of views, likes, and comments
- `velocity_score` — 0.7 × daily rank movement + 0.3 × weekly movement
- `like_view_ratio`, `comment_view_ratio`, `like_comment_ratio`, `daily_rank_pct`, `engagement_per_rank`

## Supporting Tooling

- **`src/analyze.py`** — A `DataExplorer` class for interactive EDA in Jupyter notebooks (schema overview, null reports, correlations, etc.), all PySpark-native (no pandas)
- **`config/config.py`** — Config-driven dataset definitions (dataset ID, column types, fill maps)
- **`tests/`** — pytest suite covering extract, transform, and load modules

The whole pipeline runs via `python -m src.main` in a single local Spark session (8GB driver/executor, 20 shuffle partitions).

## Quick Start

### Prerequisites

- **Python 3.8+** (tested with Python 3.14)
- **Java 17** (OpenJDK recommended)
- **Kaggle Account** with API credentials

### One-Time Setup

```bash
# 1. Set Java environment
export JAVA_HOME=/home/linuxbrew/.linuxbrew/opt/openjdk@17  # Adjust for your system

# 2. Set up Python environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up Kaggle authentication (choose one):

# Option A: Environment variables (recommended)
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"

# Option B: Config file — download from https://www.kaggle.com/settings/account
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### Run the Pipeline

```bash
export JAVA_HOME=/home/linuxbrew/.linuxbrew/opt/openjdk@17
source venv/bin/activate
python -m src.main
```

Expected output:

```
=== PROCESSING YOUTUBE_TRENDING ===
✓ Dataset downloaded to: ~/.cache/kagglehub/datasets/...
Using first CSV found: trending_yt_videos_113_countries.csv
✓ Copied raw data to data/raw/youtube_trending_20260313.csv
✓ youtube_trending: 4874823 rows, 965230 nulls
✓ Staged to data/staging/youtube_trending

=== PROCESSING ANALYTICS ===
✓ f_youtube_trending: 4874823 rows
✓ agg_tag_country_engagement: 595922 rows
✓ agg_country_day_summary: 97965 rows

=== CLEANING UP ===
✓ Spark session stopped
```

### Run Tests

```bash
source venv/bin/activate
pytest tests/ -v
```

## Project Structure

```
etl_practice_pyspark/
├── src/
│   ├── __init__.py
│   ├── main.py            # Pipeline orchestrator (extract → transform → load → process)
│   ├── spark_session.py   # SparkSession management with optimized configs
│   ├── extract.py         # KaggleExtractor — dataset download via kagglehub
│   ├── transform.py       # DataTransformer — PySpark cleaning, type casting, caching
│   ├── load.py            # Save to Parquet, Delta, JDBC
│   ├── process.py         # YouTubeTrendingProcessor — builds fact + aggregate tables
│   └── analyze.py         # DataExplorer — PySpark-native EDA for Jupyter notebooks
├── config/
│   └── config.py          # Dataset definitions (schema, fill maps, type maps)
├── notebooks/
│   └── file_explorer.ipynb  # Interactive EDA notebook using DataExplorer
├── tests/
│   ├── conftest.py          # Shared Spark session fixture
│   ├── test_extract.py
│   ├── test_transform.py
│   ├── test_transform_spark.py
│   ├── test_load.py
│   └── test_load_spark.py
├── data/
│   ├── raw/               # Raw CSV backups (youtube_trending_YYYYMMDD.csv)
│   ├── staging/           # Clean Parquet files (youtube_trending/)
│   ├── processed/         # Analytics tables (f_youtube_trending, agg_*)
│   └── .spark-temp/       # Spark shuffle directory (avoids tmpfs quota)
├── requirements.txt
├── run_pipeline.sh        # One-line pipeline launcher with JAVA_HOME
├── .env.example           # Kaggle credential template
└── README.md
```

## Data Exploration (EDA)

`src/analyze.py` provides a `DataExplorer` class — a PySpark-native EDA toolkit for Jupyter notebooks. No pandas required.

| Method | Purpose |
|---|---|
| `load(filepath, n_rows)` | Load CSV with optional row limit for fast EDA |
| `overview(df)` | Schema, types, null %, sample values per column |
| `null_report(df, threshold_pct)` | Null counts/%, sorted descending |
| `numeric_stats(df)` | count, mean, stddev, min/p25/median/p75/p95/max |
| `categorical_stats(df, top_n)` | Top-N value frequencies for string/boolean columns |
| `datetime_stats(df)` | Min, max, distinct count, span in days |
| `correlations(df)` | Pearson correlation matrix |
| `cardinality_report(df)` | Unique counts + role detection (id/categorical/constant) |
| `sample(df, n, random)` | Head or random rows |
| `explore(df)` | Full EDA pass in one call |

### Jupyter Notebook Workflow

1. **Install Jupyter** in VS Code (`Ctrl+Shift+X` → search Jupyter).
2. **Open** `notebooks/file_explorer.ipynb`.
3. **Select kernel**: `venv/bin/python`.
4. **Run cells in order:**

```python
# Cell 1 — Setup
import sys, os
from pathlib import Path
project_root = Path.cwd().parent
os.chdir(project_root)
sys.path.insert(0, str(project_root))
```

```python
# Cell 2 — Spark session
from src.spark_session import get_spark_session
spark = get_spark_session(app_name="EDA", master="local[*]",
    config_overrides={"spark.driver.memory": "4g"}, log_level="WARN")
```

```python
# Cell 3 — Load & explore
from src.analyze import DataExplorer
explorer = DataExplorer(spark)
df = explorer.load("data/raw/youtube_trending_20260313.csv", n_rows=100_000)
explorer.explore(df)
```

```python
# Last cell — always stop Spark
from src.spark_session import stop_spark_session
stop_spark_session(spark)
```

> **Tip:** Use `n_rows=100_000` during exploration. Remove the limit for full-dataset analysis.

## KaggleExtractor API

```python
from src.extract import KaggleExtractor

extractor = KaggleExtractor()

# Download dataset directory
dataset_dir = extractor.download_dataset("asaniczka/trending-youtube-videos-113-countries")

# Or load directly as pandas DataFrame
df = extractor.load_dataset("asaniczka/trending-youtube-videos-113-countries", file_path="")
```

**Caching:** kagglehub caches downloads in `~/.cache/kagglehub/`. Use `force_download=True` to re-download.

## DataTransformer API

```python
from src.transform import DataTransformer

transformer = DataTransformer(spark=spark, config=config)
df = transformer.load_from_csv("data/raw/youtube_trending_20260313.csv")
df = transformer.transform(df)  # Full pipeline: standardize → drop → fill nulls → cast types → deduplicate → add metadata

report = transformer.get_quality_report(df)
print(f"{report['total_rows']} rows, {report['missing_values']} nulls")
```

**Key features:**
- **NULL safety**: Empty strings → NULL before casting numeric types (prevents `CAST_INVALID_INPUT`)
- **Caching**: `load_from_csv()` caches the DataFrame after first read — all subsequent actions serve from memory
- **Deduplication**: Hash-based duplicate detection with configurable column exclusions
- **Type casting**: Supports `string`, `int`, `bigint`, `double`, `boolean`, `date`, `timestamp`

## Spark Configuration

The pipeline uses these Spark settings (`src/main.py`):

| Setting | Value | Why |
|---|---|---|
| `spark.driver.memory` | 8g | Required for 4.87M row dataset |
| `spark.executor.memory` | 8g | Prevents OOM on shuffle-heavy operations |
| `spark.sql.shuffle.partitions` | 20 | Balanced parallelism for this dataset size |
| `spark.local.dir` | `data/.spark-temp` | Avoids tmpfs quota on `/tmp/` (Bazzite/Fedora) |
| `spark.sql.debug.maxToStringFields` | 200 | Suppresses plan truncation warning for 18+ columns |

**Guidelines for other dataset sizes:**
- **< 1M rows**: 4GB memory, 10 partitions
- **1M–10M rows**: 8GB memory, 20 partitions
- **> 10M rows**: 12–16GB memory, 30–50 partitions

## Troubleshooting

### Kaggle Authentication Error (401)

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
```

### CAST_INVALID_INPUT (Empty Strings)

Already handled — `transform.py` replaces empty strings with NULL before casting numeric types.

### Disk Quota Exceeded on `/tmp/`

On Bazzite/Fedora (tmpfs), Spark shuffle data exceeds the ~12.5GB quota. Already fixed via `spark.local.dir = data/.spark-temp`.

### Java Not Found

```bash
export JAVA_HOME=/home/linuxbrew/.linuxbrew/opt/openjdk@17
# Or: brew install openjdk@17
```

### Slow Transformations

Increase memory/partitions — see [Spark Configuration](#spark-configuration).

## Resources

- [Kaggle Datasets](https://www.kaggle.com/datasets)
- [kagglehub](https://github.com/Kaggle/kagglehub)
- [PySpark Documentation](https://spark.apache.org/docs/latest/api/python/)

## License

MIT License
