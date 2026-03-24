# YouTube Trending ETL Pipeline (PySpark + Redis)

A local ETL project that extracts YouTube Trending data from Kaggle, transforms it with PySpark, writes analytics tables to Parquet, and publishes hot query data to Redis.

## Scope

This project demonstrates a practical two-layer data pattern:

1. ETL and analytics in PySpark (batch processing)
2. Durable analytics storage in Parquet (`data/processed/`)
3. Fast-serving hot layer in Redis (pre-aggregated/query-friendly keys)

## Pipeline Overview

### 1. Extract
- Source: Kaggle dataset `asaniczka/trending-youtube-videos-113-countries`
- Download via `kagglehub`
- Raw backup saved to `data/raw/youtube_trending_YYYYMMDD.csv`

### 2. Transform
- Standardize column names
- Drop configured columns
- Fill nulls from config map
- Cast datatypes from config map
- Deduplicate and basic quality checks

### 3. Load (Staging)
- Write cleaned dataset to Parquet under `data/staging/youtube_trending`

### 4. Process (Analytics Tables)
From staged Parquet, build:
- `f_youtube_trending`
- `agg_tag_country_engagement`
- `agg_country_day_summary`

All written to `data/processed/`.

### 5. Load (Redis Hot Store)
Analytics outputs are also pushed to Redis using table-specific key models:

- `agg_tag_country_engagement`
  - Key: `trending:tag:{country}`
  - Type: Sorted Set
  - Score: `avg_engagement_score`
  - Use case: top tags by country (`ZREVRANGE`)

- `agg_country_day_summary`
  - Key: `summary:{country}:{date}`
  - Type: Hash
  - Use case: point lookups for country/day dashboards (`HGETALL`)

- `f_youtube_trending`
  - Key: `video:{country}:{video_id}`
  - Type: Hash
  - Note: top-50 ranked videos per country are written to keep Redis memory bounded

A default TTL is applied to Redis keys (configurable).

## Tech Stack

- Python
- PySpark
- Redis (redis-py)
- kagglehub
- pytest
- fakeredis (Redis tests without live server)

## Prerequisites

- Python 3.10+
- Java 17
- Redis server
- Kaggle credentials

## Setup

```bash
# from project root
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Set Java:

```bash
export JAVA_HOME=/home/linuxbrew/.linuxbrew/opt/openjdk@17
export PATH="$JAVA_HOME/bin:$PATH"
```

Set Kaggle auth (choose one):

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_key"
```

or place `~/.kaggle/kaggle.json` (chmod `600`).

Optional Redis env overrides:

```bash
export REDIS_HOST=localhost
export REDIS_PORT=6379
export REDIS_DB=0
export REDIS_TTL=86400
```

## Run

### Start Redis

```bash
docker run -d --name yt-redis -p 6379:6379 redis:latest
```

### Run pipeline

```bash
source venv/bin/activate
./run_pipeline.sh
```

`run_pipeline.sh` performs a Redis health check (`redis-cli PING`) before launching the ETL.

You can also run directly:

```bash
source venv/bin/activate
python -m src.main
```

## Read-Back Demo (Redis)

`src/analyze.py` now includes `RedisReader` for showcase queries:

- `top_tags(country, top_n=10)`
- `country_day_summary(country, date)`
- `top_videos(country, top_n=10)`

Example:

```python
from src.analyze import RedisReader

reader = RedisReader(host="localhost", port=6379, db=0)
print(reader.top_tags("US", top_n=5))
print(reader.country_day_summary("US", "2026-03-01"))
```

## Tests

Run all tests:

```bash
source venv/bin/activate
pytest tests -v
```

Run Redis-specific tests:

```bash
source venv/bin/activate
pytest tests/test_load_redis.py -v
```

The Redis test suite uses `fakeredis`, so it does not require a live Redis server.

## Project Structure

```text
etl_practice_pyspark_redis/
├── config/
│   └── config.py
├── data/
│   ├── raw/
│   ├── staging/
│   └── processed/
├── notebooks/
│   └── file_explorer.ipynb
├── src/
│   ├── analyze.py
│   ├── extract.py
│   ├── load.py
│   ├── main.py
│   ├── process.py
│   ├── redis_client.py
│   ├── spark_session.py
│   └── transform.py
├── tests/
│   ├── conftest.py
│   ├── test_extract.py
│   ├── test_load.py
│   ├── test_load_redis.py
│   ├── test_transform.py
│   └── test_transform_spark.py
├── requirements.txt
├── run_pipeline.sh
└── README.md
```

## Key Config

`config/config.py` contains:

- `DATA_CONFIGS` for dataset metadata and transformation maps
- `REDIS_CONFIG` for host/port/db/ttl

## Notes

- Spark session tuning is configured in `src/main.py` and `src/spark_session.py`.
- Redis is used as a serving/cache layer, not as the system of record.
- Parquet outputs under `data/processed/` remain the durable analytics source.

## License

MIT
