"""Load module: Save data to various storage backends using PySpark"""

import logging
from typing import Optional
from pathlib import Path
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.redis_client import get_client, ping

logger = logging.getLogger(__name__)


def save_to_redis(
    df: DataFrame,
    table_name: str,
    host: str = "localhost",
    port: int = 6379,
    db: int = 0,
    ttl: int = 86400,
    batch_size: int = 500,
) -> int:
    """
    Write a PySpark DataFrame to Redis using data structures suited to each
    analytics table produced by this pipeline.

    Table  →  Redis strategy
    ─────────────────────────────────────────────────────────────────────────
    ``agg_tag_country_engagement``
        Sorted Set per country:  ``trending:tag:{country}``
        Score = avg_engagement_score → enables ZREVRANGE for "top-N tags".

    ``agg_country_day_summary``
        Hash per (country, date):  ``summary:{country}:{date}``
        Fields = all numeric aggregates → O(1) point lookups for dashboards.

    ``f_youtube_trending``
        Hash per (video_id, country):  ``video:{country}:{video_id}``
        Only the top-50 ranked videos per country are written to keep Redis
        memory bounded while still showcasing the fact-table load pattern.
    ─────────────────────────────────────────────────────────────────────────

    Args:
        df:         Spark DataFrame to write.
        table_name: One of the three table names listed above.
        host:       Redis server hostname.
        port:       Redis server port.
        db:         Redis logical database index.
        ttl:        Time-to-live in seconds applied to every key (default 24 h).
        batch_size: Number of rows per Redis pipeline flush (controls memory).

    Returns:
        Total number of keys written.

    Raises:
        redis.exceptions.ConnectionError: If the Redis server is unreachable.
        ValueError: If ``table_name`` is not recognised or the DataFrame is empty.
    """
    client = get_client(host=host, port=port, db=db)
    if not ping(client):
        raise ConnectionError(f"Cannot reach Redis at {host}:{port}")

    if df.isEmpty():
        raise ValueError(f"Cannot save empty DataFrame for table '{table_name}'")

    logger.info("Writing '%s' to Redis (%s:%s db=%s) …", table_name, host, port, db)

    writers = {
        "agg_tag_country_engagement": _write_tag_country_engagement,
        "agg_country_day_summary":    _write_country_day_summary,
        "f_youtube_trending":         _write_fact_youtube_trending,
    }

    if table_name not in writers:
        raise ValueError(
            f"Unknown table '{table_name}'. Expected one of: {list(writers)}"
        )

    total = writers[table_name](df, client, ttl, batch_size)
    logger.info("Wrote %d keys to Redis for table '%s'", total, table_name)
    return total


# ---------------------------------------------------------------------------
# Private helpers — one per table
# ---------------------------------------------------------------------------

def _write_tag_country_engagement(
    df: DataFrame, client, ttl: int, batch_size: int
) -> int:
    """
    Sorted Set: ``trending:tag:{country}``  score = avg_engagement_score
    """
    cols = {"country", "tag", "avg_engagement_score"}
    missing = cols - set(df.columns)
    if missing:
        raise ValueError(f"agg_tag_country_engagement is missing columns: {missing}")

    total = 0
    pipe = client.pipeline(transaction=False)
    pipe_count = 0

    for row in df.select("country", "tag", "avg_engagement_score").toLocalIterator():
        country = row["country"] or "UNKNOWN"
        tag     = row["tag"]     or ""
        score   = float(row["avg_engagement_score"] or 0.0)
        key     = f"trending:tag:{country}"

        pipe.zadd(key, {tag: score})
        pipe.expire(key, ttl)
        pipe_count += 1
        total += 1

        if pipe_count >= batch_size:
            pipe.execute()
            pipe = client.pipeline(transaction=False)
            pipe_count = 0

    if pipe_count:
        pipe.execute()

    return total


def _write_country_day_summary(
    df: DataFrame, client, ttl: int, batch_size: int
) -> int:
    """
    Hash: ``summary:{country}:{date}`` — all numeric aggregate fields.
    """
    required = {"country", "snapshot_date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"agg_country_day_summary is missing columns: {missing}")

    # Collect numeric columns to store as hash fields (exclude the key columns)
    key_cols  = {"country", "snapshot_date"}
    value_cols = [c for c in df.columns if c not in key_cols]

    total = 0
    pipe = client.pipeline(transaction=False)
    pipe_count = 0

    for row in df.toLocalIterator():
        country = row["country"] or "UNKNOWN"
        date    = str(row["snapshot_date"])
        key     = f"summary:{country}:{date}"

        mapping = {
            col: str(row[col]) if row[col] is not None else "0"
            for col in value_cols
        }

        pipe.hset(key, mapping=mapping)
        pipe.expire(key, ttl)
        pipe_count += 1
        total += 1

        if pipe_count >= batch_size:
            pipe.execute()
            pipe = client.pipeline(transaction=False)
            pipe_count = 0

    if pipe_count:
        pipe.execute()

    return total


def _write_fact_youtube_trending(
    df: DataFrame, client, ttl: int, batch_size: int
) -> int:
    """
    Hash: ``video:{country}:{video_id}`` for top-50 ranked videos per country.
    Only top-ranked rows are written to keep Redis memory bounded.
    """
    required = {"country", "video_id", "daily_rank"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"f_youtube_trending is missing columns: {missing}")

    # Keep only the top-50 ranked videos per country to bound memory usage
    from pyspark.sql.window import Window
    window = Window.partitionBy("country").orderBy(F.col("daily_rank").asc())
    top_df = (
        df.withColumn("_rn", F.row_number().over(window))
          .filter(F.col("_rn") <= 50)
          .drop("_rn")
    )

    key_cols   = {"country", "video_id"}
    value_cols = [c for c in top_df.columns if c not in key_cols]

    total = 0
    pipe = client.pipeline(transaction=False)
    pipe_count = 0

    for row in top_df.toLocalIterator():
        country  = row["country"]  or "UNKNOWN"
        video_id = row["video_id"] or "UNKNOWN"
        key      = f"video:{country}:{video_id}"

        mapping = {
            col: str(row[col]) if row[col] is not None else ""
            for col in value_cols
        }

        pipe.hset(key, mapping=mapping)
        pipe.expire(key, ttl)
        pipe_count += 1
        total += 1

        if pipe_count >= batch_size:
            pipe.execute()
            pipe = client.pipeline(transaction=False)
            pipe_count = 0

    if pipe_count:
        pipe.execute()

    return total


def save_to_parquet(
    df: DataFrame,
    path: str,
    mode: str = 'overwrite',
    partition_by: Optional[list] = None,
    compression: str = 'snappy'
) -> None:
    """
    Save DataFrame to Parquet format.
    
    Args:
        df: Spark DataFrame to save
        path: File path for Parquet files
        mode: Save mode ('overwrite', 'append', 'error', 'ignore')
        partition_by: Optional list of columns to partition by
        compression: Compression codec ('none', 'snappy', 'gzip', 'lzo', 'brotli', 'lz4', 'zstd')
        
    Raises:
        ValueError: If DataFrame is empty
        Exception: If write operation fails
    """
    row_count = df.count()  # materialise once — reused for guard + log
    if row_count == 0:
        raise ValueError("Cannot save empty DataFrame")

    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        writer = df.write.format("parquet").mode(mode).option("compression", compression)

        if partition_by:
            writer = writer.partitionBy(*partition_by)

        writer.save(path)

        logger.info(f"Saved {row_count} rows to Parquet at {path}")

    except Exception as e:
        logger.error(f"Failed to save DataFrame to Parquet at {path}: {e}")
        raise


