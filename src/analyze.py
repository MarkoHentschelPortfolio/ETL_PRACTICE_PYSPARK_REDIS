"""
analyze.py - Data exploration framework.

Purpose:
    Provide a suite of composable EDA functions for understanding a dataset's
    structure, quality, and distributions before writing transformation logic.
    Designed to be used interactively in a Jupyter notebook.

Typical notebook usage:
    from src.analyze import DataExplorer
    from src.spark_session import get_spark_session

    spark = get_spark_session(app_name="EDA")
    explorer = DataExplorer(spark)

    df = explorer.load("data/raw/youtube_trending_20260312.csv")
    explorer.overview(df)
    explorer.null_report(df)
    explorer.numeric_stats(df)
    explorer.categorical_stats(df, top_n=10)
    explorer.datetime_stats(df)
    explorer.correlations(df)
    explorer.sample(df)
"""

import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import count_distinct
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.sql.types import (
    ByteType, ShortType, IntegerType, LongType,
    FloatType, DoubleType, DecimalType,
    TimestampType, DateType,
    StringType, BooleanType,
)

from src.spark_session import get_spark_session


# ---------------------------------------------------------------------------
# Type helpers
# ---------------------------------------------------------------------------

def _is_numeric(dtype) -> bool:
    return isinstance(dtype, (ByteType, ShortType, IntegerType, LongType,
                               FloatType, DoubleType, DecimalType))

def _is_datetime(dtype) -> bool:
    return isinstance(dtype, (TimestampType, DateType))

def _is_string(dtype) -> bool:
    return isinstance(dtype, StringType)

def _type_label(dtype) -> str:
    if _is_numeric(dtype):
        return "numeric"
    if _is_datetime(dtype):
        return "datetime"
    if isinstance(dtype, BooleanType):
        return "boolean"
    return "string"


# ---------------------------------------------------------------------------
# DataExplorer
# ---------------------------------------------------------------------------

class DataExplorer:
    """
    Composable EDA toolkit built on PySpark.

    All methods accept a Spark DataFrame and return a pandas DataFrame
    (or print a formatted report) so results display natively in notebooks.

    Args:
        spark: An active SparkSession. If omitted, one is created automatically.
    """

    def __init__(self, spark: Optional[SparkSession] = None):
        self.spark = spark or get_spark_session(app_name="DataExplorer")

    # ------------------------------------------------------------------ load

    def load(
        self,
        filepath: str,
        n_rows: Optional[int] = None,
        infer_schema: bool = True,
    ) -> DataFrame:
        """
        Load a CSV file into a Spark DataFrame.

        Args:
            filepath:     Path to the CSV file.
            n_rows:       Optional row limit (useful for quick exploration of
                          large files — set to e.g. 100_000 for fast EDA).
            infer_schema: Let Spark infer column types (default True).

        Returns:
            Spark DataFrame (cached).
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        df = (
            self.spark.read
            .option("header", "true")
            .option("inferSchema", str(infer_schema).lower())
            .option("multiLine", "true")
            .option("escape", '"')
            .csv(str(path))
        )

        if n_rows:
            df = df.limit(n_rows)

        df.cache()
        row_count = df.count()
        print(f"Loaded  : {path.name}")
        print(f"Shape   : {row_count:,} rows × {len(df.columns)} columns")
        return df

    # --------------------------------------------------------------- overview

    def overview(self, df: DataFrame) -> DataFrame:
        """
        High-level schema summary: column names, Spark types, type category,
        non-null count, null %, and a few sample values.

        Returns a Spark DataFrame — call .show(truncate=False) or display() in a notebook.
        """
        n = df.count()
        schema = {f.name: f.dataType for f in df.schema.fields}

        # null counts in one Spark job
        null_aggs = [F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]
        null_row  = df.select(null_aggs).collect()[0].asDict()

        # sample values: collect a tiny head once
        head = df.limit(5).collect()

        rows = []
        for col in df.columns:
            dtype      = schema[col]
            null_count = int(null_row[col])
            samples    = [str(r[col]) for r in head if r[col] is not None][:3]
            rows.append({
                "column":      col,
                "spark_type":  str(dtype),
                "category":    _type_label(dtype),
                "non_null":    n - null_count,
                "null_count":  null_count,
                "null_%":      round(null_count / n * 100, 1) if n else 0.0,
                "samples":     " | ".join(samples),
            })

        return self.spark.createDataFrame(rows)

    # ------------------------------------------------------------ null_report

    def null_report(self, df: DataFrame, threshold_pct: float = 0.0) -> DataFrame:
        """
        Null-value analysis sorted by null % descending.

        Args:
            df:             Source DataFrame.
            threshold_pct:  Only include columns with null % > this value
                            (e.g. 5.0 to show only columns with >5% nulls).

        Returns:
            Spark DataFrame with null counts and percentages.
        """
        n = df.count()
        null_aggs = [F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]
        null_row  = df.select(null_aggs).collect()[0].asDict()

        rows = []
        for col in df.columns:
            null_count = int(null_row[col])
            null_pct   = null_count / n * 100 if n else 0.0
            if null_pct > threshold_pct:
                rows.append({
                    "column":     col,
                    "null_count": null_count,
                    "null_%":     round(null_pct, 2),
                    "fill_%":     round(100 - null_pct, 2),
                })

        print(f"Columns with nulls > {threshold_pct}%:  {len(rows)} / {len(df.columns)}")
        if not rows:
            return self.spark.createDataFrame([], "column STRING")
        return self.spark.createDataFrame(rows).orderBy(F.col("null_%").desc())

    # --------------------------------------------------------- numeric_stats

    def numeric_stats(self, df: DataFrame) -> DataFrame:
        """
        Descriptive statistics for all numeric columns:
        count, mean, stddev, min, p25, median, p75, p95, max.

        Returns a Spark DataFrame — call .show(truncate=False) or display() in a notebook.
        """
        numeric_cols = [f.name for f in df.schema.fields if _is_numeric(f.dataType)]
        if not numeric_cols:
            print("No numeric columns found.")
            return self.spark.createDataFrame([], "column STRING")

        # describe gives: count, mean, stddev, min, max (all as strings)
        desc_rows = df.select(numeric_cols).describe().collect()
        desc = {row["summary"]: row.asDict() for row in desc_rows}

        # percentile approximation in one job
        pcts = [0.25, 0.50, 0.75, 0.95]
        pct_aggs = [
            F.percentile_approx(c, pcts).alias(c) for c in numeric_cols
        ]
        pct_row = df.select(pct_aggs).collect()[0].asDict()

        rows = []
        for col in numeric_cols:
            p = pct_row[col] or [None] * 4
            rows.append({
                "column": col,
                "count":  int(desc["count"][col]) if desc["count"].get(col) else None,
                "mean":   round(float(desc["mean"][col]), 4) if desc["mean"].get(col) else None,
                "stddev": round(float(desc["stddev"][col]), 4) if desc["stddev"].get(col) else None,
                "min":    float(desc["min"][col]) if desc["min"].get(col) else None,
                "p25":    float(p[0]) if p[0] is not None else None,
                "median": float(p[1]) if p[1] is not None else None,
                "p75":    float(p[2]) if p[2] is not None else None,
                "p95":    float(p[3]) if p[3] is not None else None,
                "max":    float(desc["max"][col]) if desc["max"].get(col) else None,
            })

        return self.spark.createDataFrame(rows)

    # ------------------------------------------------------ categorical_stats

    def categorical_stats(
        self,
        df: DataFrame,
        top_n: int = 10,
        columns: Optional[list] = None,
    ) -> dict[str, DataFrame]:
        """
        Top-N value frequency table for string/boolean columns.

        Args:
            df:      Source DataFrame.
            top_n:   Number of top values to return per column (default 10).
            columns: Explicit list of columns to analyse. Defaults to all
                     string + boolean columns.

        Returns:
            Dict of {column_name: Spark DataFrame} with value / count / pct.
            In a notebook, iterate and call .show() or display() on each one.

        Example:
            stats = explorer.categorical_stats(df, top_n=5)
            for col, freq_df in stats.items():
                print(f"\\n--- {col} ---")
                freq_df.show(truncate=False)
        """
        if columns is None:
            columns = [
                f.name for f in df.schema.fields
                if _is_string(f.dataType) or isinstance(f.dataType, BooleanType)
            ]

        n = df.count()
        result = {}
        for col in columns:
            result[col] = (
                df.groupBy(col)
                  .count()
                  .orderBy(F.col("count").desc())
                  .limit(top_n)
                  .withColumnRenamed(col, "value")
                  .withColumn("%", F.round(F.col("count") / n * 100, 2))
            )

        return result

    # -------------------------------------------------------- datetime_stats

    def datetime_stats(self, df: DataFrame) -> DataFrame:
        """
        Min / max / distinct-date count for all timestamp and date columns.

        Returns a Spark DataFrame — one row per datetime column.
        """
        dt_cols = [f.name for f in df.schema.fields if _is_datetime(f.dataType)]
        if not dt_cols:
            print("No datetime columns found.")
            return self.spark.createDataFrame([], "column STRING")

        aggs = []
        for c in dt_cols:
            aggs += [
                F.min(c).alias(f"{c}__min"),
                F.max(c).alias(f"{c}__max"),
                count_distinct(F.col(c)).alias(f"{c}__distinct"),
            ]

        row = df.select(aggs).collect()[0].asDict()

        rows = []
        for c in dt_cols:
            rows.append({
                "column":    c,
                "min":       row[f"{c}__min"],
                "max":       row[f"{c}__max"],
                "distinct":  row[f"{c}__distinct"],
                "span_days": (
                    (row[f"{c}__max"] - row[f"{c}__min"]).days
                    if row[f"{c}__min"] and row[f"{c}__max"] else None
                ),
            })

        return self.spark.createDataFrame(rows)

    # ---------------------------------------------------------- correlations

    def correlations(self, df: DataFrame) -> DataFrame:
        """
        Pearson correlation matrix for all numeric columns.

        Uses PySpark ML's native Correlation.corr() — computed in one Spark job
        via VectorAssembler. Returns a Spark DataFrame with a 'column' column
        plus one column per numeric feature.

        call .show(truncate=False) or .toPandas() for display in a notebook.
        """
        numeric_cols = [f.name for f in df.schema.fields if _is_numeric(f.dataType)]
        if len(numeric_cols) < 2:
            print("Need at least 2 numeric columns for correlation.")
            return self.spark.createDataFrame([], "column STRING")

        # Assemble numeric columns into a single feature vector, skip null rows
        assembled = (
            VectorAssembler(inputCols=numeric_cols, outputCol="_features", handleInvalid="skip")
            .transform(df)
            .select("_features")
        )

        # Compute full Pearson correlation matrix in one Spark job
        corr_matrix = Correlation.corr(assembled, "_features").collect()[0][0]
        arr = corr_matrix.toArray()  # 2-D numpy array, shape (n, n)

        rows = []
        for i, col_a in enumerate(numeric_cols):
            row = {"column": col_a}
            for j, col_b in enumerate(numeric_cols):
                row[col_b] = round(float(arr[i][j]), 4)
            rows.append(row)

        return self.spark.createDataFrame(rows)

    # --------------------------------------------------------------- sample

    def sample(
        self,
        df: DataFrame,
        n: int = 20,
        random: bool = False,
        seed: int = 42,
    ) -> DataFrame:
        """
        Return a small slice of the data as a Spark DataFrame for visual inspection.

        Args:
            df:     Source DataFrame.
            n:      Number of rows (default 20).
            random: If True, take a random sample instead of the first n rows.
            seed:   Random seed (only used when random=True).

        Returns:
            Spark DataFrame.
        """
        if random:
            fraction = min(n / max(df.count(), 1) * 3, 1.0)
            return df.sample(fraction=fraction, seed=seed).limit(n)
        return df.limit(n)

    # ----------------------------------------------------------- cardinality

    def cardinality_report(self, df: DataFrame) -> DataFrame:
        """
        Unique-value counts and ratios for every column, sorted by cardinality.

        Useful for spotting:
        - ID / free-text columns (unique_ratio ~ 1.0)
        - Low-cardinality columns suitable for categorical encoding
        - Constant columns (unique_count == 1)

        Returns a Spark DataFrame.
        """
        n = df.count()
        aggs = [count_distinct(F.col(c)).alias(c) for c in df.columns]
        row  = df.select(aggs).collect()[0].asDict()

        schema = {f.name: f.dataType for f in df.schema.fields}
        rows   = []
        for col in df.columns:
            unique = int(row[col])
            rows.append({
                "column":       col,
                "category":     _type_label(schema[col]),
                "unique_count": unique,
                "unique_%":     round(unique / n * 100, 2) if n else 0.0,
                "likely_role":  (
                    "id / free-text" if unique / n > 0.95 and unique > 100
                    else "constant" if unique == 1
                    else "categorical" if unique <= 50
                    else "high-cardinality"
                ),
            })

        return (
            self.spark.createDataFrame(rows)
            .orderBy(F.col("unique_count").desc())
        )

    # --------------------------------------------------------------- explore

    def explore(self, df: DataFrame, top_n: int = 5) -> None:
        """
        Run a full exploratory pass and print all reports to stdout.

        Intended as a quick one-liner to get an initial feel for a new dataset.
        For deeper analysis, call the individual methods and use `display()` in
        a notebook.

        Args:
            df:    Source DataFrame.
            top_n: Top-N values shown in the categorical frequency tables.
        """
        n_rows = df.count()
        n_cols = len(df.columns)

        print("=" * 70)
        print("  DATA EXPLORER")
        print("=" * 70)
        print(f"  Shape  : {n_rows:,} rows  ×  {n_cols} columns\n")

        print("── OVERVIEW ─────────────────────────────────────────────────────")
        self.overview(df).show(truncate=False)

        print("── NULL REPORT ──────────────────────────────────────────────────")
        self.null_report(df).show(truncate=False)

        print("── NUMERIC STATS ────────────────────────────────────────────────")
        self.numeric_stats(df).show(truncate=False)

        print("── DATETIME STATS ───────────────────────────────────────────────")
        self.datetime_stats(df).show(truncate=False)

        print("── CARDINALITY REPORT ───────────────────────────────────────────")
        self.cardinality_report(df).show(truncate=False)

        print("── CATEGORICAL TOP VALUES ───────────────────────────────────────")
        for col, freq_df in self.categorical_stats(df, top_n=top_n).items():
            print(f"\n  {col}")
            freq_df.show(truncate=False)

        print("── SAMPLE ROWS ──────────────────────────────────────────────────")
        self.sample(df, n=5).show(truncate=False)

        print("=" * 70)


# ---------------------------------------------------------------------------
# RedisReader  — showcase read-back from the Redis hot-store
# ---------------------------------------------------------------------------

class RedisReader:
    """
    Read-back layer demonstrating how downstream consumers (APIs, dashboards)
    query the Redis hot-store populated by the ETL pipeline.

    All methods return plain Python objects (list / dict) so they work equally
    well in notebooks and plain scripts without a Spark dependency.

    Typical notebook usage::

        from src.analyze import RedisReader
        reader = RedisReader()                        # connects to localhost:6379

        # Top-10 tags for Germany
        tags = reader.top_tags("DE", top_n=10)
        for tag, score in tags:
            print(f"{score:.4f}  {tag}")

        # Country-day summary for US on 2026-03-01
        summary = reader.country_day_summary("US", "2026-03-01")
        print(summary)

        # Top-ranked videos for Japan
        videos = reader.top_videos("JP", top_n=5)
        for v in videos:
            print(v["title"], v["daily_rank"])
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
    ) -> None:
        from src.redis_client import get_client, ping as redis_ping

        self._client = get_client(host=host, port=port, db=db)
        if not redis_ping(self._client):
            raise ConnectionError(f"Cannot reach Redis at {host}:{port}")

    # ------------------------------------------------------------------ tags

    def top_tags(self, country: str, top_n: int = 10) -> list[tuple[str, float]]:
        """
        Return the top-N tags for a country ordered by avg_engagement_score.

        Uses ZREVRANGE with WITHSCORES on the Sorted Set written by
        ``save_to_redis("agg_tag_country_engagement")``.

        Args:
            country: Two-letter country code (e.g. ``"US"``, ``"DE"``).
            top_n:   Maximum number of tags to return (default 10).

        Returns:
            List of ``(tag, score)`` tuples, highest score first.
        """
        key = f"trending:tag:{country}"
        raw = self._client.zrevrange(key, 0, top_n - 1, withscores=True)
        return [(tag, score) for tag, score in raw]

    def all_tag_countries(self) -> list[str]:
        """
        List all country codes that have tag data in Redis.

        Returns:
            Sorted list of country codes.
        """
        keys = self._client.keys("trending:tag:*")
        return sorted(k.split(":")[-1] for k in keys)

    # -------------------------------------------------------- country summary

    def country_day_summary(self, country: str, date: str) -> dict:
        """
        Retrieve the aggregated summary for a specific country and date.

        Uses HGETALL on the Hash written by
        ``save_to_redis("agg_country_day_summary")``.

        Args:
            country: Two-letter country code.
            date:    Date string matching the ``snapshot_date`` column
                     (e.g. ``"2026-03-01"``).

        Returns:
            Dict of field → value strings, or an empty dict if not found.
        """
        key = f"summary:{country}:{date}"
        return self._client.hgetall(key)

    def country_day_keys(self, country: str) -> list[str]:
        """
        List all available snapshot dates for a country.

        Args:
            country: Two-letter country code.

        Returns:
            Sorted list of date strings.
        """
        keys = self._client.keys(f"summary:{country}:*")
        # Extract the date part (last segment) from "summary:{country}:{date}"
        return sorted(k.split(":", 2)[-1] for k in keys)

    # ----------------------------------------------------------- top videos

    def top_videos(self, country: str, top_n: int = 10) -> list[dict]:
        """
        Return the top-N stored videos for a country, ordered by daily_rank.

        Uses KEYS + HGETALL on the Hashes written by
        ``save_to_redis("f_youtube_trending")``.

        Note: KEYS is used here for simplicity in the showcase; in production
        use a Sorted Set index or server-side Lua to avoid full-key scans.

        Args:
            country: Two-letter country code.
            top_n:   Maximum number of videos to return (default 10).

        Returns:
            List of dicts (one per video), sorted by ``daily_rank`` ascending.
        """
        pattern = f"video:{country}:*"
        keys = self._client.keys(pattern)
        if not keys:
            return []

        pipe = self._client.pipeline(transaction=False)
        for k in keys:
            pipe.hgetall(k)
        results = pipe.execute()

        videos = [fields for fields in results if fields]
        videos.sort(key=lambda v: int(v.get("daily_rank", 9999)))
        return videos[:top_n]

    def available_video_countries(self) -> list[str]:
        """
        List all countries that have video data stored in Redis.

        Returns:
            Sorted list of country codes.
        """
        keys = self._client.keys("video:*:*")
        return sorted({k.split(":")[1] for k in keys})

