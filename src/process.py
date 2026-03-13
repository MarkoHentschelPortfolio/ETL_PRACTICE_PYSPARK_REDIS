"""Process module: Build analytics-ready YouTube Trending datasets from staged Parquet files.

Analytics Use-Cases Implemented
--------------------------------
1. **Engagement per video_tag x country**  (``agg_tag_country_engagement``)
   - ``video_tags`` (pipe-separated) are exploded into individual tags.
   - Aggregates avg engagement_score, avg rank, view metrics per (tag, country).
   - ``snapshot_date_coverage`` column tracks how many dates a tag appeared, so
     consumers can filter to tags with sufficient multi-date coverage.
   - NOTE: population-weighted normalisation is deferred to the consumption layer
     because population data is not yet part of this pipeline. Add a population
     lookup DataFrame and divide ``avg_engagement_score`` by (population / 1e6)
     to get "engagement per million inhabitants".

2. **Engagement ratios**  (added to fact table)
   - ``view_to_like_ratio``      : views per like  (lower -> stronger like engagement)
   - ``view_to_comment_ratio``   : views per comment
   - ``rank_to_view_ratio``      : daily_rank / view_count  (rank position vs raw reach)
   - ``rank_to_like_ratio``      : daily_rank / like_count  (rank position vs appreciation)
   - ``rank_to_engagement_ratio``: daily_rank / engagement_score
                                   (ranks well but low engagement -> still climbing)

3. **engagement_score**  (replaces redundant like_count / comment_count)
   - EDA finding: like_count and comment_count are nearly identical signals; both
     are driven by view_count -> combine into one column to reduce redundancy.
   - ``engagement_score     = log1p(0.6 * like_count + 0.4 * comment_count)``
   - ``engagement_score_raw``  kept for sum-aggregations (log values are not summable).
   - Raw columns (like_count, comment_count) are retained in the fact table for
     drilldown; use engagement_score for cross-video comparisons.

4. **velocity_score**  (from daily / weekly movement consistency)
   - EDA finding: daily and weekly movement carry consistent rank-trajectory signals.
   - ``velocity_score = 0.7 * daily_movement + 0.3 * weekly_movement``
   - Positive value -> climbing in ranking (rank number decreasing).
   - Higher daily weight captures recent momentum; weekly weight adds stability.

5. **Country x date summary**  (``agg_country_day_summary``)
   - Aggregates per (country, snapshot_date) to surface how engagement and
     ranking velocity co-evolve across dates.
   - EDA found near-zero engagement-rank-movement correlation on single-day data.
     This table enables the multi-date time-series view needed to retest that.

Output Tables
-------------
``f_youtube_trending``          Enriched per-video fact table (grain: video_id x country x snapshot_date)
``agg_tag_country_engagement``  Tag x country engagement aggregation
``agg_country_day_summary``     Country x date summary for temporal analysis
"""

import logging
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Composite score weights (adjust here for tuning experiments)
# ---------------------------------------------------------------------------

_LIKE_WEIGHT: float    = 0.6   # engagement_score: weight for like_count
_COMMENT_WEIGHT: float = 0.4   # engagement_score: weight for comment_count
_DAILY_WEIGHT: float   = 0.7   # velocity_score:   weight for daily_movement
_WEEKLY_WEIGHT: float  = 0.3   # velocity_score:   weight for weekly_movement


# ---------------------------------------------------------------------------
# Processor
# ---------------------------------------------------------------------------

class YouTubeTrendingProcessor:
    """Build analytics-ready datasets from staged YouTube Trending parquet files.

    Parameters
    ----------
    spark:
        Active SparkSession.
    staging_path:
        Directory containing staged Parquet partitions
        (output of the load stage, e.g. ``data/staging/youtube_trending``).
    analytics_path:
        Root directory for output analytics tables (e.g. ``data/processed``).
    output_format:
        Output file format: ``'parquet'`` (default) or ``'csv'``.
    """

    def __init__(
        self,
        spark: SparkSession,
        staging_path: str = "data/staging/youtube_trending",
        analytics_path: str = "data/processed",
        output_format: str = "parquet",
    ) -> None:
        self.spark = spark
        self.staging_path = staging_path
        self.analytics_path = analytics_path
        self.output_format = output_format
        logger.info(
            "YouTubeTrendingProcessor ready -- staging: %s | output: %s",
            staging_path,
            analytics_path,
        )

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_staged_data(self) -> DataFrame:
        """Read all staged YouTube Trending Parquet partitions into one DataFrame."""
        logger.info("Loading staged data from %s", self.staging_path)
        df = self.spark.read.parquet(self.staging_path)
        row_count = df.count()
        logger.info("Loaded %d records (%d columns)", row_count, len(df.columns))
        return df

    # ------------------------------------------------------------------
    # Feature engineering helpers
    # ------------------------------------------------------------------

    def _add_engagement_score(self, df: DataFrame) -> DataFrame:
        """Add ``engagement_score`` and ``engagement_score_raw``.

        Collapses the redundant (like_count, comment_count) pair into a single
        column using a log-transformed weighted sum::

            engagement_score_raw = 0.6 * like_count + 0.4 * comment_count
            engagement_score     = log1p(engagement_score_raw)

        The raw column is kept so that downstream aggregations can sum across
        rows without the distortion that summing log values would introduce.
        """
        raw_expr = (
            F.lit(_LIKE_WEIGHT) * F.col("like_count")
            + F.lit(_COMMENT_WEIGHT) * F.col("comment_count")
        )
        return (
            df
            .withColumn("engagement_score_raw", raw_expr)
            .withColumn("engagement_score", F.log1p(raw_expr))
        )

    def _add_velocity_score(self, df: DataFrame) -> DataFrame:
        """Add ``velocity_score`` combining daily and weekly ranking movement.

        ::

            velocity_score = 0.7 * daily_movement + 0.3 * weekly_movement

        A positive score means the video is climbing (rank number decreasing).
        The higher daily weight captures current momentum; the weekly weight
        anchors it to the broader trend.
        """
        return df.withColumn(
            "velocity_score",
            F.lit(_DAILY_WEIGHT) * F.col("daily_movement")
            + F.lit(_WEEKLY_WEIGHT) * F.col("weekly_movement"),
        )

    def _add_engagement_ratios(self, df: DataFrame) -> DataFrame:
        """Add ratio columns for engagement-quality and rank-vs-engagement analysis.

        Columns added
        -------------
        ``view_to_like_ratio``       -- views per like (how many views earns 1 like)
        ``view_to_comment_ratio``    -- views per comment
        ``rank_to_view_ratio``       -- daily_rank / view_count  (rank relative to raw reach)
        ``rank_to_like_ratio``       -- daily_rank / like_count  (rank relative to appreciation)
        ``rank_to_engagement_ratio`` -- daily_rank / engagement_score
                                        (high value -> ranking despite low engagement;
                                         typical of videos trending before engagement catches up)

        All ratios use F.when(... > 0) guards to avoid division-by-zero nulls.
        """
        return (
            df
            .withColumn(
                "view_to_like_ratio",
                F.when(F.col("like_count") > 0,
                       F.col("view_count") / F.col("like_count")
                ).otherwise(None),
            )
            .withColumn(
                "view_to_comment_ratio",
                F.when(F.col("comment_count") > 0,
                       F.col("view_count") / F.col("comment_count")
                ).otherwise(None),
            )
            .withColumn(
                "rank_to_view_ratio",
                F.when(F.col("view_count") > 0,
                       F.col("daily_rank") / F.col("view_count")
                ).otherwise(None),
            )
            .withColumn(
                "rank_to_like_ratio",
                F.when(F.col("like_count") > 0,
                       F.col("daily_rank") / F.col("like_count")
                ).otherwise(None),
            )
            .withColumn(
                "rank_to_engagement_ratio",
                F.when(F.col("engagement_score") > 0,
                       F.col("daily_rank") / F.col("engagement_score")
                ).otherwise(None),
            )
        )

    # ------------------------------------------------------------------
    # Table builders
    # ------------------------------------------------------------------

    def build_fact_table(self, df: DataFrame) -> DataFrame:
        """Return the enriched per-video fact table.

        Grain: ``video_id x country x snapshot_date``.

        Adds ``engagement_score``, ``velocity_score``, and all engagement ratio
        columns to the staged data. Raw metric columns (``view_count``,
        ``like_count``, ``comment_count``) are kept for drilldown; prefer
        ``engagement_score`` for cross-video comparisons.
        """
        df = self._add_engagement_score(df)
        df = self._add_velocity_score(df)
        df = self._add_engagement_ratios(df)
        logger.info("Built enriched fact table")
        return df

    def build_tag_country_engagement(self, df: DataFrame) -> DataFrame:
        """Aggregate engagement metrics per (video_tag, country).

        ``video_tags`` contains pipe-separated tag strings (YouTube standard, e.g.
        ``'music|pop|2024'``). Tags are lower-cased and trimmed; ``[none]`` /
        empty tags are excluded before aggregation.

        Typical use-cases
        -----------------
        - Which content categories generate the most engagement per country?
        - Are niche topics outperforming in specific markets?
        - Population-weighted comparison (consumption layer): divide
          ``avg_engagement_score`` by ``(country_population / 1_000_000)``
          once a population lookup table is available.

        Key output columns
        ------------------
        ``unique_video_count``        -- distinct videos carrying the tag x country
        ``avg_engagement_score``      -- mean log-normalised engagement
        ``total_engagement_raw``      -- sum of raw weighted engagement (summable)
        ``avg_daily_rank``            -- mean chart position (lower is better)
        ``avg_view_count``            -- mean view count
        ``avg_view_to_like_ratio``    -- engagement quality: views per like
        ``avg_view_to_comment_ratio`` -- engagement quality: views per comment
        ``avg_velocity_score``        -- mean rank momentum
        ``snapshot_date_coverage``    -- distinct snapshot dates the tag appeared on
        """
        tags_df = (
            df
            .withColumn(
                "video_tag",
                F.explode(
                    F.split(
                        # strip leading/trailing brackets and stray quotes that
                        # YouTube sometimes wraps around the full tags string
                        F.regexp_replace(F.col("video_tags"), r'^\[|\]$|"', ""),
                        r"\|",
                    )
                ),
            )
            .withColumn("video_tag", F.trim(F.lower(F.col("video_tag"))))
            .filter(
                F.col("video_tag").isNotNull()
                & (F.col("video_tag") != "")
                & (F.col("video_tag") != "[none]")
                & (F.col("video_tag") != "none")
            )
        )

        agg_df = (
            tags_df
            .groupBy("video_tag", "country")
            .agg(
                F.count_distinct("video_id").alias("unique_video_count"),
                F.avg("engagement_score").alias("avg_engagement_score"),
                F.sum("engagement_score_raw").alias("total_engagement_raw"),
                F.avg("daily_rank").alias("avg_daily_rank"),
                F.avg("view_count").alias("avg_view_count"),
                F.avg("view_to_like_ratio").alias("avg_view_to_like_ratio"),
                F.avg("view_to_comment_ratio").alias("avg_view_to_comment_ratio"),
                F.avg("velocity_score").alias("avg_velocity_score"),
                F.count_distinct("snapshot_date").alias("snapshot_date_coverage"),
            )
            .orderBy(F.desc("avg_engagement_score"))
        )

        logger.info("Built tag x country engagement table: %d rows", agg_df.count())
        return agg_df

    def build_country_day_summary(self, df: DataFrame) -> DataFrame:
        """Aggregate per (country, snapshot_date) for temporal correlation analysis.

        EDA on single-day data showed that ranking movement (velocity) and
        engagement are almost uncorrelated. This table enables the multi-date
        time-series view needed to revisit that finding -- e.g. by tracking
        whether ``avg_engagement_score`` and ``avg_velocity_score`` move together
        across consecutive snapshot dates for the same country.

        Key output columns
        ------------------
        ``trending_video_count``      -- distinct trending videos that day
        ``avg_engagement_score``      -- mean log-normalised engagement
        ``avg_velocity_score``        -- mean rank momentum
        ``avg_daily_rank``            -- mean chart position
        ``avg_view_to_like_ratio``    -- engagement quality indicator
        ``avg_view_to_comment_ratio`` -- engagement quality indicator
        ``total_views``               -- total view count (raw reach)
        ``total_engagement_raw``      -- sum of raw engagement (summable across rows)
        """
        summary_df = (
            df
            .groupBy("country", "snapshot_date")
            .agg(
                F.count_distinct("video_id").alias("trending_video_count"),
                F.avg("engagement_score").alias("avg_engagement_score"),
                F.avg("velocity_score").alias("avg_velocity_score"),
                F.avg("daily_rank").alias("avg_daily_rank"),
                F.avg("view_to_like_ratio").alias("avg_view_to_like_ratio"),
                F.avg("view_to_comment_ratio").alias("avg_view_to_comment_ratio"),
                F.sum("view_count").alias("total_views"),
                F.sum("engagement_score_raw").alias("total_engagement_raw"),
            )
            .orderBy("country", "snapshot_date")
        )
        logger.info("Built country x date summary table")
        return summary_df

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def _save_table(self, df: DataFrame, table_name: str) -> None:
        """Persist a DataFrame to the analytics output directory."""
        output_path = f"{self.analytics_path}/{table_name}"
        Path(self.analytics_path).mkdir(parents=True, exist_ok=True)
        logger.info("Saving %s -> %s (%s)", table_name, output_path, self.output_format)

        writer = df.write.mode("overwrite")
        if self.output_format == "parquet":
            writer.parquet(output_path)
        elif self.output_format == "csv":
            writer.option("header", "true").csv(output_path)
        else:
            writer.format(self.output_format).save(output_path)

        logger.info("Saved %s", table_name)

    # ------------------------------------------------------------------
    # Pipeline entry point
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """Execute the full analytics pipeline and persist all output tables.

        Steps
        -----
        1. Load staged Parquet files.
        2. Build enriched fact table (scores + ratios).
        3. Build tag x country engagement aggregation.
        4. Build country x date summary.
        5. Persist all tables to ``analytics_path``.

        Returns
        -------
        dict
            ``{table_name: DataFrame}`` for all produced tables.
        """
        logger.info("Starting YouTube Trending analytics pipeline")

        df_staged = self.load_staged_data()

        df_fact = self.build_fact_table(df_staged)
        self._save_table(df_fact, "f_youtube_trending")

        df_tag_country = self.build_tag_country_engagement(df_fact)
        self._save_table(df_tag_country, "agg_tag_country_engagement")

        df_country_day = self.build_country_day_summary(df_fact)
        self._save_table(df_country_day, "agg_country_day_summary")

        logger.info("YouTube Trending analytics pipeline complete")
        return {
            "f_youtube_trending": df_fact,
            "agg_tag_country_engagement": df_tag_country,
            "agg_country_day_summary": df_country_day,
        }
