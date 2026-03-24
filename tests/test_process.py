"""Tests for analytics table builders in process module."""

from pyspark.sql import Row

from src.process import YouTubeTrendingProcessor


def test_build_tag_country_engagement_emits_tag_column(spark):
    """Tag-country aggregate should expose `tag` for Redis loader compatibility."""
    rows = [
        Row(
            video_id="v1",
            country="US",
            video_tags="music|pop",
            snapshot_date="2026-03-24",
            daily_rank=1,
            view_count=1000,
            like_count=100,
            comment_count=10,
            daily_movement=2.0,
            weekly_movement=1.0,
        ),
        Row(
            video_id="v2",
            country="US",
            video_tags="music|news",
            snapshot_date="2026-03-24",
            daily_rank=2,
            view_count=2000,
            like_count=200,
            comment_count=20,
            daily_movement=1.0,
            weekly_movement=0.0,
        ),
    ]
    staged_df = spark.createDataFrame(rows)

    processor = YouTubeTrendingProcessor(spark=spark)
    fact_df = processor.build_fact_table(staged_df)
    agg_df = processor.build_tag_country_engagement(fact_df)

    assert "tag" in agg_df.columns
    assert "video_tag" not in agg_df.columns
