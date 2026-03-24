"""Tests for save_to_redis() and RedisReader using fakeredis (no live server required)."""

import pytest
import fakeredis

from unittest.mock import patch
from pyspark.sql import Row

from src.load import save_to_redis, _write_tag_country_engagement, _write_country_day_summary, _write_fact_youtube_trending


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def fake_client():
    """A fakeredis client that behaves like a real Redis client."""
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture()
def tag_engagement_df(spark):
    """Small agg_tag_country_engagement DataFrame."""
    rows = [
        Row(country="US", tag="music", avg_engagement_score=8.5, avg_rank=3.0, snapshot_date_coverage=5),
        Row(country="US", tag="sports", avg_engagement_score=7.2, avg_rank=5.0, snapshot_date_coverage=4),
        Row(country="DE", tag="gaming", avg_engagement_score=9.1, avg_rank=1.0, snapshot_date_coverage=7),
    ]
    return spark.createDataFrame(rows)


@pytest.fixture()
def country_day_df(spark):
    """Small agg_country_day_summary DataFrame."""
    rows = [
        Row(country="US", snapshot_date="2026-03-01", avg_engagement_score=7.5, avg_rank=10.0, total_videos=50),
        Row(country="DE", snapshot_date="2026-03-01", avg_engagement_score=8.0, avg_rank=8.5, total_videos=40),
    ]
    return spark.createDataFrame(rows)


@pytest.fixture()
def fact_df(spark):
    """Small f_youtube_trending DataFrame."""
    rows = [
        Row(country="US", video_id="vid001", daily_rank=1, title="Video A", view_count=1000000, like_count=50000, comment_count=1000, engagement_score=10.5),
        Row(country="US", video_id="vid002", daily_rank=2, title="Video B", view_count=800000, like_count=40000, comment_count=800, engagement_score=9.8),
        Row(country="DE", video_id="vid003", daily_rank=1, title="Video C", view_count=500000, like_count=25000, comment_count=500, engagement_score=8.2),
    ]
    return spark.createDataFrame(rows)


# ---------------------------------------------------------------------------
# _write_tag_country_engagement
# ---------------------------------------------------------------------------

class TestWriteTagCountryEngagement:
    def test_writes_sorted_sets(self, fake_client, tag_engagement_df):
        n = _write_tag_country_engagement(tag_engagement_df, fake_client, ttl=3600, batch_size=100)
        assert n == 3
        # US has 2 tags
        us_tags = fake_client.zrange("trending:tag:US", 0, -1, withscores=True)
        assert len(us_tags) == 2
        # DE has 1 tag
        de_tags = fake_client.zrange("trending:tag:DE", 0, -1, withscores=True)
        assert len(de_tags) == 1
        assert de_tags[0][0] == "gaming"

    def test_scores_match(self, fake_client, tag_engagement_df):
        _write_tag_country_engagement(tag_engagement_df, fake_client, ttl=3600, batch_size=100)
        score = fake_client.zscore("trending:tag:US", "music")
        assert score == pytest.approx(8.5, rel=1e-4)

    def test_ttl_is_set(self, fake_client, tag_engagement_df):
        _write_tag_country_engagement(tag_engagement_df, fake_client, ttl=3600, batch_size=100)
        ttl = fake_client.ttl("trending:tag:US")
        assert ttl > 0

    def test_raises_on_missing_columns(self, spark, fake_client):
        bad_df = spark.createDataFrame([Row(country="US", avg_engagement_score=1.0)])
        with pytest.raises(ValueError, match="missing columns"):
            _write_tag_country_engagement(bad_df, fake_client, ttl=3600, batch_size=100)


# ---------------------------------------------------------------------------
# _write_country_day_summary
# ---------------------------------------------------------------------------

class TestWriteCountryDaySummary:
    def test_writes_hashes(self, fake_client, country_day_df):
        n = _write_country_day_summary(country_day_df, fake_client, ttl=3600, batch_size=100)
        assert n == 2
        us_data = fake_client.hgetall("summary:US:2026-03-01")
        assert "avg_engagement_score" in us_data
        assert us_data["total_videos"] == "50"

    def test_ttl_is_set(self, fake_client, country_day_df):
        _write_country_day_summary(country_day_df, fake_client, ttl=7200, batch_size=100)
        ttl = fake_client.ttl("summary:DE:2026-03-01")
        assert ttl > 0

    def test_raises_on_missing_columns(self, spark, fake_client):
        bad_df = spark.createDataFrame([Row(country="US")])
        with pytest.raises(ValueError, match="missing columns"):
            _write_country_day_summary(bad_df, fake_client, ttl=3600, batch_size=100)


# ---------------------------------------------------------------------------
# _write_fact_youtube_trending
# ---------------------------------------------------------------------------

class TestWriteFactYoutubeTrending:
    def test_writes_hashes(self, fake_client, fact_df):
        n = _write_fact_youtube_trending(fact_df, fake_client, ttl=3600, batch_size=100)
        assert n == 3
        video = fake_client.hgetall("video:US:vid001")
        assert video["title"] == "Video A"
        assert video["daily_rank"] == "1"

    def test_ttl_is_set(self, fake_client, fact_df):
        _write_fact_youtube_trending(fact_df, fake_client, ttl=1800, batch_size=100)
        assert fake_client.ttl("video:US:vid001") > 0

    def test_top50_cap(self, spark, fake_client):
        """Only top-50 rows per country should be written."""
        rows = [Row(country="US", video_id=f"v{i:03d}", daily_rank=i, title=f"T{i}", view_count=100, like_count=10, comment_count=1, engagement_score=1.0) for i in range(1, 60)]
        big_df = spark.createDataFrame(rows)
        n = _write_fact_youtube_trending(big_df, fake_client, ttl=3600, batch_size=100)
        assert n == 50

    def test_raises_on_missing_columns(self, spark, fake_client):
        bad_df = spark.createDataFrame([Row(country="US", video_id="x")])
        with pytest.raises(ValueError, match="missing columns"):
            _write_fact_youtube_trending(bad_df, fake_client, ttl=3600, batch_size=100)


# ---------------------------------------------------------------------------
# save_to_redis (integration)
# ---------------------------------------------------------------------------

class TestSaveToRedis:
    def test_dispatches_correctly(self, fake_client, tag_engagement_df):
        """save_to_redis should route to the right writer and return key count."""
        with patch("src.load.get_client", return_value=fake_client), \
             patch("src.load.ping", return_value=True):
            n = save_to_redis(tag_engagement_df, "agg_tag_country_engagement")
        assert n == 3

    def test_unknown_table_raises(self, fake_client, tag_engagement_df):
        with patch("src.load.get_client", return_value=fake_client), \
             patch("src.load.ping", return_value=True):
            with pytest.raises(ValueError, match="Unknown table"):
                save_to_redis(tag_engagement_df, "nonexistent_table")

    def test_connection_error_when_ping_fails(self, fake_client, tag_engagement_df):
        with patch("src.load.get_client", return_value=fake_client), \
             patch("src.load.ping", return_value=False):
            with pytest.raises(ConnectionError):
                save_to_redis(tag_engagement_df, "agg_tag_country_engagement")
