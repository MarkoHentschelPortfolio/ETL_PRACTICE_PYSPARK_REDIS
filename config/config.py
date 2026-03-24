"""
Configuration for Kaggle datasets

For Kaggle datasets:
- dataset_id: The Kaggle dataset identifier (username/dataset-name)
- file_path: Specific CSV/file name within the dataset (required if dataset has multiple files)
- To find available files, visit the dataset page on Kaggle

Example datasets:
- Netflix: shivamb/netflix-shows (single CSV, ~7MB)
- YouTube Trending: asaniczka/trending-youtube-videos-113-countries (multiple CSVs, country-specific, 2.3GB total)
"""

import os
from datetime import datetime

# Generate extraction date for file naming
extraction_date = datetime.now().strftime("%Y%m%d")

# ---------------------------------------------------------------------------
# Redis configuration
# ---------------------------------------------------------------------------
REDIS_CONFIG = {
    "host": os.getenv("REDIS_HOST", "localhost"),
    "port": int(os.getenv("REDIS_PORT", 6379)),
    "db": int(os.getenv("REDIS_DB", 0)),
    # TTL in seconds: 24 h default — keeps hot data fresh without manual eviction
    "ttl": int(os.getenv("REDIS_TTL", 86400)),
}

# Kaggle dataset configurations
DATA_CONFIGS = {
    # YouTube trending videos (single CSV with all 113 countries, 2.3GB dataset)
    # Uses kagglehub.dataset_download() to get directory, then loads the single CSV
    'youtube_trending': {
        'dataset_id': 'asaniczka/trending-youtube-videos-113-countries',
        'file_path': '',  # Empty = auto-detect first CSV in dataset (single file with all countries)
        'raw_data_file': f"data/raw/youtube_trending_{extraction_date}.csv",
        'table_name': 'youtube_trending',
        'fill_map': {
            'video_id': '',
            'title': '',
            'channel_name': '',
            'daily_rank': 0,
            'view_count': 0,
            'like_count': 0,
            'comment_count': 0,
        },
        'dtype_map': {
            'video_id': 'string',
            'title': 'string',
            'channel_name': 'string',
            'channel_id': 'string',
            'country': 'string',
            'daily_rank': 'int',
            'daily_movement': 'int',
            'weekly_movement': 'int',
            'view_count': 'bigint',
            'like_count': 'bigint',
            'comment_count': 'bigint',
        },
        'exclude_cols': ['thumbnail_url', 'kind'],
    }
}

