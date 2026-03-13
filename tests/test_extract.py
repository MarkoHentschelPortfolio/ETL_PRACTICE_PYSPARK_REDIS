"""Tests for extract module (KaggleExtractor and save_raw_data)."""

import json
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch
from src.extract import KaggleExtractor, save_raw_data


# ---------------------------------------------------------------------------
# KaggleExtractor
# ---------------------------------------------------------------------------

def test_kaggle_extractor_default_init():
    """KaggleExtractor initialises with sensible defaults."""
    extractor = KaggleExtractor()
    assert extractor.force_download is False
    assert extractor.cache_dir is None


def test_kaggle_extractor_custom_init():
    """KaggleExtractor stores custom constructor arguments."""
    extractor = KaggleExtractor(cache_dir='/tmp/cache', force_download=True)
    assert extractor.cache_dir == '/tmp/cache'
    assert extractor.force_download is True


def test_download_dataset_returns_path(tmp_path):
    """download_dataset returns the path given by kagglehub.dataset_download."""
    fake_path = str(tmp_path)
    with patch('src.extract.kagglehub.dataset_download', return_value=fake_path) as mock_dl:
        result = KaggleExtractor().download_dataset('owner/dataset')
    mock_dl.assert_called_once_with('owner/dataset', path=None, force_download=False)
    assert result == fake_path


def test_download_dataset_propagates_exception():
    """download_dataset re-raises exceptions from kagglehub."""
    with patch('src.extract.kagglehub.dataset_download', side_effect=RuntimeError('network error')):
        with pytest.raises(RuntimeError, match='network error'):
            KaggleExtractor().download_dataset('owner/dataset')


# ---------------------------------------------------------------------------
# save_raw_data
# ---------------------------------------------------------------------------

def test_save_raw_data_csv(tmp_path, sample_records):
    """save_raw_data writes a valid CSV from a pandas DataFrame."""
    df = pd.DataFrame(sample_records)
    out = tmp_path / 'raw.csv'
    save_raw_data(df, str(out), format='csv')
    assert out.exists()
    df_back = pd.read_csv(out)
    assert len(df_back) == 3
    assert 'name' in df_back.columns


def test_save_raw_data_json_metadata(tmp_path, sample_records):
    """save_raw_data JSON output contains extracted_at and record_count."""
    df = pd.DataFrame(sample_records)
    out = tmp_path / 'raw.json'
    save_raw_data(df, str(out), format='json')
    content = json.loads(out.read_text())
    assert 'extracted_at' in content
    assert content['record_count'] == 3


def test_save_raw_data_creates_parent_dirs(tmp_path, sample_records):
    """save_raw_data creates missing parent directories automatically."""
    df = pd.DataFrame(sample_records)
    nested = tmp_path / 'a' / 'b' / 'raw.csv'
    save_raw_data(df, str(nested), format='csv')
    assert nested.exists()
