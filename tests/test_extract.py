"""Tests for extract module (KaggleExtractor)."""

import pytest
from unittest.mock import patch
from src.extract import KaggleExtractor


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
