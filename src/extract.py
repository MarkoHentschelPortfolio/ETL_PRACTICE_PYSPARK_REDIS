"""Extract module: Kaggle dataset loading with caching and error handling"""

import logging
from typing import Optional
import kagglehub

logger = logging.getLogger(__name__)


class KaggleExtractor:
    """Handle Kaggle dataset loading with caching and version management."""
    
    def __init__(
        self,
        cache_dir: Optional[str] = None,
        force_download: bool = False,
    ):
        """
        Initialize Kaggle extractor.
        
        Args:
            cache_dir: Directory for caching downloaded datasets (None = default kagglehub cache)
            force_download: Force re-download even if cached
        """
        self.cache_dir = cache_dir
        self.force_download = force_download
        logger.info(f"KaggleExtractor initialized (cache_dir: {cache_dir})")
    
    def download_dataset(
        self,
        dataset_id: str,
        path: Optional[str] = None,
        force_download: bool = False
    ) -> str:
        """
        Download entire Kaggle dataset to local directory.
        
        Args:
            dataset_id: Kaggle dataset identifier
            path: Local path to download to (None = kagglehub default cache)
            force_download: Force re-download even if cached
            
        Returns:
            Path to downloaded dataset directory
        """
        try:
            logger.info(f"Downloading Kaggle dataset: {dataset_id}")
            
            # Download dataset
            download_path = kagglehub.dataset_download(
                dataset_id,
                path=path,
                force_download=force_download or self.force_download
            )
            
            logger.info(f"Dataset downloaded to: {download_path}")
            return download_path
            
        except Exception as e:
            logger.error(f"Error downloading Kaggle dataset {dataset_id}: {e}")
            raise


