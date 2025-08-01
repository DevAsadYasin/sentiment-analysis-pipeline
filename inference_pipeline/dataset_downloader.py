"""Dataset downloader for Kaggle datasets."""

import logging
from pathlib import Path
from typing import Optional

import kagglehub
import pandas as pd

logger = logging.getLogger(__name__)

class DatasetDownloader:
    """Download and prepare datasets from Kaggle."""
    
    def __init__(self, data_dir: Path = None):
        self.data_dir = data_dir or Path("data")
        self.data_dir.mkdir(exist_ok=True)
    
    def download_amazon_reviews(self, limit: Optional[int] = None) -> Path:
        """Download Amazon Fine Food Reviews dataset."""
        logger.info("📥 Downloading Amazon Fine Food Reviews dataset...")
        
        try:
            # Download dataset
            path = kagglehub.dataset_download("snap/amazon-fine-food-reviews")
            logger.info(f"Downloaded to: {path}")
            
            # Find the CSV file
            source_dir = Path(path)
            csv_files = list(source_dir.glob("*.csv"))
            
            if not csv_files:
                raise FileNotFoundError("No CSV files found in downloaded dataset")
            
            source_file = csv_files[0]  # Take the first CSV file
            
            # Read and process
            logger.info("Processing Amazon reviews dataset...")
            df = pd.read_csv(source_file)
            
            # Select relevant columns and rename for consistency
            if 'Text' in df.columns and 'Score' in df.columns:
                processed_df = df[['Text', 'Score']].copy()
            elif 'text' in df.columns and 'score' in df.columns:
                processed_df = df[['text', 'score']].copy()
                processed_df.rename(columns={'text': 'Text', 'score': 'Score'}, inplace=True)
            else:
                # Try to find text-like columns
                text_cols = [col for col in df.columns if 'text' in col.lower() or 'review' in col.lower()]
                score_cols = [col for col in df.columns if 'score' in col.lower() or 'rating' in col.lower()]
                
                if text_cols and score_cols:
                    processed_df = df[[text_cols[0], score_cols[0]]].copy()
                    processed_df.rename(columns={text_cols[0]: 'Text', score_cols[0]: 'Score'}, inplace=True)
                else:
                    raise ValueError("Could not find text and score columns")
            
            # Clean data
            processed_df = processed_df.dropna(subset=['Text'])
            processed_df['Text'] = processed_df['Text'].astype(str)
            
            # Limit rows if specified
            if limit and len(processed_df) > limit:
                processed_df = processed_df.head(limit)
                logger.info(f"Limited dataset to {limit} rows")
            
            # Save to data directory
            output_file = self.data_dir / "amazon_reviews.csv"
            processed_df.to_csv(output_file, index=False)
            
            logger.info(f"✅ Amazon reviews saved: {output_file} ({len(processed_df):,} rows)")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to download Amazon reviews: {e}")
            raise
    
    def download_sentiment140(self, limit: Optional[int] = None) -> Path:
        """Download Sentiment140 dataset."""
        logger.info("📥 Downloading Sentiment140 dataset...")
        
        try:
            # Download dataset
            path = kagglehub.dataset_download("kazanova/sentiment140")
            logger.info(f"Downloaded to: {path}")
            
            # Find CSV files
            source_dir = Path(path)
            csv_files = list(source_dir.glob("*.csv"))
            
            if not csv_files:
                raise FileNotFoundError("No CSV files found in downloaded dataset")
            
            source_file = csv_files[0]  # Take the first CSV file
            
            # Read and process
            logger.info("Processing Sentiment140 dataset...")
            
            # Sentiment140 has specific format: sentiment, id, date, query, user, text
            try:
                df = pd.read_csv(source_file, encoding='latin1', header=None)
                df.columns = ['sentiment', 'id', 'date', 'query', 'user', 'text']
                
                # Create processed dataframe
                processed_df = pd.DataFrame()
                processed_df['Text'] = df['text'].astype(str)
                processed_df['Score'] = df['sentiment']  # 0=negative, 4=positive
                
            except Exception:
                # Fallback: try reading with headers
                df = pd.read_csv(source_file, encoding='latin1')
                
                # Find text and sentiment columns
                text_cols = [col for col in df.columns if 'text' in col.lower()]
                sentiment_cols = [col for col in df.columns if 'sentiment' in col.lower() or 'target' in col.lower()]
                
                if text_cols and sentiment_cols:
                    processed_df = pd.DataFrame()
                    processed_df['Text'] = df[text_cols[0]].astype(str)
                    processed_df['Score'] = df[sentiment_cols[0]]
                else:
                    raise ValueError("Could not identify text and sentiment columns")
            
            # Clean data
            processed_df = processed_df.dropna(subset=['Text'])
            processed_df['Text'] = processed_df['Text'].astype(str)
            
            # Limit rows if specified
            if limit and len(processed_df) > limit:
                processed_df = processed_df.head(limit)
                logger.info(f"Limited dataset to {limit} rows")
            
            # Save to data directory
            output_file = self.data_dir / "sentiment140.csv"
            processed_df.to_csv(output_file, index=False)
            
            logger.info(f"✅ Sentiment140 saved: {output_file} ({len(processed_df):,} rows)")
            return output_file
            
        except Exception as e:
            logger.error(f"Failed to download Sentiment140: {e}")
            raise
    
    def download_all(self, amazon_limit: int = 50000, sentiment140_limit: int = 100000):
        """Download all datasets."""
        logger.info("📦 Downloading all datasets...")
        
        datasets = {}
        
        try:
            datasets['amazon'] = self.download_amazon_reviews(limit=amazon_limit)
        except Exception as e:
            logger.error(f"Amazon reviews download failed: {e}")
        
        try:
            datasets['sentiment140'] = self.download_sentiment140(limit=sentiment140_limit)
        except Exception as e:
            logger.error(f"Sentiment140 download failed: {e}")
        
        logger.info(f"✅ Dataset download completed. Available: {list(datasets.keys())}")
        return datasets

def main():
    """Main function for CLI usage."""
    downloader = DatasetDownloader()
    downloader.download_all()

if __name__ == "__main__":
    main()
