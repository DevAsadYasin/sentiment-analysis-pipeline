"""CLI interface for batch inferen        pipeline = create_sentiment_pipeline(
            model_type=model_type,
            batch_size=batch_size,
            chunk_size=chunk_size,
            max_workers=max_workers
        )eline."""

import logging
import sys
from pathlib import Path

import click

from inference_pipeline.dataset_downloader import DatasetDownloader
from inference_pipeline.pipeline import create_sentiment_pipeline

logger = logging.getLogger(__name__)

@click.group()
@click.version_option(version='1.0.0')
def cli():
    """Sentiment Analysis Batch Inference Pipeline."""
    pass

@cli.command()
@click.option('--input', '-i', 'input_path', required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--output', '-o', 'output_path', required=True, type=click.Path(path_type=Path))
@click.option('--model-type', type=click.Choice(['vader', 'distilbert', 'textblob']), default='vader', 
              help='Model type: vader (VADER) or distilbert (DistilBERT)')
@click.option('--batch-size', type=int, default=1000, help='Batch size for processing')
@click.option('--chunk-size', type=int, default=10000, help='Chunk size for reading large files')
@click.option('--workers', type=int, default=4, help='Number of worker threads')
def run(input_path: Path, output_path: Path, model_type: str, batch_size: int, 
        chunk_size: int, workers: int):
    """Run high-performance batch inference on CSV file."""
    try:
        logger.info(f"Processing: {input_path} -> {output_path}")
        logger.info(f"Model: {model_type}, Batch: {batch_size}, Chunk: {chunk_size}, Workers: {workers}")
        
        pipeline = create_sentiment_pipeline(
            model_type=model_type,
            batch_size=batch_size,
            chunk_size=chunk_size,
            max_workers=workers
        )
        
        results = pipeline.process_file(input_path, output_path)
        
        logger.info(f"✅ Processed {results['total_rows']:,} rows")
        logger.info(f"✅ Performance: {results['rows_per_second']:.0f} rows/second")
        logger.info(f"✅ Output: {output_path}")
        
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        sys.exit(1)

@cli.command()
@click.option('--sample-size', type=int, default=5)
@click.option('--model-type', type=click.Choice(['vader', 'distilbert']), default='vader')
def demo(sample_size: int, model_type: str):
    """Run demo with sample data."""
    try:
        sample_texts = [
            "This product is amazing! I love it so much.",
            "Terrible quality, completely disappointed.",
            "It's okay, nothing special but works fine.",
            "Excellent service and fast delivery!",
            "Worst purchase ever, complete waste of money."
        ][:sample_size]
        
        print(f"🚀 Running demo with {model_type} model...")
        
        if model_type == 'vader':
            from inference_pipeline.models.vader_model import VaderSentimentModel
            model = VaderSentimentModel()
        else:
            from inference_pipeline.models.distilbert_model import DistilBertSentimentModel
            model = DistilBertSentimentModel()
        
        results = model.predict(sample_texts)
        
        print(f"\n📊 Demo Results ({model_type} model):")
        for r in results:
            print(f"  '{r['text']}' -> {r['sentiment']} ({r['confidence']:.2f})")
            
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        sys.exit(1)

@cli.command()
@click.option('--amazon-limit', type=int, default=50000, help='Limit for Amazon reviews dataset')
@click.option('--sentiment140-limit', type=int, default=100000, help='Limit for Sentiment140 dataset')
def download(amazon_limit: int, sentiment140_limit: int):
    """Download datasets from Kaggle."""
    try:
        print("📦 Starting dataset download from Kaggle...")
        print("⚠️  Make sure you have Kaggle API configured (kaggle.json)")
        
        downloader = DatasetDownloader()
        datasets = downloader.download_all(
            amazon_limit=amazon_limit,
            sentiment140_limit=sentiment140_limit
        )
        
        print(f"\n✅ Download completed!")
        for name, path in datasets.items():
            print(f"  📄 {name}: {path}")
        
        print("\n🎯 Ready to process:")
        for name, path in datasets.items():
            print(f"  python -m inference_pipeline.main run --input {path} --output data/{name}_output.csv --model-type vader")
            
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("💡 Make sure you have:")
        print("   1. Kaggle account and API key")
        print("   2. kaggle.json in ~/.kaggle/ or set KAGGLE_USERNAME/KAGGLE_KEY")
        sys.exit(1)

@cli.command()
@click.option('--model-type', type=click.Choice(['vader', 'distilbert']), default='vader')
@click.option('--host', default='0.0.0.0', help='Host to bind the API server')
@click.option('--port', type=int, default=8080, help='Port to bind the API server')
@click.option('--debug', is_flag=True, help='Run in debug mode')
def serve(model_type: str, host: str, port: int, debug: bool):
    """Start the API server."""
    try:
        from inference_pipeline.api import InferencePipelineAPI
        
        print(f"🚀 Starting API server...")
        print(f"   Model: {model_type}")
        print(f"   Address: http://{host}:{port}")
        print(f"   Endpoints:")
        print(f"     • Health: /health")
        print(f"     • Predict: /predict (POST)")
        print(f"     • Metrics: /metrics")
        
        api = InferencePipelineAPI(model_type)
        api.run(host, port, debug)
        
    except Exception as e:
        print(f"❌ API server failed: {e}")
        sys.exit(1)

if __name__ == '__main__':
    cli()
