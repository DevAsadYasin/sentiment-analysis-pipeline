"""Batch inference pipeline."""

import gc
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterator, List
from dotenv import load_dotenv
import pandas as pd
import os
from inference_pipeline.metrics import metrics_collector
from inference_pipeline.models import ModelFactory

logger = logging.getLogger(__name__)
load_dotenv()
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 100))
class SentimentPipeline:
    """Pipeline for processing large datasets."""
    
    def __init__(self, 
                 model_type: str = 'sklearn',
                 batch_size: int = 1000,
                 chunk_size: int = 10000,
                 max_workers: int = 4,
                 memory_threshold: float = 0.8):
        """Initialize pipeline."""
        
        self.model_type = model_type
        self.batch_size = BATCH_SIZE
        self.chunk_size = chunk_size
        self.max_workers = max_workers
        self.memory_threshold = memory_threshold
        self.model = None
        
    def setup(self):
        """Setup the pipeline."""
        logger.info(f"Setting up pipeline")
        logger.info(f"Model: {self.model_type}, Batch: {self.batch_size}, Chunk: {self.chunk_size}")
        
        start_time = time.time()
        self.model = ModelFactory.create_model(self.model_type)
        
        dummy_texts = ["This is a test sentence for warming up the model."]
        _ = self.model.predict(dummy_texts)
        
        load_time = time.time() - start_time
        metrics_collector.record_model_load_time(load_time)
        
        logger.info("Pipeline setup completed")
    
    def _read_chunks(self, input_path: Path) -> Iterator[pd.DataFrame]:
        """Read file in chunks to manage memory efficiently."""
        try:
            # Read in chunks to avoid loading entire file into memory
            chunk_iter = pd.read_csv(input_path, chunksize=self.chunk_size)
            
            for chunk_idx, chunk in enumerate(chunk_iter):
                logger.info(f"Processing chunk {chunk_idx + 1} ({len(chunk)} rows)")
                yield chunk
                
        except Exception as e:
            logger.error(f"Error reading chunks: {e}")
            raise
    
    def _process_batch_optimized(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Process a batch of texts with optimizations."""
        try:
            # Filter out empty/invalid texts
            valid_texts = [text for text in texts if text and isinstance(text, str) and len(text.strip()) > 0]
            
            if not valid_texts:
                return []
            
            # Process with model
            results = self.model.predict(valid_texts)
            
            return results
            
        except Exception as e:
            logger.error(f"Batch processing error: {e}")
            return []
    
    def _process_chunk_parallel(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Process a chunk with parallel batch processing."""
        try:
            # Extract texts
            texts = chunk['Text'].astype(str).tolist()
            
            # Split into batches
            batches = [texts[i:i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
            
            all_results = []
            
            # Process batches in parallel
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Submit all batch processing tasks
                future_to_batch = {
                    executor.submit(self._process_batch_optimized, batch): batch_idx 
                    for batch_idx, batch in enumerate(batches)
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_batch):
                    batch_idx = future_to_batch[future]
                    try:
                        batch_results = future.result()
                        all_results.extend(batch_results)
                    except Exception as e:
                        logger.error(f"Batch {batch_idx} failed: {e}")
                        # Add empty results for failed batch
                        batch_size = len(batches[batch_idx])
                        empty_results = [
                            {'text': text, 'prediction': 0, 'sentiment': 'negative', 'confidence': 0.0}
                            for text in batches[batch_idx]
                        ]
                        all_results.extend(empty_results)
            
            # Create result DataFrame
            if all_results:
                result_df = chunk.copy()
                result_df['prediction'] = [r['prediction'] for r in all_results[:len(chunk)]]
                result_df['sentiment'] = [r['sentiment'] for r in all_results[:len(chunk)]]
                result_df['confidence'] = [r['confidence'] for r in all_results[:len(chunk)]]
            else:
                # Fallback if no results
                result_df = chunk.copy()
                result_df['prediction'] = 0
                result_df['sentiment'] = 'negative' 
                result_df['confidence'] = 0.0
            
            return result_df
            
        except Exception as e:
            logger.error(f"Chunk processing error: {e}")
            # Return original chunk with default predictions
            chunk['prediction'] = 0
            chunk['sentiment'] = 'negative'
            chunk['confidence'] = 0.0
            return chunk
    
    def _monitor_memory(self):
        """Monitor memory usage and trigger garbage collection if needed."""
        try:
            import psutil
            memory_percent = psutil.virtual_memory().percent / 100.0
            
            if memory_percent > self.memory_threshold:
                logger.warning(f"Memory usage high: {memory_percent:.1%}, triggering GC")
                gc.collect()
                
        except ImportError:
            # psutil not available, use basic gc
            gc.collect()
    
    def process_file(self, input_path: Path, output_path: Path) -> Dict[str, Any]:
        """Process large CSV file efficiently."""
        if not self.model:
            self.setup()
        
        start_time = time.time()
        total_rows = 0
        processed_chunks = 0
        
        logger.info(f"Starting sentiment analysis processing: {input_path} -> {output_path}")
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Process file in chunks and write incrementally
        first_chunk = True
        
        try:
            for chunk in self._read_chunks(input_path):
                # Process chunk
                processed_chunk = self._process_chunk_parallel(chunk)
                
                # Write to output (append mode after first chunk)
                mode = 'w' if first_chunk else 'a'
                header = first_chunk
                
                processed_chunk.to_csv(output_path, mode=mode, index=False, header=header)
                
                # Update counters
                total_rows += len(processed_chunk)
                processed_chunks += 1
                first_chunk = False
                
                # Memory management
                self._monitor_memory()
                
                # Log progress
                elapsed = time.time() - start_time
                rate = total_rows / elapsed if elapsed > 0 else 0
                logger.info(f"Processed {total_rows:,} rows in {elapsed:.1f}s ({rate:.0f} rows/sec)")
        
        except Exception as e:
            logger.error(f"File processing failed: {e}")
            raise
        
        # Final statistics
        total_time = time.time() - start_time
        final_rate = total_rows / total_time if total_time > 0 else 0
        
        logger.info(f"✅ Processing completed: {total_rows:,} rows in {total_time:.1f}s")
        logger.info(f"✅ Average rate: {final_rate:.0f} rows/second")
        logger.info(f"✅ Output saved: {output_path}")
        
        return {
            'total_rows': total_rows,
            'processing_time': total_time,
            'rows_per_second': final_rate,
            'chunks_processed': processed_chunks,
            'output_file': str(output_path)
        }

def create_sentiment_pipeline(
    model_type: str = 'sklearn',
    batch_size: int = 1000,
    chunk_size: int = 10000,
    max_workers: int = 4
) -> SentimentPipeline:
    """Create optimized sentiment analysis pipeline for large-scale processing."""
    
    # Auto-tune parameters based on system
    try:
        import psutil
        cpu_count = psutil.cpu_count()
        memory_gb = psutil.virtual_memory().total / (1024**3)
        
        # Adjust parameters based on system resources
        if cpu_count >= 8:
            max_workers = min(max_workers, cpu_count // 2)
        
        if memory_gb >= 16:
            batch_size = min(batch_size * 2, 2000)
            chunk_size = min(chunk_size * 2, 20000)
        elif memory_gb < 8:
            batch_size = max(batch_size // 2, 500)
            chunk_size = max(chunk_size // 2, 5000)
            
        logger.info(f"Auto-tuned: batch_size={batch_size}, chunk_size={chunk_size}, workers={max_workers}")
        
    except ImportError:
        logger.info("psutil not available, using default parameters")
    
    pipeline = SentimentPipeline(
        model_type=model_type,
        batch_size=batch_size,
        chunk_size=chunk_size,
        max_workers=max_workers
    )
    
    pipeline.setup()
    return pipeline
