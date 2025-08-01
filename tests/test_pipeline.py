"""Comprehensive test suite for the inference pipeline."""

import json
import tempfile
import time
from pathlib import Path

import pandas as pd
import pytest

from inference_pipeline.api import create_app
from inference_pipeline.metrics import MetricsCollector
from inference_pipeline.models import ModelFactory
from inference_pipeline.models.distilbert_model import DistilBertSentimentModel
from inference_pipeline.models.vader_model import VaderSentimentModel
from inference_pipeline.pipeline import SentimentPipeline, create_sentiment_pipeline


class TestModels:
    """Test sentiment analysis models."""
    
    def test_vader_model_init(self):
        """Test VADER model initialization."""
        model = VaderSentimentModel()
        assert model.analyzer is not None
    
    def test_vader_prediction_single(self):
        """Test VADER single text prediction."""
        model = VaderSentimentModel()
        result = model.predict("This is a great product!")
        
        assert len(result) == 1
        assert result[0]['sentiment'] in ['POSITIVE', 'NEGATIVE', 'NEUTRAL']
        assert 'confidence' in result[0]
        assert 'text' in result[0]
    
    def test_vader_prediction_batch(self):
        """Test VADER batch prediction."""
        model = VaderSentimentModel()
        texts = [
            "This is amazing!",
            "This is terrible!",
            "This is okay."
        ]
        results = model.predict(texts)
        
        assert len(results) == 3
        for result in results:
            assert result['sentiment'] in ['POSITIVE', 'NEGATIVE', 'NEUTRAL']
            assert 0 <= result['confidence'] <= 1
    
    def test_distilbert_model_init(self):
        """Test DistilBERT model initialization."""
        model = DistilBertSentimentModel()
        assert model.model_name == "distilbert-base-uncased-finetuned-sst-2-english"
        assert model.device in ['cpu', 'cuda', 'mps']
    
    def test_distilbert_prediction_single(self):
        """Test DistilBERT single text prediction."""
        model = DistilBertSentimentModel()
        result = model.predict("This is a great product!")
        
        assert len(result) == 1
        assert result[0]['sentiment'] in ['POSITIVE', 'NEGATIVE']
        assert 'confidence' in result[0]
        assert 'positive_prob' in result[0]
        assert 'negative_prob' in result[0]
    
    def test_distilbert_prediction_batch(self):
        """Test DistilBERT batch prediction."""
        model = DistilBertSentimentModel()
        texts = [
            "This is amazing!",
            "This is terrible!"
        ]
        results = model.predict(texts)
        
        assert len(results) == 2
        for result in results:
            assert result['sentiment'] in ['POSITIVE', 'NEGATIVE']
            assert 0 <= result['confidence'] <= 1
    
    def test_model_factory(self):
        """Test model factory."""
        vader_model = ModelFactory.create_model('vader')
        assert isinstance(vader_model, VaderSentimentModel)
        
        distilbert_model = ModelFactory.create_model('distilbert')
        assert isinstance(distilbert_model, DistilBertSentimentModel)
        
        with pytest.raises(ValueError):
            ModelFactory.create_model('invalid_model')

class TestPipeline:
    """Test pipeline functionality."""
    
    def test_pipeline_creation(self):
        """Test pipeline creation with explicit parameters."""
        # Create pipeline directly to avoid auto-tuning
        pipeline = SentimentPipeline(
            model_type='vader',
            batch_size=100,
            chunk_size=1000,
            max_workers=2
        )
        assert pipeline.model_type == 'vader'
        assert pipeline.batch_size == 100
        assert pipeline.chunk_size == 1000
        assert pipeline.max_workers == 2
    
    def test_pipeline_file_processing(self):
        """Test pipeline file processing."""
        # Create test data
        test_data = pd.DataFrame({
            'Text': [
                "This is a great product!",
                "This is terrible quality.",
                "It's okay, nothing special.",
                "Amazing features!",
                "Worst purchase ever."
            ],
            'Score': [5, 1, 3, 5, 1]
        })
        
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "input.csv"
            output_file = Path(tmpdir) / "output.csv"
            
            test_data.to_csv(input_file, index=False)
            
            pipeline = create_sentiment_pipeline(
                model_type='vader',
                batch_size=500,
                max_workers=2
            )
            
            results = pipeline.process_file(input_file, output_file)
            
            assert results['total_rows'] == 5
            assert results['rows_per_second'] > 0
            assert output_file.exists()
            
            # Check output format
            output_df = pd.read_csv(output_file)
            assert len(output_df) == 5
            assert 'sentiment' in output_df.columns
            assert 'confidence' in output_df.columns

class TestMetrics:
    """Test metrics collection."""
    
    def test_metrics_collector_init(self):
        """Test metrics collector initialization."""
        collector = MetricsCollector()
        metrics = collector.get_metrics()
        
        assert metrics['total_requests'] == 0
        assert metrics['total_texts_processed'] == 0
        assert metrics['errors'] == 0
    
    def test_metrics_recording(self):
        """Test metrics recording."""
        collector = MetricsCollector()
        
        # Record some requests
        collector.record_request(0.1, 5, False)
        collector.record_request(0.2, 3, True)
        
        metrics = collector.get_metrics()
        
        assert metrics['total_requests'] == 2
        assert metrics['total_texts_processed'] == 8
        assert metrics['errors'] == 1
        assert metrics['error_rate'] == 0.5
    
    def test_model_load_time_recording(self):
        """Test model load time recording."""
        collector = MetricsCollector()
        collector.record_model_load_time(1.5)
        
        metrics = collector.get_metrics()
        assert metrics['model_load_time'] == 1.5

class TestAPI:
    """Test API functionality."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app('vader')
        app.config['TESTING'] = True
        return app.test_client()
    
    def test_health_endpoint(self, client):
        """Test health endpoint."""
        response = client.get('/health')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['status'] == 'healthy'
        assert data['model_type'] == 'vader'
    
    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get('/')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['service'] == 'Sentiment Analysis Pipeline'
        assert 'endpoints' in data
    
    def test_predict_endpoint_single(self, client):
        """Test predict endpoint with single text."""
        response = client.post('/predict', 
                             json={'texts': 'This is a great product!'})
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'predictions' in data
        assert len(data['predictions']) == 1
        assert data['count'] == 1
    
    def test_predict_endpoint_batch(self, client):
        """Test predict endpoint with multiple texts."""
        texts = [
            "This is amazing!",
            "This is terrible!",
            "It's okay."
        ]
        response = client.post('/predict', json={'texts': texts})
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert len(data['predictions']) == 3
        assert data['count'] == 3
    
    def test_predict_endpoint_errors(self, client):
        """Test predict endpoint error handling."""
        # Missing texts field
        response = client.post('/predict', json={})
        assert response.status_code == 400
        
        # Empty texts
        response = client.post('/predict', json={'texts': []})
        assert response.status_code == 400
    
    def test_metrics_endpoint(self, client):
        """Test metrics endpoint."""
        # Make a prediction to generate metrics
        client.post('/predict', json={'texts': 'Test text'})
        
        response = client.get('/metrics')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'total_requests' in data
        assert 'total_texts_processed' in data
        assert data['total_requests'] >= 1

class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_empty_text_handling(self):
        """Test handling of empty texts."""
        model = VaderSentimentModel()
        result = model.predict([])
        assert result == []
        
        result = model.predict([""])
        assert len(result) == 1
    
    def test_large_text_handling(self):
        """Test handling of very large texts."""
        model = VaderSentimentModel()
        large_text = "Great product! " * 1000  # Very long text
        result = model.predict(large_text)
        
        assert len(result) == 1
        assert result[0]['sentiment'] in ['POSITIVE', 'NEGATIVE', 'NEUTRAL']
    
    def test_special_characters(self):
        """Test handling of special characters."""
        model = VaderSentimentModel()
        special_text = "Great product! 😊 #awesome @company"
        result = model.predict(special_text)
        
        assert len(result) == 1
        assert result[0]['sentiment'] in ['POSITIVE', 'NEGATIVE', 'NEUTRAL']
    
    def test_non_english_text(self):
        """Test handling of non-English text."""
        model = VaderSentimentModel()
        result = model.predict("¡Excelente producto!")
        
        assert len(result) == 1
        # Should not crash, though accuracy may vary

class TestPerformance:
    """Test performance characteristics."""
    
    def test_vader_performance(self):
        """Test VADER model performance."""
        model = VaderSentimentModel()
        texts = ["Great product!"] * 100
        
        start_time = time.time()
        results = model.predict(texts)
        end_time = time.time()
        
        processing_time = end_time - start_time
        texts_per_second = len(texts) / processing_time
        
        assert len(results) == 100
        assert texts_per_second > 100  # Should process >100 texts/second
    
    def test_distilbert_batch_efficiency(self):
        """Test DistilBERT batch processing efficiency."""
        model = DistilBertSentimentModel()
        texts = ["Great product!", "Terrible quality!"] * 10
        
        # Batch processing should be more efficient than individual calls
        start_time = time.time()
        batch_results = model.predict(texts)
        batch_time = time.time() - start_time
        
        assert len(batch_results) == 20
        assert batch_time < 10  # Should complete within reasonable time

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
