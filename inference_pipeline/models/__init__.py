"""Sentiment analysis models."""
from inference_pipeline.models.distilbert_model import DistilBertSentimentModel
from inference_pipeline.models.vader_model import VaderSentimentModel


class ModelFactory:
    """Factory for creating sentiment analysis models."""
    
    _models = {
        'vader': VaderSentimentModel,
        'distilbert': DistilBertSentimentModel,
        'textblob': TextBlob
    }
    
    @classmethod
    def create_model(cls, model_type: str):
        """Create a model instance by type."""
        if model_type not in cls._models:
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(cls._models.keys())}")
        
        return cls._models[model_type]()
    
    @classmethod
    def list_models(cls):
        """List available models."""
        return list(cls._models.keys())

__all__ = ['ModelFactory', 'VaderSentimentModel', 'DistilBertSentimentModel']