"""VADER sentiment analysis model."""
import logging
from typing import Any, Dict, List

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logger = logging.getLogger(__name__)

class VaderSentimentModel:
    """VADER-based sentiment analysis model."""
    
    def __init__(self):
        """Initialize VADER sentiment analyzer."""
        self.analyzer = SentimentIntensityAnalyzer()
        logger.info("✅ VADER sentiment model initialized")
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment for a batch of texts."""
        if not texts:
            return []
        
        results = []
        for text in texts:
            scores = self.analyzer.polarity_scores(text)
            
            compound = scores['compound']
            if compound >= 0.05:
                sentiment = "POSITIVE"
            elif compound <= -0.05:
                sentiment = "NEGATIVE"
            else:
                sentiment = "NEUTRAL"
            
            confidence = abs(compound)
            prediction = 1 if sentiment == "POSITIVE" else 0
            
            results.append({
                'text': text,
                'prediction': prediction,
                'sentiment': sentiment,
                'confidence': confidence,
                'positive_prob': scores['pos'],
                'negative_prob': scores['neg'],
                'neutral_prob': scores['neu'],
                'compound_score': compound
            })
        
        return results
    
    def predict(self, texts) -> List[Dict[str, Any]]:
        """Predict sentiment for single text or batch of texts."""
        if isinstance(texts, str):
            texts = [texts]
        
        return self.predict_batch(texts)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model."""
        return {
            'name': 'VADER Sentiment Analyzer',
            'type': 'sklearn',
            'description': 'Fast lexicon-based sentiment analysis'
        }
