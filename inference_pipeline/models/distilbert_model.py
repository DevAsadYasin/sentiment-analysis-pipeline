"""DistilBERT sentiment analysis model."""
import logging
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

class DistilBertSentimentModel:
    """DistilBERT-based sentiment analysis model."""
    
    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"):
        """Initialize the DistilBERT model for sentiment analysis."""
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = self._get_device()
        self._loaded = False
    
    def _get_device(self) -> str:
        """Determine the best device for inference."""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def _load_model(self):
        """Load the tokenizer and model."""
        try:
            logger.info(f"Loading transformer model: {self.model_name}")
            logger.info(f"Using device: {self.device}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map=self.device if self.device != "cpu" else None
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            
            self.model.eval()
            
            logger.info("✅ Transformer model loaded successfully")
            self._loaded = True
            
        except Exception as e:
            logger.error(f"Failed to load transformer model: {e}")
            raise
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment for a batch of texts."""
        if not texts:
            return []
        
        if not self._loaded:
            self._load_model()
            
        try:
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = F.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
            
            results = []
            for i, text in enumerate(texts):
                pred = predictions[i].item()
                probs = probabilities[i].cpu().numpy()
                
                sentiment = "POSITIVE" if pred == 1 else "NEGATIVE"
                confidence = float(probs[pred])
                
                results.append({
                    'text': text,
                    'prediction': pred,
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'positive_prob': float(probs[1]),
                    'negative_prob': float(probs[0])
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            return [
                {
                    'text': text,
                    'sentiment': 'NEUTRAL',
                    'confidence': 0.5,
                    'positive_prob': 0.5,
                    'negative_prob': 0.5
                }
                for text in texts
            ]
    
    def predict(self, texts) -> List[Dict[str, Any]]:
        """Predict sentiment for single text or batch of texts."""
        if isinstance(texts, str):
            texts = [texts]
        
        return self.predict_batch(texts)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model."""
        return {
            'name': 'DistilBERT Transformer',
            'model_name': self.model_name,
            'device': self.device,
            'type': 'transformer',
            'description': 'DistilBERT fine-tuned for sentiment analysis with high accuracy'
        }