"""Flask API server for the inference pipeline."""

import logging
import time

from flask import Flask, jsonify, request

from inference_pipeline.metrics import PROMETHEUS_AVAILABLE, metrics_collector
from inference_pipeline.models import ModelFactory

logger = logging.getLogger(__name__)

class InferencePipelineAPI:
    """Flask API for sentiment analysis."""
    
    def __init__(self, model_type: str = 'vader'):
        self.app = Flask(__name__)
        self.model_type = model_type
        self.model = None
        self._setup_routes()
        self._load_model()
    
    def _load_model(self):
        """Load the sentiment analysis model."""
        start_time = time.time()
        try:
            self.model = ModelFactory.create_model(self.model_type)
            # Warm up model
            self.model.predict(["Test sentence for warming up"])
            load_time = time.time() - start_time
            metrics_collector.record_model_load_time(load_time)
            logger.info(f"Model {self.model_type} loaded in {load_time:.2f}s")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint."""
            return jsonify({
                'status': 'healthy',
                'model_type': self.model_type,
                'model_loaded': self.model is not None
            })
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """Predict sentiment for texts."""
            start_time = time.time()
            error = False
            
            try:
                data = request.get_json()
                if not data or 'texts' not in data:
                    return jsonify({'error': 'Missing texts field'}), 400
                
                texts = data['texts']
                if not isinstance(texts, list):
                    texts = [texts]
                
                if not texts:
                    return jsonify({'error': 'Empty texts list'}), 400
                
                # Perform prediction
                results = self.model.predict(texts)
                
                response = {
                    'predictions': results,
                    'model_type': self.model_type,
                    'count': len(results)
                }
                
                return jsonify(response)
                
            except Exception as e:
                error = True
                logger.error(f"Prediction error: {e}")
                return jsonify({'error': str(e)}), 500
                
            finally:
                processing_time = time.time() - start_time
                text_count = len(texts) if 'texts' in locals() else 0
                metrics_collector.record_request(processing_time, text_count, error)
        
        @self.app.route('/metrics', methods=['GET'])
        def metrics():
            """Metrics endpoint."""
            if PROMETHEUS_AVAILABLE and request.headers.get('Accept') == 'text/plain':
                # Return Prometheus format
                from prometheus_client import CONTENT_TYPE_LATEST
                return metrics_collector.get_prometheus_metrics(), 200, {'Content-Type': CONTENT_TYPE_LATEST}
            else:
                # Return JSON format
                return jsonify(metrics_collector.get_metrics())
        
        @self.app.route('/', methods=['GET'])
        def root():
            """Root endpoint with API info."""
            return jsonify({
                'service': 'Sentiment Analysis Pipeline',
                'version': '1.0.0',
                'model_type': self.model_type,
                'endpoints': {
                    'health': '/health',
                    'predict': '/predict (POST)',
                    'metrics': '/metrics'
                }
            })
    
    def run(self, host: str = '0.0.0.0', port: int = 8080, debug: bool = False):
        """Run the Flask server."""
        logger.info(f"Starting inference API on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug)

def create_app(model_type: str = 'vader') -> Flask:
    """Create Flask app for testing."""
    api = InferencePipelineAPI(model_type)
    return api.app

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-type', choices=['vader', 'distilbert'], default='vader')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--debug', action='store_true')
    
    args = parser.parse_args()
    
    api = InferencePipelineAPI(args.model_type)
    api.run(args.host, args.port, args.debug)
