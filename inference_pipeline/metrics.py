"""Metrics and monitoring for the inference pipeline."""

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Any, Dict

try:
    from prometheus_client import Counter, Gauge, Histogram, generate_latest
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class PipelineMetrics:
    """Pipeline performance metrics."""
    total_requests: int = 0
    total_texts_processed: int = 0
    total_processing_time: float = 0.0
    average_response_time: float = 0.0
    requests_per_second: float = 0.0
    errors: int = 0
    model_load_time: float = 0.0
    recent_response_times: deque = field(default_factory=lambda: deque(maxlen=100))
    
    def update_request(self, processing_time: float, text_count: int = 1, error: bool = False):
        """Update metrics after processing a request."""
        self.total_requests += 1
        self.total_texts_processed += text_count
        self.total_processing_time += processing_time
        self.recent_response_times.append(processing_time)
        
        if error:
            self.errors += 1
        
        # Calculate averages
        if self.total_requests > 0:
            self.average_response_time = self.total_processing_time / self.total_requests
            self.requests_per_second = self.total_requests / max(self.total_processing_time, 0.001)

class MetricsCollector:
    """Collect and expose pipeline metrics."""
    
    def __init__(self):
        self.metrics = PipelineMetrics()
        self.lock = Lock()
        self._prometheus_metrics = None
        self._init_prometheus()
    
    def _init_prometheus(self):
        """Initialize Prometheus metrics if available."""
        if not PROMETHEUS_AVAILABLE:
            logger.warning("Prometheus client not available. Metrics will be logged only.")
            return
        
        self._prometheus_metrics = {
            'requests_total': Counter('pipeline_requests_total', 'Total number of requests'),
            'texts_processed_total': Counter('pipeline_texts_processed_total', 'Total number of texts processed'),
            'request_duration_seconds': Histogram('pipeline_request_duration_seconds', 'Request duration'),
            'errors_total': Counter('pipeline_errors_total', 'Total number of errors'),
            'model_load_duration_seconds': Gauge('pipeline_model_load_duration_seconds', 'Model load duration'),
            'requests_per_second': Gauge('pipeline_requests_per_second', 'Current requests per second'),
        }
    
    def record_request(self, processing_time: float, text_count: int = 1, error: bool = False):
        """Record a request with its metrics."""
        with self.lock:
            self.metrics.update_request(processing_time, text_count, error)
            
            if self._prometheus_metrics:
                self._prometheus_metrics['requests_total'].inc()
                self._prometheus_metrics['texts_processed_total'].inc(text_count)
                self._prometheus_metrics['request_duration_seconds'].observe(processing_time)
                self._prometheus_metrics['requests_per_second'].set(self.metrics.requests_per_second)
                
                if error:
                    self._prometheus_metrics['errors_total'].inc()
    
    def record_model_load_time(self, load_time: float):
        """Record model loading time."""
        with self.lock:
            self.metrics.model_load_time = load_time
            
            if self._prometheus_metrics:
                self._prometheus_metrics['model_load_duration_seconds'].set(load_time)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics as dictionary."""
        with self.lock:
            return {
                'timestamp': datetime.utcnow().isoformat(),
                'total_requests': self.metrics.total_requests,
                'total_texts_processed': self.metrics.total_texts_processed,
                'total_processing_time': self.metrics.total_processing_time,
                'average_response_time': self.metrics.average_response_time,
                'requests_per_second': self.metrics.requests_per_second,
                'errors': self.metrics.errors,
                'error_rate': self.metrics.errors / max(self.metrics.total_requests, 1),
                'model_load_time': self.metrics.model_load_time,
                'recent_avg_response_time': sum(self.metrics.recent_response_times) / max(len(self.metrics.recent_response_times), 1),
            }
    
    def get_prometheus_metrics(self) -> str:
        """Get Prometheus-formatted metrics."""
        if not PROMETHEUS_AVAILABLE:
            return "# Prometheus client not available\n"
        
        return generate_latest()

# Global metrics collector instance
metrics_collector = MetricsCollector()
