#!/usr/bin/env python3
"""Health check script for the inference pipeline."""

import argparse
import sys
import time
from typing import Any, Dict

import requests


def check_api_health(host: str = "localhost", port: int = 8080) -> Dict[str, Any]:
    """Check if the API is healthy."""
    try:
        url = f"http://{host}:{port}/health"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            return {
                "status": "healthy",
                "response_time": response.elapsed.total_seconds(),
                "data": response.json()
            }
        else:
            return {
                "status": "unhealthy",
                "error": f"HTTP {response.status_code}",
                "response_time": response.elapsed.total_seconds()
            }
    except requests.exceptions.RequestException as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "response_time": None
        }

def check_prediction_endpoint(host: str = "localhost", port: int = 8080) -> Dict[str, Any]:
    """Check if the prediction endpoint is working."""
    try:
        url = f"http://{host}:{port}/predict"
        test_data = {"texts": ["This is a test sentence."]}
        
        start_time = time.time()
        response = requests.post(url, json=test_data, timeout=10)
        response_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            if "predictions" in data and len(data["predictions"]) == 1:
                return {
                    "status": "healthy",
                    "response_time": response_time,
                    "prediction_count": len(data["predictions"])
                }
            else:
                return {
                    "status": "unhealthy",
                    "error": "Invalid response format",
                    "response_time": response_time
                }
        else:
            return {
                "status": "unhealthy",
                "error": f"HTTP {response.status_code}",
                "response_time": response_time
            }
    except requests.exceptions.RequestException as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "response_time": None
        }

def check_metrics_endpoint(host: str = "localhost", port: int = 8080) -> Dict[str, Any]:
    """Check if the metrics endpoint is working."""
    try:
        url = f"http://{host}:{port}/metrics"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            required_fields = ["total_requests", "total_texts_processed", "errors"]
            
            if all(field in data for field in required_fields):
                return {
                    "status": "healthy",
                    "response_time": response.elapsed.total_seconds(),
                    "total_requests": data.get("total_requests", 0)
                }
            else:
                return {
                    "status": "unhealthy",
                    "error": "Missing required metric fields",
                    "response_time": response.elapsed.total_seconds()
                }
        else:
            return {
                "status": "unhealthy",
                "error": f"HTTP {response.status_code}",
                "response_time": response.elapsed.total_seconds()
            }
    except requests.exceptions.RequestException as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "response_time": None
        }

def main():
    """Main health check function."""
    parser = argparse.ArgumentParser(description="Health check for inference pipeline API")
    parser.add_argument("--host", default="localhost", help="API host")
    parser.add_argument("--port", type=int, default=8080, help="API port")
    parser.add_argument("--timeout", type=int, default=30, help="Overall timeout in seconds")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    print(f"🏥 Health check for inference pipeline at {args.host}:{args.port}")
    print("=" * 60)
    
    overall_healthy = True
    
    # Check health endpoint
    print("🔍 Checking health endpoint...")
    health_result = check_api_health(args.host, args.port)
    if health_result["status"] == "healthy":
        print(f"  ✅ Health endpoint: OK ({health_result['response_time']:.3f}s)")
        if args.verbose:
            print(f"     Model: {health_result['data'].get('model_type', 'unknown')}")
    else:
        print(f"  ❌ Health endpoint: FAILED - {health_result['error']}")
        overall_healthy = False
    
    # Check prediction endpoint
    print("🔍 Checking prediction endpoint...")
    prediction_result = check_prediction_endpoint(args.host, args.port)
    if prediction_result["status"] == "healthy":
        print(f"  ✅ Prediction endpoint: OK ({prediction_result['response_time']:.3f}s)")
        if args.verbose:
            print(f"     Predictions: {prediction_result['prediction_count']}")
    else:
        print(f"  ❌ Prediction endpoint: FAILED - {prediction_result['error']}")
        overall_healthy = False
    
    # Check metrics endpoint
    print("🔍 Checking metrics endpoint...")
    metrics_result = check_metrics_endpoint(args.host, args.port)
    if metrics_result["status"] == "healthy":
        print(f"  ✅ Metrics endpoint: OK ({metrics_result['response_time']:.3f}s)")
        if args.verbose:
            print(f"     Total requests: {metrics_result['total_requests']}")
    else:
        print(f"  ❌ Metrics endpoint: FAILED - {metrics_result['error']}")
        overall_healthy = False
    
    print("=" * 60)
    
    if overall_healthy:
        print("🎉 All health checks passed!")
        sys.exit(0)
    else:
        print("💥 Some health checks failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
