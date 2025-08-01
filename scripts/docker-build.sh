#!/bin/bash

# Build and run Docker container for the inference pipeline

set -e

IMAGE_NAME="sentiment-inference-pipeline"
TAG=${1:-latest}
FULL_IMAGE_NAME="$IMAGE_NAME:$TAG"

echo "🐳 Building Docker image: $FULL_IMAGE_NAME"

# Build the Docker image
docker build -t $FULL_IMAGE_NAME .

echo "✅ Docker image built successfully!"

# Show usage examples
echo ""
echo "🚀 Usage examples:"
echo ""
echo "1. Run with sample data:"
echo "   docker run --rm -v \$(pwd)/data:/app/data $FULL_IMAGE_NAME python -m inference_pipeline.main demo"
echo ""
echo "2. Process your own data:"
echo "   docker run --rm -v \$(pwd)/data:/app/data $FULL_IMAGE_NAME python -m inference_pipeline.main run --input /app/data/input.csv --output /app/data/output.csv --model-type vader"
echo ""
echo "3. Start API server:"
echo "   docker run --rm -p 8080:8080 -v \$(pwd)/data:/app/data $FULL_IMAGE_NAME python -m inference_pipeline.main serve --port 8080"
echo ""
echo "4. Start metrics server:"
echo "   docker run --rm -p 8000:8000 -v \$(pwd)/data:/app/data $FULL_IMAGE_NAME python -m inference_pipeline.main serve-metrics"
