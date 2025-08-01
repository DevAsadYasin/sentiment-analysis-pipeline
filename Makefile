# Makefile for Inference Pipeline Docker Operations
.PHONY: build run test clean help dev monitoring

# Variables
IMAGE_NAME = inference-pipeline
CONTAINER_NAME = inference-pipeline
DATA_DIR = ./data
INPUT_FILE = data/input.csv
OUTPUT_FILE = data/output.csv

# Default target
help:
	@echo "Available commands:"
	@echo "  build      - Build Docker image"
	@echo "  run        - Run inference pipeline with VADER model"
	@echo "  run-bert   - Run inference pipeline with DistilBERT model"
	@echo "  test       - Test the Docker image"
	@echo "  dev        - Start development environment with Jupyter"
	@echo "  monitoring - Start with monitoring"
	@echo "  shell      - Start interactive shell in container"
	@echo "  clean      - Remove containers and images"
	@echo "  logs       - Show container logs"
	@echo "  download   - Download Kaggle datasets"

# Build Docker image
build:
	@echo "Building Docker image..."
	docker build -t $(IMAGE_NAME):latest .
	@echo "Build complete!"

# Run inference with VADER model (fast)
run:
	@echo "Running inference pipeline with VADER model..."
	docker-compose up sentiment-pipeline

# Run inference with DistilBERT model (accurate)
run-bert:
	@echo "Running inference pipeline with DistilBERT model..."
	docker run --rm \
		-v $(PWD)/data:/app/data \
		$(IMAGE_NAME):latest \
		python -m inference_pipeline.main run \
		--input $(INPUT_FILE) \
		--output $(OUTPUT_FILE) \
		--model-type distilbert \
		--batch-size 500

# Test the Docker image
test:
	@echo "Testing Docker image..."
	docker run --rm $(IMAGE_NAME):latest python -m inference_pipeline.main --help
	docker run --rm $(IMAGE_NAME):latest python -c "from inference_pipeline.models import ModelFactory; print('Models:', ModelFactory.list_models())"

# Development environment with Jupyter
dev:
	@echo "Starting development environment..."
	docker-compose --profile dev up notebook

# Start monitoring
monitoring:
	@echo "Starting monitoring..."
	docker-compose --profile monitoring up monitoring

# Interactive shell
shell:
	@echo "Starting interactive shell..."
	docker run --rm -it \
		-v $(PWD)/data:/app/data \
		$(IMAGE_NAME):latest \
		/bin/bash

# Download datasets
download:
	@echo "Downloading Kaggle datasets..."
	docker run --rm \
		-v $(PWD)/data:/app/data \
		-v ~/.kaggle:/home/appuser/.kaggle:ro \
		$(IMAGE_NAME):latest \
		python -m inference_pipeline.main download --dataset amazon

# Show logs
logs:
	docker-compose logs -f sentiment-pipeline

# Clean up
clean:
	@echo "Cleaning up containers and images..."
	docker-compose down --volumes --remove-orphans
	docker system prune -f
	@echo "Cleanup complete!"

# Performance benchmark
benchmark:
	@echo "Running performance benchmark..."
	docker run --rm \
		-v $(PWD)/data:/app/data \
		$(IMAGE_NAME):latest \
		python -m inference_pipeline.main run \
		--input data/large_test.csv \
		--output data/benchmark_output.csv \
		--model-type vader \
		--batch-size 1000 \
		--chunk-size 2000

# Quick start (build and run)
quick-start: build run

# Show container status
status:
	docker-compose ps
