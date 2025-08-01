#!/bin/bash

# Quick setup and run script for users who want to get started immediately

set -e

echo "🚀 ML Ops Batch Inference Pipeline - Quick Start"
echo ""

# Check if Docker is available
if command -v docker &> /dev/null; then
    DOCKER_AVAILABLE=true
    echo "🐳 Docker detected - you can use either Docker or local Python setup"
else
    DOCKER_AVAILABLE=false
    echo "❌ Docker not found - using local Python setup only"
fi

# Check Python
python_cmd=""
PYTHON_AVAILABLE=false
if command -v python3 &> /dev/null; then
    python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1-2)
    if [ "$(printf '%s\n' "3.8" "$python_version" | sort -V | head -n1)" = "3.8" ]; then
        python_cmd="python3"
        PYTHON_AVAILABLE=true
        echo "✅ Python $python_version detected and compatible"
    else
        echo "⚠️  Python $python_version detected but version 3.8+ required"
    fi
elif command -v python &> /dev/null; then
    python_version=$(python --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1-2)
    if [ "$(printf '%s\n' "3.8" "$python_version" | sort -V | head -n1)" = "3.8" ]; then
        python_cmd="python"
        PYTHON_AVAILABLE=true
        echo "✅ Python $python_version detected and compatible"
    else
        echo "⚠️  Python $python_version detected but version 3.8+ required"
    fi
else
    echo "❌ Python not found"
fi

echo ""

# Offer setup options
if [ "$DOCKER_AVAILABLE" = true ] && [ "$PYTHON_AVAILABLE" = true ]; then
    echo "🎯 You have both Docker and Python available. Choose your preferred setup:"
    echo ""
    echo "Option 1: Docker Setup (Recommended - No local dependencies needed)"
    echo "  - Completely isolated environment"
    echo "  - No Python package conflicts"
    echo "  - Easy to deploy and share"
    echo ""
    echo "Option 2: Local Python Setup (Faster for development)"
    echo "  - Direct access to code"
    echo "  - Faster iteration during development"
    echo "  - Uses your local Python environment"
    echo ""
    read -p "Choose setup type (1 for Docker, 2 for Local Python): " choice
    
    case $choice in
        1)
            echo "🐳 Setting up Docker environment..."
            ./scripts/docker-build.sh
            echo ""
            echo "✅ Docker setup complete! Try these commands:"
            echo ""
            echo "# Run demo:"
            echo "docker run --rm sentiment-inference-pipeline:latest python -m inference_pipeline.main demo"
            echo ""
            echo "# Run demo with DistilBERT:"
            echo "docker run --rm sentiment-inference-pipeline:latest python -m inference_pipeline.main demo --model-type distilbert"
            echo ""
            echo "# Process your data (with volume mount):"
            echo "docker run --rm -v \$(pwd)/data:/app/data sentiment-inference-pipeline:latest python -m inference_pipeline.main run --input /app/data/sample_reviews.csv --output /app/data/output.csv --model-type vader"
            echo ""
            echo "# Start API server:"
            echo "docker run --rm -p 8080:8080 sentiment-inference-pipeline:latest python -m inference_pipeline.main serve --port 8080"
            ;;
        2)
            echo "🐍 Setting up local Python environment..."
            ./scripts/setup.sh
            echo ""
            echo "✅ Local setup complete! Try these commands:"
            echo ""
            echo "# Activate environment:"
            echo "source .venv/bin/activate"
            echo ""
            echo "# Run demo:"
            echo "python -m inference_pipeline.main demo"
            echo ""
            echo "# Process your data:"
            echo "python -m inference_pipeline.main run --input data/input.csv --output data/output.csv --model-type vader"
            ;;
        *)
            echo "Invalid choice. Please run the script again."
            exit 1
            ;;
    esac
    
elif [ "$DOCKER_AVAILABLE" = true ]; then
    echo "🐳 Python 3.8+ not available locally, using Docker setup..."
    ./scripts/docker-build.sh
    echo ""
    echo "✅ Docker setup complete! Use these Docker commands:"
    echo ""
    echo "# Run demo:"
    echo "docker run --rm sentiment-inference-pipeline:latest python -m inference_pipeline.main demo"
    echo ""
    echo "# Run demo with DistilBERT:"
    echo "docker run --rm sentiment-inference-pipeline:latest python -m inference_pipeline.main demo --model-type distilbert"
    echo ""
    echo "# Process your data (with volume mount):"
    echo "docker run --rm -v \$(pwd)/data:/app/data sentiment-inference-pipeline:latest python -m inference_pipeline.main run --input /app/data/sample_reviews.csv --output /app/data/output.csv --model-type vader"
    
elif [ "$PYTHON_AVAILABLE" = true ]; then
    echo "🐍 Docker not available, using local Python setup..."
    ./scripts/setup.sh
    echo ""
    echo "✅ Local setup complete! Use these commands:"
    echo ""
    echo "# Activate environment:"
    echo "source .venv/bin/activate"
    echo ""
    echo "# Run demo:"
    echo "python -m inference_pipeline.main demo"
    
else
    echo "❌ Neither Docker nor compatible Python found!"
    echo ""
    echo "Please install one of the following:"
    echo "  - Docker: https://docs.docker.com/get-docker/"
    echo "  - Python 3.8+: https://www.python.org/downloads/"
    echo ""
    echo "Then run this script again."
    exit 1
fi

echo ""
echo "📚 For more options, see the README.md file or run:"
if [ "$DOCKER_AVAILABLE" = true ] && [ "$choice" = "1" -o "$PYTHON_AVAILABLE" != true ]; then
    echo "docker run --rm sentiment-inference-pipeline:latest python -m inference_pipeline.main --help"
else
    echo "python -m inference_pipeline.main --help"
fi
