#!/bin/bash

# Setup script for the ML Ops Batch Inference Pipeline

set -e

echo "🚀 Setting up ML Ops Batch Inference Pipeline..."

# Check Python version
python_cmd=""
if command -v python3.10 &> /dev/null; then
    python_cmd="python3.10"
elif command -v python3 &> /dev/null; then
    python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1-2)
    if [ "$(printf '%s\n' "3.10" "$python_version" | sort -V | head -n1)" = "3.10" ]; then
        python_cmd="python3"
    else
        echo "❌ Python 3.10+ required but found $python_version"
        echo "💡 Install Python 3.10: brew install python@3.10"
        exit 1
    fi
else
    echo "❌ Python 3.10+ not found. Please install Python 3.10 or higher"
    echo "💡 Install Python 3.10: brew install python@3.10"
    exit 1
fi

python_version=$($python_cmd --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1-2)
required_version="3.10"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then 
    echo "✅ Python version $python_version is compatible"
else
    echo "❌ Python version $python_version is not compatible. Required: $required_version or higher"
    echo "   Please install Python 3.10+ or use Docker deployment option"
    echo "💡 Install Python 3.10: brew install python@3.10"
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    $python_cmd -m venv .venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
echo "⬆️ Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📥 Installing development dependencies..."
pip install -r requirements-dev.txt

# Install package in development mode
echo "🔧 Installing package in development mode..."
pip install -e .

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p data logs models

# Create sample input file if it doesn't exist
if [ ! -f "data/input.csv" ]; then
    echo "📄 Creating sample input file..."
    cat > data/input.csv << 'EOF'
Text
"This product is amazing! I love it so much."
"Terrible quality, completely disappointed."
"It's okay, nothing special but works fine."
"Excellent service and fast delivery!"
"Worst purchase ever, complete waste of money."
EOF
fi

echo ""
echo "✅ Setup completed successfully!"
echo ""
echo "🎯 Quick Start Commands:"
echo "  1. Activate virtual environment: source .venv/bin/activate"
echo "  2. Run demo: python -m inference_pipeline.main demo"
echo "  3. Download datasets: python -m inference_pipeline.main download --dataset amazon"
echo "  4. Process sample data: python -m inference_pipeline.main run --input data/sample_reviews.csv --output data/output.csv --model-type vader"
echo "  5. Start API server: python -m inference_pipeline.main serve --port 8080"
echo ""
echo "🤖 Available Models:"
echo "  --model-type vader         VADER sentiment analyzer (fast, ~12K rows/sec)"
echo "  --model-type distilbert    DistilBERT transformer (accurate, ~2K rows/sec)"
echo ""
echo "🚀 Performance Tuning:"
echo "  --batch-size 1000      Batch size for model inference (default: 1000)"
echo "  --workers 4            Number of worker threads (default: auto)"
echo ""
echo "📊 Available Datasets:"
echo "  Amazon Reviews: 50K product reviews"
echo "  Sentiment140: 100K tweets"
echo ""
echo "🐳 Docker Commands:"
echo "  1. Build: docker build -t inference-pipeline ."
echo "  2. Run: docker run --rm -v \$(pwd)/data:/app/data inference-pipeline:latest python -m inference_pipeline.main run --input data/sample_reviews.csv --output data/results.csv --model-type vader"
echo ""
echo "📚 Help: python -m inference_pipeline.main --help"
