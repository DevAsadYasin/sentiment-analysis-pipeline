# Multi-stage Docker build for high-performance sentiment analysis pipeline
FROM python:3.10-slim AS builder

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel
RUN pip install -r requirements.txt

# Production stage
FROM python:3.10-slim AS production

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PATH="/opt/venv/bin:$PATH"

# Install runtime dependencies only
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv

# Create app user with home directory
RUN groupadd -r appuser && useradd -r -g appuser -d /home/appuser -s /bin/bash appuser && \
    mkdir -p /home/appuser && \
    chown -R appuser:appuser /home/appuser

# Create app directory
WORKDIR /app

# Copy application code and files
COPY inference_pipeline/ ./inference_pipeline/
COPY data/ ./data/
COPY setup.py README.md requirements.txt ./

# Install the package in development mode (before switching user)
RUN pip install -e .

# Create HuggingFace cache directories with proper permissions
RUN mkdir -p /home/appuser/.cache/huggingface && \
    mkdir -p /home/appuser/.cache/torch && \
    chown -R appuser:appuser /home/appuser/.cache && \
    chmod -R 755 /home/appuser/.cache

# Set HuggingFace environment variables
ENV TRANSFORMERS_CACHE=/home/appuser/.cache/huggingface
ENV HF_HOME=/home/appuser/.cache/huggingface
ENV HOME=/home/appuser

    # Pre-download DistilBERT model to avoid runtime permission issues
    RUN python -c "import sys, os; sys.path.insert(0, '/app'); print('Pre-downloading DistilBERT model...'); exec('''try:\n    from transformers import AutoTokenizer, AutoModelForSequenceClassification\n    model_name = \"distilbert-base-uncased-finetuned-sst-2-english\"\n    print(f\"Downloading tokenizer for {model_name}...\")\n    AutoTokenizer.from_pretrained(model_name)\n    print(f\"Downloading model for {model_name}...\")\n    AutoModelForSequenceClassification.from_pretrained(model_name)\n    print(\"✅ DistilBERT model downloaded successfully\")\nexcept Exception as e:\n    print(f\"⚠️ Model pre-download failed: {e}\")\n    print(\"Model will be downloaded at runtime\")''')" && \
    # Move any cached files from root to appuser home
    if [ -d /root/.cache ]; then \
        cp -r /root/.cache/* /home/appuser/.cache/ 2>/dev/null || true; \
        rm -rf /root/.cache; \
    fi && \
    chown -R appuser:appuser /home/appuser/.cache

    # Create necessary directories and set permissions
    RUN mkdir -p /app/data/output && \
    chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "from inference_pipeline.models import ModelFactory; ModelFactory.list_models()" || exit 1

# Default command
CMD ["python", "-m", "inference_pipeline.main", "--help"]

# Expose port for potential API server
EXPOSE 8080

# Labels for metadata
LABEL maintainer="ML Engineer" \
      version="1.0.0" \
      description="Sentiment analysis pipeline with dual model support" \
      models="VADER,DistilBERT"