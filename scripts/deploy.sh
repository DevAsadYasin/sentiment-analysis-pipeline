#!/bin/bash
set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "🚀 Starting production deployment for Inference Pipeline"
echo "=================================================="

# Configuration
MODEL_TYPE=${MODEL_TYPE:-"distilbert"}
DOCKER_TAG=${DOCKER_TAG:-"latest"}
COMPOSE_PROFILE=${COMPOSE_PROFILE:-""}

echo "📋 Configuration:"
echo "  Model Type: $MODEL_TYPE"
echo "  Docker Tag: $DOCKER_TAG"
echo "  Compose Profile: $COMPOSE_PROFILE"
echo ""

# Change to project directory
cd "$PROJECT_DIR"

echo "🏗️  Building Docker image..."
docker build -f Dockerfile --target production -t inference-pipeline:$DOCKER_TAG .

echo "🔍 Running health checks on built image..."
docker run --rm inference-pipeline:$DOCKER_TAG python -m pytest tests/ -v --tb=short

echo "🧹 Cleaning up old containers..."
docker-compose down --remove-orphans || true

echo "🏃 Starting services..."
if [ -n "$COMPOSE_PROFILE" ]; then
    echo "  Using profile: $COMPOSE_PROFILE"
    docker-compose --profile $COMPOSE_PROFILE up -d
else
    docker-compose up -d
fi

echo "⏳ Waiting for services to be ready..."
sleep 10

echo "🏥 Running health checks..."
if docker-compose exec -T inference-pipeline python /app/scripts/health_check.py --verbose; then
    echo "✅ Health checks passed!"
else
    echo "❌ Health checks failed!"
    echo "📋 Container logs:"
    docker-compose logs inference-pipeline
    exit 1
fi

echo "📊 Service status:"
docker-compose ps

echo "🎉 Deployment completed successfully!"
echo ""
echo "📡 API available at: http://localhost:8080"
echo "🏥 Health check: http://localhost:8080/health"
echo "📈 Metrics: http://localhost:8080/metrics"

if [[ "$COMPOSE_PROFILE" == *"monitoring"* ]]; then
    echo "📊 Prometheus: http://localhost:9090"
    echo "📈 Grafana: http://localhost:3000 (admin/admin)"
fi

echo ""
echo "🛠️  Available commands:"
echo "  docker-compose logs -f inference-pipeline  # View logs"
echo "  docker-compose exec inference-pipeline bash  # Shell access"
echo "  docker-compose down  # Stop services"
echo "  ./scripts/health_check.py --verbose  # Manual health check"
