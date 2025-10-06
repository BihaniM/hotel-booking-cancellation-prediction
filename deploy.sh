#!/bin/bash

# Hotel Booking Cancellation API - Deployment Script
set -e

echo "🏨 Hotel Booking Cancellation Prediction - Deployment Script"
echo "============================================================"

# Configuration
APP_NAME="hotel-cancellation-api"
PORT=${PORT:-8000}
ENVIRONMENT=${ENVIRONMENT:-development}

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check Docker
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    # Check Docker Compose
    if ! command -v docker-compose &> /dev/null; then
        log_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    log_success "Prerequisites check passed"
}

# Setup directory structure
setup_directories() {
    log_info "Setting up directory structure..."
    
    mkdir -p models logs deployment
    chmod 755 models logs deployment
    
    log_success "Directories created successfully"
}

# Check model files
check_model_files() {
    log_info "Checking for model files..."
    
    if [ ! -f "models/xgboost_model.pkl" ]; then
        log_error "Model file 'models/xgboost_model.pkl' not found!"
        echo "Please run this code in your analysis notebook to save the model:"
        echo ""
        echo "import pickle"
        echo "import os"
        echo ""
        echo "os.makedirs('models', exist_ok=True)"
        echo ""
        echo "# Save XGBoost model"
        echo "with open('models/xgboost_model.pkl', 'wb') as f:"
        echo "    pickle.dump(model_results['XGBoost']['model'], f)"
        echo ""
        echo "# Save preprocessing artifacts"
        echo "preprocessing_artifacts = {"
        echo "    'scaler': scaler,"
        echo "    'label_encoders': label_encoders,"
        echo "    'feature_names': model_features"
        echo "}"
        echo ""
        echo "with open('models/preprocessing_artifacts.pkl', 'wb') as f:"
        echo "    pickle.dump(preprocessing_artifacts, f)"
        echo ""
        exit 1
    fi
    
    if [ ! -f "models/preprocessing_artifacts.pkl" ]; then
        log_error "Preprocessing artifacts file 'models/preprocessing_artifacts.pkl' not found!"
        exit 1
    fi
    
    log_success "Model files found"
}

# Build Docker image
build_image() {
    log_info "Building Docker image..."
    
    docker build -t $APP_NAME:latest .
    
    if [ $? -eq 0 ]; then
        log_success "Docker image built successfully"
    else
        log_error "Failed to build Docker image"
        exit 1
    fi
}

# Deploy application
deploy_app() {
    log_info "Deploying application..."
    
    # Stop existing containers
    docker-compose down 2>/dev/null || true
    
    # Start application
    if [ "$ENVIRONMENT" = "production" ]; then
        docker-compose --profile production up -d
    else
        docker-compose up -d
    fi
    
    if [ $? -eq 0 ]; then
        log_success "Application deployed successfully"
    else
        log_error "Failed to deploy application"
        exit 1
    fi
}

# Wait for application to be ready
wait_for_app() {
    log_info "Waiting for application to be ready..."
    
    local max_attempts=30
    local attempt=1
    
    while [ $attempt -le $max_attempts ]; do
        if curl -f -s http://localhost:$PORT/health > /dev/null; then
            log_success "Application is ready!"
            break
        else
            echo -n "."
            sleep 2
            ((attempt++))
        fi
    done
    
    if [ $attempt -gt $max_attempts ]; then
        log_error "Application failed to start within expected time"
        echo "Check logs with: docker-compose logs $APP_NAME"
        exit 1
    fi
}

# Test deployment
test_deployment() {
    log_info "Testing deployment..."
    
    # Test health endpoint
    health_response=$(curl -s http://localhost:$PORT/health)
    if [[ $health_response == *"healthy"* ]]; then
        log_success "Health check passed"
    else
        log_error "Health check failed"
        return 1
    fi
    
    # Test model info endpoint
    model_info_response=$(curl -s http://localhost:$PORT/model-info)
    if [[ $model_info_response == *"XGBoost"* ]]; then
        log_success "Model info endpoint working"
    else
        log_error "Model info endpoint failed"
        return 1
    fi
    
    # Test prediction endpoint with sample data
    prediction_response=$(curl -s -X POST http://localhost:$PORT/predict \
        -H "Content-Type: application/json" \
        -d '{
            "hotel": "City Hotel",
            "lead_time": 120,
            "arrival_date_year": 2024,
            "arrival_date_month": "July",
            "arrival_date_week_number": 28,
            "arrival_date_day_of_month": 15,
            "stays_in_weekend_nights": 2,
            "stays_in_week_nights": 3,
            "adults": 2,
            "children": 0,
            "babies": 0,
            "meal": "BB",
            "market_segment": "Online TA",
            "distribution_channel": "TA/TO",
            "is_repeated_guest": 0,
            "previous_cancellations": 0,
            "previous_bookings_not_canceled": 0,
            "reserved_room_type": "A",
            "assigned_room_type": "A",
            "booking_changes": 0,
            "deposit_type": "No Deposit",
            "days_in_waiting_list": 0,
            "customer_type": "Transient",
            "adr": 100.0,
            "required_car_parking_spaces": 0,
            "total_of_special_requests": 1
        }')
    
    if [[ $prediction_response == *"probability"* ]]; then
        log_success "Prediction endpoint working"
    else
        log_error "Prediction endpoint failed"
        return 1
    fi
    
    log_success "All tests passed!"
}

# Show deployment info
show_info() {
    echo ""
    echo "🎉 Deployment completed successfully!"
    echo "===================================="
    echo ""
    echo "📍 Access your application:"
    echo "   Web Interface: http://localhost:$PORT"
    echo "   API Health:    http://localhost:$PORT/health"
    echo "   Model Info:    http://localhost:$PORT/model-info"
    echo ""
    echo "🔧 Management commands:"
    echo "   View logs:     docker-compose logs -f $APP_NAME"
    echo "   Stop app:      docker-compose down"
    echo "   Restart:       docker-compose restart $APP_NAME"
    echo "   Scale up:      docker-compose up --scale $APP_NAME=3 -d"
    echo ""
    echo "📊 Model Performance:"
    echo "   F1-Score:      0.8273"
    echo "   ROC-AUC:       0.9452"
    echo "   Accuracy:      0.8699"
    echo ""
    echo "✅ Your hotel booking cancellation prediction API is now live!"
}

# Cleanup function
cleanup() {
    if [ "$1" != "0" ]; then
        log_error "Deployment failed. Cleaning up..."
        docker-compose down 2>/dev/null || true
    fi
}

# Main deployment flow
main() {
    trap 'cleanup $?' EXIT
    
    echo "Starting deployment process..."
    echo ""
    
    check_prerequisites
    setup_directories
    check_model_files
    build_image
    deploy_app
    wait_for_app
    
    if test_deployment; then
        show_info
        trap - EXIT  # Disable cleanup on successful completion
    else
        log_error "Deployment tests failed"
        exit 1
    fi
}

# Parse command line arguments
case "${1:-}" in
    "clean")
        log_info "Cleaning up deployment..."
        docker-compose down
        docker rmi $APP_NAME:latest 2>/dev/null || true
        log_success "Cleanup completed"
        ;;
    "logs")
        docker-compose logs -f $APP_NAME
        ;;
    "test")
        test_deployment
        ;;
    "restart")
        docker-compose restart $APP_NAME
        log_success "Application restarted"
        ;;
    "stop")
        docker-compose down
        log_success "Application stopped"
        ;;
    "help"|"-h"|"--help")
        echo "Hotel Booking Cancellation API Deployment Script"
        echo ""
        echo "Usage: $0 [command]"
        echo ""
        echo "Commands:"
        echo "  (none)   - Deploy the application"
        echo "  clean    - Remove deployment and images"
        echo "  logs     - Show application logs"
        echo "  test     - Test the deployment"
        echo "  restart  - Restart the application"
        echo "  stop     - Stop the application"
        echo "  help     - Show this help message"
        ;;
    "")
        main
        ;;
    *)
        log_error "Unknown command: $1"
        echo "Use '$0 help' for available commands"
        exit 1
        ;;
esac