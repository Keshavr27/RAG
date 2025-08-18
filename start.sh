#!/bin/bash

# RAG Assistant Startup Script
# This script starts all necessary services for the RAG Assistant

set -e

echo "🚀 Starting RAG Assistant..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is running
check_docker() {
    if ! docker info > /dev/null 2>&1; then
        print_error "Docker is not running. Please start Docker Desktop and try again."
        exit 1
    fi
    print_success "Docker is running"
}

# Check if Python virtual environment exists
check_venv() {
    if [ ! -d "venv" ]; then
        print_warning "Python virtual environment not found. Creating one..."
        python3 -m venv venv
        print_success "Virtual environment created"
    fi
    
    if [ ! -f "venv/bin/activate" ]; then
        print_error "Failed to create virtual environment"
        exit 1
    fi
}

# Start Milvus services
start_milvus() {
    print_status "Starting Milvus services..."
    
    if docker-compose ps | grep -q "milvus-standalone.*Up"; then
        print_success "Milvus is already running"
    else
        docker-compose up -d
        print_success "Milvus services started"
        
        # Wait for services to be healthy
        print_status "Waiting for services to be healthy..."
        sleep 10
        
        # Check service status
        if docker-compose ps | grep -q "milvus-standalone.*Up"; then
            print_success "Milvus is healthy"
        else
            print_warning "Milvus may still be starting up. Check with 'docker-compose ps'"
        fi
    fi
}

# Install Python dependencies
install_deps() {
    print_status "Installing Python dependencies..."
    source venv/bin/activate
    pip install -r requirements.txt > /dev/null 2>&1
    print_success "Dependencies installed"
}

# Start backend server
start_backend() {
    print_status "Starting backend server..."
    
    # Check if backend is already running
    if curl -s http://localhost:8000/ > /dev/null 2>&1; then
        print_success "Backend is already running on port 8000"
    else
        print_status "Starting FastAPI backend..."
        cd backend
        source ../venv/bin/activate
        
        # Start backend in background
        nohup uvicorn server:app --reload --port 8000 > ../backend.log 2>&1 &
        BACKEND_PID=$!
        echo $BACKEND_PID > ../backend.pid
        
        cd ..
        
        # Wait for backend to start
        print_status "Waiting for backend to start..."
        for i in {1..30}; do
            if curl -s http://localhost:8000/ > /dev/null 2>&1; then
                print_success "Backend started successfully on port 8000"
                break
            fi
            sleep 1
        done
        
        if [ $i -eq 30 ]; then
            print_error "Backend failed to start within 30 seconds"
            exit 1
        fi
    fi
}

# Build VS Code extension
build_extension() {
    print_status "Building VS Code extension..."
    cd frontend
    
    if [ ! -d "node_modules" ]; then
        print_status "Installing Node.js dependencies..."
        npm install > /dev/null 2>&1
    fi
    
    print_status "Compiling TypeScript..."
    npm run compile > /dev/null 2>&1
    
    cd ..
    print_success "Extension built successfully"
}

# Run tests
run_tests() {
    print_status "Running setup tests..."
    source venv/bin/activate
    python test_setup.py
}

# Main function
main() {
    echo "=========================================="
    echo "🤖 RAG Assistant Startup Script"
    echo "=========================================="
    
    # Check prerequisites
    check_docker
    check_venv
    
    # Start services
    start_milvus
    install_deps
    start_backend
    build_extension
    
    echo ""
    echo "=========================================="
    print_success "RAG Assistant is starting up!"
    echo "=========================================="
    echo ""
    echo "📋 Next steps:"
    echo "1. Wait a few minutes for all services to be fully ready"
    echo "2. Run: python test_setup.py"
    echo "3. Clone some repositories to repos/ directory"
    echo "4. Run: python backend/ingest.py"
    echo "5. Install the VS Code extension"
    echo ""
    echo "🔗 Services:"
    echo "  • Milvus: http://localhost:19530"
    echo "  • Backend: http://localhost:8000"
    echo "  • Backend Docs: http://localhost:8000/docs"
    echo ""
    echo "📁 Logs:"
    echo "  • Backend: backend.log"
    echo "  • Docker: docker-compose logs"
    echo ""
    
    # Run tests if requested
    if [ "$1" = "--test" ]; then
        echo "🧪 Running tests..."
        run_tests
    fi
}

# Handle script arguments
case "${1:-}" in
    --help|-h)
        echo "Usage: $0 [--test]"
        echo "  --test    Run tests after startup"
        echo "  --help    Show this help message"
        exit 0
        ;;
    --test)
        main
        ;;
    "")
        main
        ;;
    *)
        print_error "Unknown option: $1"
        echo "Use --help for usage information"
        exit 1
        ;;
esac 