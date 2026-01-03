#!/bin/bash
echo "Starting AI Voice Assistant..."
echo "Ensure Ollama is running (ollama serve) and 'phi3' model is pulled."
echo "Running server at http://localhost:8000"

# Navigate to project root
cd "$(dirname "$0")"

# Activate venv
source venv/bin/activate

# Run Server
export PYTHONPATH=$PYTHONPATH:.
python3 backend/main.py
