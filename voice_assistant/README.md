# AI Voice Assistant

This project implements a voice-controlled AI assistant using RAG (Retrieval-Augmented Generation).

## Prerequisites

### 1. Ollama
You need Ollama running locally with the `phi3` model.
- Install Ollama from [ollama.com](https://ollama.com).
- Pull the model: `ollama pull phi3`.
- Start the server: `ollama serve`.

### 2. Piper TTS
The project uses Piper for Text-to-Speech.
- Download Piper binary and models.
- Place the `piper` binary in `voice_assistant/venv/bin/piper` (or adjust `voice_service.py`).
- Place the model `en_US-lessac-medium.onnx` (and `.json`) in `voice_assistant/models/`.

## Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ingest Knowledge Base:
   This will process `data/manual.txt` and create the vector database.
   ```bash
   python3 ingestion/ingest.py
   ```

## Running

Run the assistant using the helper script:
```bash
./run.sh
```
Or manually:
```bash
export PYTHONPATH=.
python3 backend/main.py
```

Access the web interface at `http://localhost:8000`.

## Architecture

- **Backend**: FastAPI
- **STT**: Faster Whisper
- **LLM**: Ollama (Phi-3)
- **TTS**: Piper
- **Vector DB**: ChromaDB
