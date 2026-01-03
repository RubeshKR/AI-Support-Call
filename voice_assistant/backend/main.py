import os
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn
import shutil
import uuid

# Import Services
from backend.rag_service import RAGService
from backend.voice_service import VoiceService

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Services
# We initialize them globally for now.
print("Starting up Services...")
rag_service = RAGService()
voice_service = VoiceService()
print("Services Ready.")

TEMP_DIR = "temp_audio"
if os.path.exists(TEMP_DIR):
    shutil.rmtree(TEMP_DIR)
os.makedirs(TEMP_DIR)

# Mount frontend
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("frontend/index.html", "r") as f:
        return f.read()

@app.websocket("/ws/audio")
async def audio_websocket(websocket: WebSocket):
    await websocket.accept()
    print("Client Connected")
    
    session_id = str(uuid.uuid4())
    session_dir = os.path.join(TEMP_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)
    
    try:
        while True:
            # Receive audio blob from client
            # Client should send a blob when it detects end of speech
            data = await websocket.receive_bytes()
            print(f"Received audio chunk: {len(data)} bytes")
            
            # Save to file
            input_filename = os.path.join(session_dir, "input.wav")
            with open(input_filename, "wb") as f:
                f.write(data)
                
            # 1. Transcribe
            user_text = voice_service.transcribe(input_filename)
            print(f"User said: {user_text}")
            
            if not user_text.strip():
                print("Empty transcription, ignoring.")
                # Optional: Send a 'continue' signal or just wait
                continue

            # 2. RAG Query
            # Send an acknowledgment or "thinking" state if needed
            ai_response_text = rag_service.query(user_text)
            print(f"AI Answer: {ai_response_text}")
            
            # 3. TTS
            output_filename = os.path.join(session_dir, f"response_{int(time.time())}.wav")
            voice_service.text_to_speech(ai_response_text, output_filename)
            
            # 4. Send Audio Back
            with open(output_filename, "rb") as f:
                audio_data = f.read()
            
            # Send as binary
            await websocket.send_bytes(audio_data)
            print("Sent audio response")

    except WebSocketDisconnect:
        print("Client Disconnected")
    except Exception as e:
        print(f"Error: {e}")
        await websocket.close()
    finally:
        # Cleanup
        if os.path.exists(session_dir):
            shutil.rmtree(session_dir)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
